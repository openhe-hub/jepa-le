"""Download a pinned, ungated public checkpoint and check its size and digest. Run once before inference."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time

REGISTRY = json.loads(Path(__file__).with_name("weights.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def require(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Size mismatch for {path}")
    actual = sha256(path)
    if expected and expected != actual:
        raise ValueError(f"Digest mismatch for {path}")
    return actual


def fetch(url, path, digest, size):
    import requests
    if path.exists():
        return require(path, digest, size)
    for attempt in range(3):
        temp = None
        try:
            with requests.get(url, stream=True, timeout=(12, 90)) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                if size + 200_000_000 > shutil.disk_usage(path.parent).free:
                    raise RuntimeError(f"Insufficient space for {path}")
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    temp = Path(f.name)
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        if f.tell() > size:
                            raise ValueError(f"Response too large for {path}")
            actual = require(temp, digest, size)
            temp.replace(path)
            return actual
        except (requests.RequestException, RuntimeError) as e:
            print(type(e).__name__, "fetch", path.name, "attempt", attempt + 1, flush=True)
            if attempt == 2:
                raise RuntimeError(f"Failed to fetch {path.name}") from None
            time.sleep(3 * (attempt + 1))
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def prepare(key, root):
    import requests
    spec = REGISTRY[key]
    if "archive_key" in spec:
        # All four task members are in one official archive. The scorer
        # validates the requested member and loads it directly from memory.
        return prepare(spec["archive_key"], root)
    dest = root / key
    dest.mkdir(exist_ok=True, parents=True)
    if "url" in spec:
        actual = fetch(spec["url"], dest / spec["file"], spec["sha256"], spec["bytes"])
        print(key, spec["file"], actual, flush=True)
        return
    repo, revision, main = spec["repo"], spec["revision"], spec.get("remote_path", spec["file"])
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    r = requests.get(url, timeout=(12, 45))
    r.raise_for_status()
    meta = r.json()
    if meta["sha"] != revision or meta["gated"] or meta["cardData"].get("license") != spec["license"]:
        raise ValueError("Review source, revision and terms")
    paths = {f["rfilename"]: f for f in meta["siblings"]}
    if paths[main]["lfs"]["sha256"] != spec["sha256"] or paths[main]["size"] != spec["bytes"]:
        raise ValueError("Review model file")
    sums = {}
    for name in ("config.json", "lewam_config.json", "preprocessor_config.json", "README.md", "LICENSE", main):
        if name not in paths:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        local = spec["file"] if name == main else name
        sums[local] = fetch(url, dest / local, spec["sha256"] if name == main else None, paths[name]["size"])
        print(key, local, sums[local], flush=True)
    info = dict(spec, files=sums)
    manifest = dest / "files.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise RuntimeError("Existing manifest differs")
    if not manifest.exists():
        tmp = dest / "files.part"
        tmp.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
        tmp.replace(manifest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=sorted(REGISTRY))
    parser.add_argument("--root", type=Path, default=Path("weights"))
    args = parser.parse_args()
    for key in args.keys:
        prepare(key, args.root)
