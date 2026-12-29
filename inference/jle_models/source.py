"""Load the minimum reviewed upstream model definitions, isolated from other projects.

Source packages are pinned by commit and per-file digest. No model-generated
code, auto_map hooks, torch.hub network fallback or training scripts are needed.
"""

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType

from .prepare import fetch, require


SOURCES = json.loads(Path(__file__).with_name("upstream.json").read_text())


def prepare_source(root, key):
    spec = SOURCES[key]
    folder = root / "upstream" / key
    for rel, (size, digest) in spec["files"].items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch(f"{spec['prefix']}/{rel}", path, digest, size)
    print("verified", key, spec["revision"], flush=True)


def checked(root, key):
    folder = root / "upstream" / key
    for rel, (size, digest) in SOURCES[key]["files"].items():
        require(folder / rel, digest, size)
    return folder


@contextmanager
def upstream(root, key):
    """Scope src.* imports to one checkpoint's reviewed module files."""
    folder = checked(root, key)
    namespaces = {"dinov2"} if key == "dinov2" else {"src"}
    if key == "robo_jepa":
        namespaces.add("app")
    previous = {k: v for k, v in sys.modules.items() if k.partition(".")[0] in namespaces}
    for k in previous:
        del sys.modules[k]
    # Use explicit namespace packages (including for upstream relative imports).
    packages = {}
    files = SOURCES[key]["files"]
    try:
        for rel in files:
            if not rel.endswith(".py"):
                continue
            top = Path(rel).parts[:-1]
            if top and top[0] == "dinov2":
                packages["dinov2"] = folder / "dinov2"
            if top and top[0] in ("app", "src"):
                for n in range(1, len(top)+1):
                    packages[".".join(top[:n])] = folder.joinpath(*top[:n])
        for name, path in packages.items():
            package = ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package
        loaded = {}

        def load(rel):
            if rel not in files or not rel.endswith(".py"):
                raise ValueError(f"Not part of the reviewed source set: {rel}")
            if rel in loaded:
                return loaded[rel]
            name = "_jle_" + key.replace("-", "_").replace(".", "_")
            if name not in sys.modules:
                pkg = ModuleType(name)
                pkg.__path__ = [str(folder)]
                sys.modules[name] = pkg
            parent = name
            path = folder
            for part in Path(rel).parts[:-1]:
                parent += "." + part
                path /= part
                if parent not in sys.modules:
                    package = ModuleType(parent)
                    package.__path__ = [str(path)]
                    sys.modules[parent] = package
            module_name = parent + "." + Path(rel).stem
            spec = importlib.util.spec_from_file_location(module_name, folder / rel)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            loaded[rel] = module
            return module
        yield load
    finally:
        for name in list(sys.modules):
            if name.partition(".")[0] in namespaces or name.startswith("_jle_" + key.replace("-", "_").replace(".", "_")):
                del sys.modules[name]
        sys.modules.update(previous)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("weights"))
    parser.add_argument("keys", nargs="+", choices=sorted(SOURCES))
    args = parser.parse_args()
    for source in args.keys:
        prepare_source(args.root, source)
