"""Inputs of one ZIP archive, for the tasks that relate several inputs to each other."""
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np


class Archive:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.files = {Path(n).stem: n for n in sorted(self.zip.namelist()) if n.endswith(".npz")}
        if not self.files:
            raise ValueError("No NPZ file in the archive")

    def raw(self, name):
        return self.zip.read(self.files[name])

    def sha256(self, name):
        return hashlib.sha256(self.raw(name)).hexdigest()

    def load(self, name):
        with np.load(io.BytesIO(self.raw(name)), allow_pickle=False) as item:
            return {k: item[k] for k in item.files}
