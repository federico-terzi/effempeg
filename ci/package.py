"""Combine the tested per-platform artifacts into a single release directory."""

import hashlib
from pathlib import Path
import shutil

from ci.plan import MATRIX


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(root, destination, matrix):
    expected = {
        f"{config}-{platform['target']}": {
            f"{config}_{kind}_{platform['target']}.{ext}"
            for kind, ext in (("bindings", "rs"), ("includes", "zip"), ("sharedlibs", "zip"))
        }
        for config in matrix["configuration"]
        for platform in matrix["platform"]
    }
    if not expected or {p.name for p in root.iterdir()} != expected.keys():
        raise ValueError(f"Expected exactly these artifacts: {sorted(expected)}")

    files = {}
    for artifact, names in expected.items():
        folder = root / artifact
        if {p.name for p in folder.iterdir()} != names | {"SHA256SUMS"}:
            raise ValueError(f"Unexpected or missing files in {artifact}")
        actual = []
        for name in names:
            path = folder / name
            if not path.is_file() or path.is_symlink() or not path.stat().st_size:
                raise ValueError(f"Invalid asset: {name}")
            checksum = f"{sha256(path)}  {name}"
            actual.append(checksum)
            files[name] = (path, checksum)
        if sorted(actual) != sorted((folder / "SHA256SUMS").read_text().splitlines()):
            raise ValueError(f"Checksum verification failed for {artifact}")

    destination.mkdir()
    with (destination / "SHA256SUMS").open("w") as sums:
        for name, (path, checksum) in sorted(files.items()):
            shutil.copyfile(path, destination / name)
            print(checksum, file=sums)


if __name__ == "__main__":
    assemble(Path("artifacts"), Path("release"), MATRIX)
