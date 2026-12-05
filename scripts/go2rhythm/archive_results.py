"""Package an explicit list of experiment files for a private GitHub release."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import zipfile

MANIFEST = "SHA256SUMS.txt"


def bundle(root, members, out):
    root = root.resolve()
    files = {}
    for member in members:
        path = (root / member).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"expected a file within {root}: {member}")
        name = path.relative_to(root).as_posix()
        if name == MANIFEST or path == out.resolve():
            raise ValueError(f"reserved archive member: {name}")
        files[name] = path
    if not files:
        raise ValueError("the bundle needs at least one file")
    checksums = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as stream:
        scratch = Path(stream.name)
    try:
        with zipfile.ZipFile(scratch, "w", zipfile.ZIP_DEFLATED) as release:
            for name, path in sorted(files.items()):
                entry = zipfile.ZipInfo.from_file(path, name)
                entry.compress_type = (
                    zipfile.ZIP_STORED
                    if path.suffix in {".npz", ".mp4", ".png", ".zip", ".gz"}
                    else zipfile.ZIP_DEFLATED
                )
                digest = hashlib.sha256()
                with path.open("rb") as source, release.open(entry, "w") as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        target.write(block)
                checksums.append(f"{digest.hexdigest()}  {name}")
            release.writestr(MANIFEST, "\n".join(checksums) + "\n")
        scratch.replace(out)
    finally:
        scratch.unlink(missing_ok=True)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--file-list", type=Path, required=True, help="UTF-8 paths relative to --root"
    )
    args = parser.parse_args()
    paths = args.file_list.read_text(encoding="utf-8-sig").splitlines()
    n = bundle(args.root, [Path(line) for line in paths if line], args.out)
    print(f"{n} files in {args.out}")


if __name__ == "__main__":
    main()
