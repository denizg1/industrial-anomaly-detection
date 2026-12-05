"""Create or verify a frozen manifest from a local MVTec AD dataset."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def _freeze(output: Path, report: bytes) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        staged_path.write_bytes(report)
        try:
            os.link(staged_path, output)
        except FileExistsError:
            if output.read_bytes() != report:
                raise ValueError(f"Frozen manifest differs: {output}. Choose a new output path.")
    finally:
        staged_path.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing the three category folders")
    parser.add_argument("--output", type=Path, required=True, help="path to the frozen JSON manifest")
    parser.add_argument("--seed", type=int, default=42, help="validation split seed (default 42)")
    args = parser.parse_args(argv)

    try:
        from .mvtec import build_manifest
    except ModuleNotFoundError as error:
        if error.name != "PIL":
            raise
        parser.exit(2, f"{parser.prog}: install the image importer with python -m pip install '.[data]'\n")

    try:
        manifest = build_manifest(args.root, seed=args.seed)
        report = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _freeze(args.output, report)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")

    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
    print(f"{len(manifest['records'])} images. Frozen manifest: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
