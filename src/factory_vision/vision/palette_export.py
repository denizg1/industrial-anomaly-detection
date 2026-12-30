"""Stage recolored MVTec images and their original annotations together."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .train import read_training_image


def export_variants(dataset, manifest, output, category, variants, metadata, count_key):
    if output.exists():
        raise ValueError(f"Palette export already exists: {output}")
    dataset = dataset.resolve()
    records = [row for row in json.loads(manifest.read_text())["records"] if row["category"] == category]
    if not records:
        raise ValueError(f"The manifest has no {category.replace('_', ' ').title()} images.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "palette"
        for row in records:
            source = read_training_image(dataset, row)
            for folder, recolor in variants.items():
                path = staged / folder / row["image_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                recolor(source).save(path)
        for folder in variants:
            target = staged / folder / category
            shutil.copytree(dataset / category / "ground_truth", target / "ground_truth")
            for name in ("license.txt", "readme.txt"):
                shutil.copy2(dataset / category / name, target / name)
        metadata[count_key] = len(records)
        (staged / "palette.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(output)
    return metadata


def export_cli(description, export, message):
    parser = argparse.ArgumentParser(description=description)
    for name in ("dataset", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        metadata = export(args.dataset, args.manifest, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(message.format(output=args.output, **metadata))
