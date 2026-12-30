"""Replay the frozen FV Academic study at 0% and 1% without changing station settings."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factory_vision.m5 import Study, VALIDATION, digest, export, low_capacity_runs


def run_low_capacity():
    study = Study()
    if study.metadata["policy"]["validation"] != digest(VALIDATION):
        raise ValueError("Validation snapshot mismatch")
    study.runs = low_capacity_runs(study.runs)
    study.metadata["review_overrides"] = {
        k: str(v.review_capacity_ratio) for k, v in study.runs.items()
    }
    output = Path("results/low_capacity")
    export(output, study=study)
    return output


if __name__ == "__main__":
    os.chdir(ROOT)
    print("M3–M5 replay complete:", run_low_capacity())
