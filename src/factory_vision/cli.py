"""Run both sorting policies against a local JSON scenario."""

import argparse
import json
import sys
from dataclasses import asdict
from decimal import Decimal, DecimalException
from pathlib import Path

from .decisions import deadline_aware, fixed_threshold
from .domain import Category, CategoryThreshold, InputError, Product, TimingParameters


def _number(value: object) -> Decimal:
    if type(value) not in (int, Decimal):
        raise ValueError("scores and timing values must be JSON numbers")
    return Decimal(value)


def _simulate(scenario: dict) -> dict:
    thresholds = {
        Category(category): CategoryThreshold(
            tau=_number(settings["tau"]),
            delta=_number(settings["delta"]),
        )
        for category, settings in scenario["thresholds"].items()
    }
    products = scenario["products"]
    if not isinstance(products, list) or not products:
        raise ValueError("products must be a nonempty JSON array")

    seen_ids = set()
    results = []
    for record in products:
        try:
            score = record.get("score")
            error = record.get("error")
            product = Product(
                product_id=record["product_id"],
                category=Category(record["category"]),
                injection_time_s=_number(record["injection_time_s"]),
                score=None if score is None else _number(score),
                error=None if error is None else InputError(error),
            )
            timing = TimingParameters(
                **{name: _number(value) for name, value in record["timing"].items()}
            )
            if product.product_id in seen_ids:
                raise ValueError(f"duplicate product ID {product.product_id!r}")
            if product.category not in thresholds:
                raise ValueError(f"missing threshold for {product.category.value}")
            seen_ids.add(product.product_id)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"product record {len(results) + 1}: {error}") from error

        results.append(
            {
                "fixed_threshold": asdict(fixed_threshold(product, timing, thresholds)),
                "deadline_aware": asdict(deadline_aware(product, timing, thresholds)),
            }
        )

    return {
        "scenario_type": "synthetic",
        "thresholds": {category: asdict(value) for category, value in thresholds.items()},
        "results": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="local synthetic scenario JSON file")
    parser.add_argument("-o", "--output", type=Path, help="save JSON to this file")
    args = parser.parse_args(argv)

    try:
        if args.output and args.output.resolve() == args.input.resolve():
            raise ValueError("output must use a different path from input")
        with args.input.open(encoding="utf-8") as source:
            scenario = json.load(source, parse_float=Decimal)
        report = json.dumps(_simulate(scenario), indent=2, default=str) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report, encoding="utf-8")
        else:
            sys.stdout.write(report)
    except (AttributeError, DecimalException, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
