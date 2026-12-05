import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from factory_vision.cli import main


SCENARIO = Path(__file__).resolve().parents[1] / "configs" / "synthetic_products.json"


class SimulationCliTests(unittest.TestCase):
    def test_example_is_repeatable_and_saved_output_matches_stdout(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main([str(SCENARIO)]), 0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results" / "paired.json"
            self.assertEqual(main([str(SCENARIO), "--output", str(output)]), 0)
            self.assertEqual(output.read_text(encoding="utf-8"), stdout.getvalue())

        report = json.loads(stdout.getvalue())
        expected = [
            ("PASS", "PASS"),
            ("REJECT", "REJECT"),
            ("REJECT", "REVIEW"),
            ("PASS", "REVIEW"),
            ("REVIEW", "REVIEW"),
            ("REVIEW", "REVIEW"),
        ]
        self.assertEqual(report["scenario_type"], "synthetic")
        self.assertEqual(len(report["results"]), len(expected))
        for index, (pair, decisions) in enumerate(zip(report["results"], expected), 1):
            baseline = pair["fixed_threshold"]
            proposed = pair["deadline_aware"]
            self.assertEqual((baseline["decision"], proposed["decision"]), decisions)
            self.assertEqual(baseline["product"]["product_id"], f"P{index}")
            self.assertEqual(baseline["product"], proposed["product"])
            self.assertEqual(baseline["timing"], proposed["timing"])

    def test_repeated_observations_get_separate_results_with_distinct_ids(self):
        report = self.run_repeated_observation("P7")
        self.assertEqual(len(report["results"]), 7)
        self.assertEqual(report["results"][-1]["fixed_threshold"]["product"]["product_id"], "P7")

    def test_duplicate_id_is_reported(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            self.run_repeated_observation("P1")
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("duplicate product ID 'P1'", stderr.getvalue())

    def run_repeated_observation(self, product_id):
        scenario = json.loads(SCENARIO.read_text(encoding="utf-8"))
        scenario["products"].append(dict(scenario["products"][0], product_id=product_id))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(scenario), encoding="utf-8")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main([str(path)]), 0)
            return json.loads(stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
