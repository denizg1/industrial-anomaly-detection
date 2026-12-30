"""Regression checks against the three published experiment reports."""

import json
import unittest
from importlib.resources import files


class ExperimentArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = files("factory_vision.camera").joinpath("experiments.html").read_text(encoding="utf-8")
        cls.data = json.loads(page.split('id="report-snapshot">')[1].split("</script>")[0])

    def test_video_decisions(self):
        for rows, counts in zip(self.data["video"], [(12, 6, 6, 12), (19, 7, 6, 4)]):
            self.assertEqual(len({(r["category"], r["index"]) for r in rows}), 36)
            decisions = [r["outcomes"]["video"][3] for r in rows]
            self.assertEqual(tuple(decisions.count(d) for d in ("PASS", "REJECT", "REVIEW", "ERROR")), counts)
            for row in rows:
                self.assertEqual(len(row["outcomes"]), 10)
                for actions in row["outcomes"].values():
                    self.assertEqual(len(actions), 4)
                    self.assertEqual(actions.count("ERROR"), 4 if row["score"] is None else 0)

    def test_speed_and_spacing(self):
        runs = self.data["simulation"]
        for speed in self.data["speed"]:
            for quota in (5, 10, 20):
                self.assertEqual(len(runs[f"{speed}_{quota}"]), 4)
        self.assertEqual(runs["2.5_10"][3][:2], [2, 21])
        self.assertEqual(runs["pitch2.5"][3][0], 211)

    def test_model_comparison(self):
        profiles = self.data["models"]
        self.assertEqual(profiles["padim"]["category"]["all"][:2], [34, 15])
        self.assertEqual(profiles["hyb1"]["fractures"]["all"], [0, 3, 57, 0])
        for profile in profiles.values():
            for test, total in (("camera_test", 44), ("previous_pass_test", 13)):
                self.assertEqual(sum(profile[test]["all"]), total)

    def test_camera_patchcore_refresh(self):
        models = self.data["models"]
        camera = models["our_camera"]
        profile = camera["profile"]
        self.assertTrue(profile["id"].startswith("camera-bottle-palette-"))
        self.assertTrue(models["masked"]["profile"]["id"].startswith(profile["id"] + "-filtered-"))
        self.assertEqual(profile["validation_count"], 165)
        self.assertEqual(camera["category"]["all"][:2], [3, 4])
        self.assertEqual(camera["fractures"]["all"], [0, 0, 60, 0])
        self.assertEqual(camera["sim"]["nominal"][0][:2], camera["category"]["all"][:2])
        self.assertEqual(set(camera["sim"]), set(models["our_academic"]["sim"]))
        for policies in camera["sim"].values():
            self.assertEqual([len(row) for row in policies], [6] * 4)

    def test_hybrid_profiles_and_simulations(self):
        models = self.data["models"]
        for key, mode, fractures, healthy, errors in (
            ("hyb0", "raw", [0, 4, 55, 1], [74, 8, 0, 0], 22),
            ("hyb1", "filtered", [0, 3, 57, 0], [72, 10, 0, 0], 31),
        ):
            model = models[key]
            self.assertIn(f"-{mode}-", model["profile"]["id"])
            self.assertEqual(model["fractures"]["all"], fractures)
            self.assertEqual(model["test"]["normal"], healthy)
            self.assertEqual(set(model["sim"]), set(models["our_camera"]["sim"]))
            for policies in model["sim"].values():
                self.assertEqual([row[-1] for row in policies], [errors] * 4)

    def test_external_transfer(self):
        external = self.data["external"]
        for product, n in (("hazelnut", 1054), ("bottle", 169), ("metal_nut", 6)):
            study = external[product]
            overall = study["groups"]["all"]
            self.assertEqual(overall["n"], n)
            self.assertEqual(set(overall["counts"]), {"academic", "camera", "hybrid", "padim", "fixed", "prior", "fusion", "official_patchcore", "equal"})
            self.assertEqual(sum(study["issues"].values()), sum(v[3] for v in overall["counts"].values()))
            for counts in overall["counts"].values():
                self.assertEqual(sum(counts), n)
            filtered = study["filtered"]
            counts = filtered["groups"]["all"]["counts"]
            self.assertEqual(set(counts), {"camera", "hybrid", "fixed", "prior", "fusion", "equal"})
            self.assertTrue(all(sum(row) == n for row in counts.values()))
            self.assertEqual(sum(filtered["issues"].values()), sum(row[3] for row in counts.values()))
            for variant in (study, filtered):
                for group in variant["groups"].values():
                    moves = group["transitions"]
                    self.assertEqual(list(map(sum, moves)), group["counts"]["prior"])
                    self.assertEqual(list(map(sum, zip(*moves))), group["counts"]["fusion"])
            if product != "hazelnut":
                self.assertNotIn("auc", study)
                self.assertEqual(set(study["groups"]), {"all"})
        groups = external["hazelnut"]["groups"]
        for model, total in groups["all"]["counts"].items():
            self.assertEqual(total, [a + b for a, b in zip(groups["good"]["counts"][model],
                                                         groups["damaged"]["counts"][model])])
        self.assertEqual(groups["good"]["counts"]["hybrid"], [289, 206, 34, 6])
        self.assertEqual(groups["damaged"]["counts"]["hybrid"], [279, 158, 41, 41])
        view = external["hazelnut"]
        self.assertEqual([sum(col) for col in zip(*view["visual"])], groups["damaged"]["counts"]["hybrid"])
        self.assertEqual(sum(view["other"]), groups["damaged"]["counts"]["hybrid"][0])

        self.assertEqual(set(view["views"]), set(groups["all"]["counts"]))
        for model, result in view["views"].items():
            self.assertEqual(sum(result["first"]), 279)
            self.assertEqual(sum(result["second"]), 279)
            self.assertEqual([sum(col) for col in zip(*result["visual"])], groups["damaged"]["counts"][model])

    def test_hybrid_general_detection(self):
        for i, expected in enumerate(([138, 1], [125, 2])):
            profile = self.data["models"][f"hyb{i}"]
            metrics = profile["category"]
            self.assertEqual(metrics["all"][:2], expected)
            for cat, entry in metrics.items():
                self.assertEqual(entry[4], profile["test"][cat][3])
                self.assertTrue(0 <= entry[2] <= 1)
            for column in (0, 1, 4, 5):
                self.assertEqual(metrics["all"][column],
                                 sum(metrics[k][column] for k in ("bottle", "metal_nut", "hazelnut")))

    def test_fusion_general_detection(self):
        models = self.data["models"]
        self.assertNotIn("legacyVideo", self.data)
        for i in range(2):
            self.assertNotIn(f"legacy{i}", models)
            profile = models[f"fusion{i}"]
            metrics = profile["category"]
            prior = models[f"prior{i}"]
            fixed = models[f"fixed{i}"]
            self.assertEqual(fixed["category"]["all"][:2], [[6, 4], [8, 4]][i])
            self.assertEqual(prior["category"]["all"][:2], [[36, 2], [41, 3]][i])
            self.assertEqual(metrics["all"][:2], [[8, 4], [12, 4]][i])
            self.assertEqual(set(profile["simulation"]), set(prior["simulation"]))
            self.assertIn("-guarded-", profile["profile"]["id"])
            self.assertEqual(profile["profile"]["thresholds"], prior["profile"]["thresholds"])
            for cat, entry in metrics.items():
                self.assertEqual(entry[4], profile["test"][cat][3])
                self.assertLessEqual(entry[5], entry[4])
                self.assertTrue(0 <= entry[2] <= 1)
            self.assertEqual(profile["fractures"]["all"], [0, 0, 60, 0])
            self.assertEqual(prior["sim"]["nominal"][3][0], (32, 34)[i])
            self.assertEqual(fixed["sim"]["nominal"][3][0], (2, 5)[i])
            self.assertEqual(prior["details"]["metal_nut"]["flip"][1], [23, 0, 0, 0])
            self.assertEqual(profile["details"]["metal_nut"]["flip"][1], [0, 0, 23, 0])
            self.assertEqual(profile["sim"]["nominal"][3][0], (2, 5)[i])
            for prefix in ("matched", "equal"):
                self.assertEqual(set(models[f"{prefix}{i}"]["sim"]), set(profile["sim"]))

    def test_fusion_results(self):
        for i, video in enumerate(self.data["fusionVideo"]):
            profile = self.data["models"][f"fusion{i}"]
            self.assertEqual(len(video), 36)
            def keys(records):
                return [(r["category"], r["frame"], r["label"]) for r in records]
            self.assertEqual(keys(video), keys(self.data["priorVideo"][i]))
            self.assertEqual(keys(video), keys(self.data["fixedVideo"][i]))
            self.assertTrue(all(len(row["outcomes"]) == 10 for row in video))
            self.assertEqual(sum(profile["station"]["all"]), 71)
            self.assertEqual(set(profile["sim"]), set(self.data["models"]["hyb0"]["sim"]))
            for rows in profile["sim"].values():
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(row[5] == profile["test"]["all"][3] for row in rows))
            for cat, groups in profile["details"].items():
                for j, model in enumerate((f"hyb{i}", f"fusion{i}")):
                    counts = [sum(col) for col in zip(*(pair[j] for pair in groups.values()))]
                    self.assertEqual(counts, self.data["models"][model]["test"][cat])
        hazel = self.data["external"]["hazelnut"]
        self.assertEqual(hazel["groups"]["damaged"]["counts"]["fusion"], [220, 103, 169, 27])
        self.assertEqual(hazel["groups"]["good"]["counts"]["fusion"], [293, 125, 111, 6])
        self.assertEqual(sum(hazel["fusionOther"]), 279)
        self.assertEqual(sum(hazel["fusionPass"]), 279)
        self.assertEqual([sum(col) for col in zip(*hazel["fusionVisual"])],
                         hazel["groups"]["damaged"]["counts"]["fusion"])

    def test_m5_archive_coverage(self):
        models = self.data["m5"]["models"]
        self.assertEqual(set(models), {"our_academic","our_camera","official_patchcore","padim",
                                      "matched0","matched1","hyb0","hyb1","fusion0","fusion1"})
        required = {k for k in self.data["simulation"] if not k.startswith(("raw","filtered"))}
        for name, results in models.items():
            for key in [*self.data["speed"], "nominal","tight_deadline","increased_processing"]:
                self.assertEqual(len(results[key]),6)
                self.assertEqual(results[key][-1],self.data["models"][name]["sim"][key][3][-1])
            if name in ("our_academic","fusion0","fusion1"):
                self.assertTrue(required <= set(results))
        self.assertEqual(models["our_academic"]["tight_deadline"],[2,2,0,4,114,0])

    def test_m5_clip_replay(self):
        for source in ("video","fusionVideo"):
            for i, rows in enumerate(self.data[source]):
                replay = self.data["m5"][source][str(i)]
                self.assertEqual(set(replay["speed"]),set(self.data["speed"]))
                for row in rows:
                    key = row["category"] + str(row["index"])
                    self.assertEqual(replay["requests"][key],row["outcomes"]["video"][1])
                    self.assertEqual(set(replay["outcomes"][key]),set(row["outcomes"])-{"video"})
                    for action in replay["outcomes"][key].values():
                        self.assertEqual(action == "ERROR", row["score"] is None)
