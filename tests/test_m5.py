import unittest
from decimal import Decimal as D

from factory_vision.conveyor import Observation, Scenario, simulate
from factory_vision.domain import Category, CategoryThreshold, InputError
from factory_vision.m5 import Study, MANIFEST, CONFIG, SCORES, paired


class M5Tests(unittest.TestCase):
    def route(self, scores, processing="0.1", quota="1", measured=False):
        scenario = Scenario("test", D(1), D(".3"), D(1), D(".03"), D(".01"),
                            (D(processing),), review_capacity_ratio=D(quota))
        items = [Observation(str(i), Category.BOTTLE, "", "normal", D(s) if s else None,
                             None if s else InputError.INVALID_IMAGE, None, None, None)
                 for i,s in enumerate(scores)]
        return simulate(scenario, items, {Category.BOTTLE: CategoryThreshold(D(".6"), D(".05"))},
                        42, risk_limits={Category.BOTTLE:D(".6")}, measured=measured)["products"]

    def test_zero_and_risk_equality(self):
        rows = self.route([".55",".60",".65"], quota="0")
        self.assertEqual([x["policies"]["M5"]["actual_output"] for x in rows], ["PASS","REJECT","REJECT"])
        for x in rows:
            self.assertIn("review_capacity_exceeded", x["policies"]["M5"]["routing_reasons"])

    def test_last_slot(self):
        first, second = [x["policies"]["M5"] for x in self.route([".61",".59"],quota=".5")]
        self.assertEqual((first["slots_before"],first["slots_after"],first["actual_output"]), (1,0,"REVIEW"))
        self.assertEqual((second["slots_before"],second["actual_output"]), (0,"PASS"))

    def test_three_inclusive_deadlines(self):
        for t,score,point in [(".26",".9","primary_reject"),(".41",".59","review"),(".56",".9","fallback_reject")]:
            with self.subTest(point=point):
                row = self.route([score],t)[0]["policies"]["M5"]
                self.assertEqual(row["exit_point"],point)
                self.assertEqual(row["commands"],[point])
                late = self.route([score],str(D(t)+D(".000001")))[0]["policies"]["M5"]
                self.assertNotEqual(late["exit_point"],point)

    def test_simultaneous_reasons_and_no_available_exit(self):
        row = self.route([".61"],".57","0")[0]["policies"]["M5"]
        self.assertTrue({"uncertain","deadline_missed","review_capacity_exceeded",
                         "review_deadline_missed","fallback_deadline_missed","risk_reject"}
                        <= set(row["routing_reasons"]))
        self.assertEqual((row["actual_output"],row["commands"]), ("PASS",[]))

    def test_late_safe_and_unscored(self):
        safe, invalid = self.route([".1",None],".32","0")
        self.assertEqual(safe["policies"]["M5"]["actual_output"],"PASS")
        self.assertEqual(safe["policies"]["M4"]["actual_output"],"REJECT")
        self.assertEqual(invalid["policies"]["M5"]["actual_output"],"ERROR")
        self.assertEqual(paired([safe,invalid],"M4")["net_saved"],1)

    def test_missing_measured_time(self):
        with self.assertRaises(ValueError):
            self.route([".2"],measured=True)

    @unittest.skipUnless(all(x.exists() for x in (MANIFEST,CONFIG,SCORES,CONFIG.with_name("m5_policy.json"))),
                         "requires score snapshot")
    def test_low_capacity_station_replay(self):
        from factory_vision.camera.experiments import ExperimentInputs

        inputs = ExperimentInputs(MANIFEST, CONFIG, SCORES)
        catalog = inputs.catalog()
        self.assertEqual(len(catalog["mvtec"]), 9)
        self.assertEqual(len(catalog["m5"]), 15)
        reference = inputs.compare("m5", "tight_deadline|synthetic|full|42")
        for percent, slots, false_rejects in [(0, 0, 5), (1, 3, 3)]:
            name = f"tight_deadline-review-{percent}pct"
            report = inputs.compare("m5", f"{name}|synthetic|full|42")
            self.assertEqual(set(report["routing"]), {"M3", "M4", "M5"})
            self.assertEqual(report["routing"]["M5"]["review_capacity_limit"], slots)
            for old, new in zip(reference["products"], report["products"]):
                for field in ("product_id", "injected_processing_s", "decision_s"):
                    self.assertEqual(old[field], new[field])
            rows = {r["policy"]: r for r in report["summary"] if r["category"] == "all"}
            self.assertEqual(rows["M5"]["false_rejects"], false_rejects)
            self.assertEqual(rows["M5"]["requested_review_count"], 4)
            self.assertEqual(rows["M5"]["successful_review_count"], slots)
            small = inputs.compare("m5", f"{name}|measured|5%|51")
            self.assertEqual(small["routing"]["M5"]["review_capacity_limit"], 0)

    @unittest.skipUnless(all(x.exists() for x in (MANIFEST,CONFIG,SCORES,CONFIG.with_name("m5_policy.json"))),
                         "requires score snapshot")
    def test_matched_replay(self):
        study = Study()
        for clock in ("synthetic","measured"):
            a,b = [study.replay("tight_deadline",clock,"5%",k) for k in (42,43)]
            self.assertEqual(set(a["routing"]),{"M3","M4","M5"})
            self.assertEqual({x["product_id"] for x in a["products"]},{x["product_id"] for x in b["products"]})
            for totals in a["routing"].values():
                self.assertEqual(totals["review_capacity_limit"],8)
                self.assertLessEqual(totals["successful_review_count"],8)
            for x in a["products"]:
                if clock == "measured":
                    self.assertEqual(x["injected_processing_s"]*1000,D(str(x["measured_decision_ms"])))

    def test_five_strategy_demo_preserves_legacy_routes(self):
        from factory_vision.camera.experiments import demo_report
        old, new = demo_report(), demo_report(include_m5=True)
        self.assertEqual(list(new["routing"]),["M1","M2","M3","M4","M5"])
        for before,after in zip(old["products"],new["products"]):
            for policy, result in before["policies"].items():
                self.assertEqual(result,{k:after["policies"][policy][k] for k in result})
