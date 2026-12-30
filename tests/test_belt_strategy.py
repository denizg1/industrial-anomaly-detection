from decimal import Decimal as D
from types import SimpleNamespace
import unittest

from factory_vision.camera.belt_routing import route_track
from factory_vision.domain import Category, TimingParameters


class MovingBeltTests(unittest.TestCase):
    def session(self, strategy="M5", quota=10, source="video"):
        return {"settings": SimpleNamespace(strategy=strategy, quota=quota, source=source,
                                            category=Category.BOTTLE)}

    def route(self, session, score, turn=0, service=100):
        start = session.get("routed",0) * 1_000_000_000
        track = SimpleNamespace(product_id=str(start), observed_ns=start, deadline_ns=start+250_000_000)
        timing = TimingParameters(D(1),D(".25"),D(0),D(".03"),D(".01"))
        result = dict(tau=.6,delta=.05,score=score,error="invalid_image" if score is None else None)
        return route_track(session,track,timing,start+turn*1000000,service*1000000,result)

    def test_late_safe_product(self):
        self.assertEqual(self.route(self.session(),.1,220)["actual_output"],"PASS")
        self.assertEqual(self.route(self.session("M4"),.1,220)["actual_output"],"REVIEW")
        self.assertEqual(self.route(self.session("M4",0),.1,220)["actual_output"],"REJECT")

    def test_deadlines_include_queue_and_turn_after_primary(self):
        for score,elapsed,gate in ((.8,210,"primary_reject"),(.6,360,"review"),(.8,510,"fallback_reject")):
            self.assertEqual(self.route(self.session(),score,elapsed-100)["exit_point"],gate)
        missed=self.route(self.session(),.8,411)
        self.assertEqual(missed["slack_ms"]["fallback_reject"],-1)
        self.assertEqual(missed["actual_output"],"PASS")
        self.assertFalse(missed["rejected_on_time"])

    def test_budget_and_reset(self):
        session=self.session()
        self.assertEqual(self.route(session,None)["actual_output"],"ERROR")
        self.assertEqual(self.route(session,.6)["actual_output"],"REVIEW")
        self.assertEqual(self.route(session,.59)["actual_output"],"PASS")
        self.assertEqual(self.route(session,.61)["actual_output"],"REJECT")
        for _ in range(8):
            self.route(session,.59)
        new=self.route(session,.59)
        self.assertEqual((new["batch"],new["position"],new["actual_output"]),(2,1,"REVIEW"))
        self.assertEqual(self.route(self.session(source="iphone"),.59)["capacity"],10)
