"""Corrupt bytes must revoke a confirmed visual vote on the same tick."""
import time
import unittest

from tools.tests import test_carrot_nav_contracts as nav


class VisionDecodeTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    fixture = nav.ActualVisionFusionConsumerTests
    cls.addClassCleanup(fixture.doClassCleanups)
    fixture.setUpClass()
    cls.addClassCleanup(fixture.tearDownClass)

  def check_corruption(self, embedded):
    case = nav.ActualVisionFusionConsumerTests()
    case.setUp()
    p = case.p
    state = case.carrot_module.TrafficState
    start = 10_000_000_000
    case._publish(seq=0, source_time_ns=start)
    case._tick(start + 10_000_000)
    self.assertEqual(p.trafficState, state.red)
    case._publish(seq=1, source_time_ns=start + 100_000_000)
    case._tick(start + 150_000_000)
    self.assertEqual(p.trafficState, state.green)
    self.assertEqual(p._visionEvaluation.fusion_state, 2)
    previous = p._visionWatermark
    self.assertTrue(previous.confirmed)
    old = case.vision_file.read_bytes()
    case._publish(seq=2, source_time_ns=start + 200_000_000)
    fresh = case.vision_file.read_bytes()
    bad = fresh[:1] + b'\xff' + fresh[1:] if embedded else b'\xff'
    case.vision_file.write_bytes(bad)
    p.trafficState = state.red
    case._tick(start + 220_000_000)
    revoked = previous._replace(confirmed=False, fusion_state=0)
    self.assertEqual(p._visionEvaluation.reason, 'observation_missing')
    self.assertEqual(p._visionEvaluation.fusion_state, 0)
    self.assertEqual(p._visionWatermark, revoked)
    self.assertEqual(p.trafficState, state.red)
    case.vision_file.write_bytes(old)
    case._tick(start + 240_000_000)
    self.assertEqual(p._visionEvaluation.reason, 'duplicate_observation')
    self.assertEqual(p._visionEvaluation.fusion_state, 0)
    self.assertEqual(p._visionWatermark, revoked)
    self.assertEqual(p.trafficState, state.red)
    case._publish(seq=2, source_time_ns=start + 200_000_000)
    case._tick(start + 260_000_000)
    self.assertTrue(p._visionWatermark.confirmed)
    self.assertEqual(p._visionWatermark.sequence, 2)
    self.assertEqual(p._visionEvaluation.fusion_state, 2)
    self.assertEqual(p.trafficState, state.green)
    case.vision_file.write_bytes(bad)
    p.trafficState = state.red
    p.extTrafficState = 2
    p.extTrafficStateT = time.monotonic()
    case._tick(start + 280_000_000)
    self.assertEqual(p._visionEvaluation.fusion_state, 0)
    self.assertFalse(p._visionWatermark.confirmed)
    self.assertEqual(p.trafficState, state.green)

  def test_invalid_byte(self):
    self.check_corruption(False)

  def test_corrupt_new_frame(self):
    self.check_corruption(True)
