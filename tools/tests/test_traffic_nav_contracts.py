#!/usr/bin/env python3
"""Pure contracts for traffic-light approach speed and nav speed caps."""
import ast
import math
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def extract(path, names):
  src = path.read_text(encoding='utf-8')
  tree = ast.parse(src, filename=str(path))
  ns = {'math': math, 'np': np,
        'TL_COUNTDOWN_MARGIN_SEC': 1.5,
        'TL_STOPLINE_BUFFER_M': 3.0}
  got = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name in names:
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
      got.add(node.name)
  if got != set(names):
    raise AssertionError(f'missing production functions: {set(names) - got}')
  return ns


TL = extract(ROOT / 'selfdrive' / 'carrot' / 'carrot_functions.py',
             ('traffic_light_approach_speed', 'traffic_light_should_stop'))
NAV = extract(ROOT / 'selfdrive' / 'carrot' / 'carrot_serv.py',
              ('apply_navigation_speed_cap',))


class TrafficAndNavigationContracts(unittest.TestCase):
  def test_red_light_has_early_speed_cap(self):
    cap = TL['traffic_light_approach_speed'](20.0, 50.0, 'red', None)
    self.assertIsNotNone(cap)
    self.assertLess(cap, 20.0)

  def test_red_countdown_can_avoid_late_stop_when_green_before_arrival(self):
    self.assertFalse(TL['traffic_light_should_stop'](10.0, 300.0, 'red', 20.0))

  def test_green_countdown_is_not_an_immediate_go_signal(self):
    self.assertTrue(TL['traffic_light_should_stop'](20.0, 80.0, 'green', 2.0))

  def test_navigation_limit_is_hard_upper_bound(self):
    self.assertEqual(NAV['apply_navigation_speed_cap'](110.0, 80.0, True), 80.0)
    self.assertEqual(NAV['apply_navigation_speed_cap'](70.0, 80.0, True), 70.0)
    self.assertEqual(NAV['apply_navigation_speed_cap'](110.0, 0.0, True), 110.0)
    self.assertEqual(NAV['apply_navigation_speed_cap'](95.0, 80.0, True), 80.0)


if __name__ == '__main__':
  unittest.main()
