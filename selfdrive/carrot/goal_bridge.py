"""App destination handoff; no messaging, parameters, network or device access.

The text is compatible with nav_route_bridge.read_goal: lat,lon. Its mtime
reflects a successful destination write, never a generic App heartbeat. These
coordinates do not identify WGS84/GCJ-02 or authenticate the original App time.
"""
import math
import os
import stat
import tempfile
from pathlib import Path

from openpilot.selfdrive.experience.paths import FeaturePaths

GOAL_PATH = FeaturePaths.from_environment(os.environ).navigation_goal


def normalize_goal(x, y):
  """Return finite China-range (lat, lon), accepting either input order."""
  if isinstance(x, bool) or isinstance(y, bool):
    return None
  try:
    x, y = float(x), float(y)
  except (TypeError, ValueError, OverflowError):
    return None
  if not math.isfinite(x) or not math.isfinite(y):
    return None
  if 15.0 <= x <= 55.0 and 70.0 <= y <= 140.0:
    return x, y
  if 70.0 <= x <= 140.0 and 15.0 <= y <= 55.0:
    return y, x
  return None


class GoalPublisher:
  def __init__(self, path=GOAL_PATH):
    self.path = Path(path)
    self.last_source_mono = None
    self.last_error = ''
    self._last_goal = None
    self._owned = None

  @staticmethod
  def _signature(st):
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size

  def _owns_output(self):
    if self._owned is None:
      return False
    expected, body = self._owned
    try:
      before = self.path.lstat()
      return (stat.S_ISREG(before.st_mode) and self._signature(before) == expected
              and self.path.read_bytes() == body
              and self._signature(self.path.lstat()) == expected)
    except OSError:
      return False

  def _clear_owned(self):
    self._last_goal = None
    self.last_source_mono = None
    if not self._owns_output():
      self._owned = None
      return
    try:
      self.path.unlink()
      self._owned = None
    except OSError as exc:
      # Retain ownership for an explicit invalid destination retry, not a heartbeat.
      self.last_error = str(exc)

  def update(self, payload, source_mono):
    """Return normalized explicit goal or None; ordinary packets do nothing.

    Deduplication is committed only after replace succeeds. A failed write does
    not prevent the rest of CarrotServ.update from handling its ordinary fields.
    Ownership checking protects an independently replaced file in the normal
    single-writer service model; it is not a cross-process locking protocol.
    """
    if 'goalPosX' not in payload and 'goalPosY' not in payload:
      return None
    goal = normalize_goal(payload.get('goalPosX'), payload.get('goalPosY'))
    if goal is None:
      self._clear_owned()
      return None
    if goal == self._last_goal and self._owns_output():
      return goal
    body = ('%.10f,%.10f\n' % goal).encode('ascii')
    tmp = None
    try:
      # Same directory and filesystem; readers never observe the temporary body.
      with tempfile.NamedTemporaryFile(mode='wb', dir=self.path.parent,
                                      prefix='.' + self.path.name + '.', suffix='.tmp',
                                      delete=False) as f:
        tmp = Path(f.name)
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
        identity = self._signature(os.fstat(f.fileno()))
      os.replace(tmp, self.path)
      tmp = None
      # Rename may change ctime. Bind only if the path still identifies our file.
      current = self.path.lstat()
      if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
          identity[0], identity[1], identity[4], identity[2]):
        raise OSError('goal file replaced concurrently')
      self._owned = (self._signature(current), body)
      self._last_goal = goal
      self.last_source_mono = source_mono
      self.last_error = ''
    except OSError as exc:
      self.last_error = str(exc)
      self._clear_owned()
    finally:
      if tmp is not None:
        try:
          tmp.unlink()
        except OSError:
          pass
    return goal
