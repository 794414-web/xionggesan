"""Optional Linux display bridge. Feed the R5 ROAD consumer's JSON lines on stdin."""
import fcntl
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

# Native byte order, shared only between processes on this host.
PACKET = struct.Struct('=QQQIBBBB')
LINE = {'unknown': 0, 'missing': 0, 'solid': 1, 'dashed': 2}


class Preview:
  def __init__(self):
    self.previous = None

  def encode(self, row, now):
    frame, sof, eof, finish = (row[key] for key in ('frame', 'sof', 'eof', 'finish'))
    if any(type(v) is not int for v in (frame, sof, eof, finish)):
      raise ValueError('invalid frame or timestamp')
    if not (0 <= frame < 2**32 and 0 < sof <= eof <= finish <= now and now - sof <= 450_000_000):
      self.previous = None
      return b''
    left, right = row['labels']
    current = (LINE[left], LINE[right])
    shown = (0, 0)
    if self.previous:
      last_frame, last_sof, last_eof, last = self.previous
      if not (0 < (frame - last_frame) % 2**32 < 2**31 and last_sof < sof and last_eof < eof):
        self.previous = None
        return b''
      if sof - last_sof <= 750_000_000:
        shown = tuple(a if a == b else 0 for a, b in zip(current, last))
    self.previous = frame, sof, eof, current
    return PACKET.pack(sof, eof, finish, frame, 1, *shown, 0)


def main():
  directory = Path(os.environ['Q8B_LANE_PREVIEW_DIR']).resolve(strict=True)
  info = directory.stat()
  if directory.parent != Path('/dev/shm') or info.st_uid != os.getuid() or info.st_mode & 0o077:
    raise ValueError('use a private directory in /dev/shm')
  preview = Preview()
  target = directory / 'lane.v1'
  with (directory / 'writer.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      for line in sys.stdin:
        row = json.loads(line)
        if 'reason' in row:
          break
        packet = preview.encode(row, time.clock_gettime_ns(time.CLOCK_BOOTTIME))
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
          f.write(packet)
        os.replace(f.name, target)
    finally:
      target.unlink(missing_ok=True)


if __name__ == '__main__':
  main()
