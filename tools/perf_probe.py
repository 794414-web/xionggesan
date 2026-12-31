#!/usr/bin/env python3
"""Read-only modelV2 performance observer; no zero-filled health conclusions.

fill_model_msg.py writes modelExecutionTime (seconds) and frameDropPerc (already
percent) at modelV2 TOP LEVEL. Only newly updated, valid and alive events count
as usable measurements. Zero execution time is unknown; zero drop is valid.
CPU is percent of one logical core (a multithreaded process may exceed 100%).
"""
import argparse
from collections import Counter
import math
import os
import time

if __package__:
  from .neta_log import boolean, get, number
else:
  from neta_log import boolean, get, number

PROC_HINTS = ('modeld', 'carrot_man', 'carrot_serv', 'card', 'controlsd', 'locationd')


class ModelWindow:
  def __init__(self):
    self.execs = []
    self.drops = []
    self.counts = Counter()

  def observe(self, model, *, updated, valid, alive):
    if updated is not True:
      return
    self.counts['new_messages'] += 1
    if valid is not True or alive is not True:
      self.counts['invalid_or_not_alive'] += 1
      return
    for field, values in (('modelExecutionTime', self.execs), ('frameDropPerc', self.drops)):
      raw = get(model, field)
      value = number(raw)
      if value is None:
        self.counts[field + ('_missing' if raw is None else '_nonfinite_or_type')] += 1
      elif field == 'modelExecutionTime' and value <= 0:
        self.counts[field + '_nonpositive'] += 1
      elif field == 'frameDropPerc' and not 0 <= value <= 100:
        self.counts[field + '_out_of_range'] += 1
      else:
        values.append(value * 1000 if field == 'modelExecutionTime' else value)

  def summary(self):
    return {
      'counts': dict(self.counts),
      'exec_samples': len(self.execs),
      'exec_avg_ms': sum(self.execs) / len(self.execs) if self.execs else None,
      'exec_max_ms': max(self.execs) if self.execs else None,
      'drop_samples': len(self.drops),
      'drop_avg_percent': sum(self.drops) / len(self.drops) if self.drops else None,
    }


def parse_proc_stat(text):
  """/proc/[pid]/stat comm may contain spaces and ')'; tail starts at field 3."""
  begin, end = text.find('('), text.rfind(')')
  if begin < 0 or end <= begin:
    raise ValueError('invalid stat comm')
  tail = text[end + 1:].split()
  if len(tail) < 20:
    raise ValueError('short proc stat')
  utime, stime, start = int(tail[11]), int(tail[12]), int(tail[19])
  if min(utime, stime, start) < 0:
    raise ValueError('negative proc stat')
  return {'ticks': utime + stime, 'starttime': start, 'comm': text[begin + 1:end]}


def _proc_jiffies(pid, proc_root='/proc'):
  # Process-wide /proc/PID/stat already includes all threads. Summing a changing
  # task directory loses exited threads and can manufacture negative deltas.
  try:
    with open(os.path.join(proc_root, str(pid), 'stat'), encoding='utf-8') as stream:
      return parse_proc_stat(stream.read())
  except (OSError, ValueError, IndexError):
    return None


def read_cpu(proc_root='/proc'):
  out = {}
  try:
    pids = [p for p in os.listdir(proc_root) if p.isdigit()]
  except OSError:
    return out
  for pid in pids:
    try:
      with open(os.path.join(proc_root, pid, 'cmdline'), 'rb') as stream:
        cmd = stream.read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except OSError:
      continue
    for hint in PROC_HINTS:
      if hint in cmd:
        out.setdefault(hint, {})[pid] = _proc_jiffies(pid, proc_root)
        break
  return out


def cpu_percent(previous, current, dt, hz):
  """Require the same process identities and monotonic counters for aggregation."""
  if number(dt) is None or number(hz) is None or dt <= 0 or hz <= 0:
    return None
  if not previous or not current or set(previous) != set(current):
    return None
  total = 0
  for pid, cur in current.items():
    prev = previous[pid]
    if cur is None or prev is None or cur['starttime'] != prev['starttime']:
      return None
    delta = cur['ticks'] - prev['ticks']
    if delta < 0:
      return None
    total += delta
  return total / hz / dt * 100


def fmt_cpu(prev, cur, dt, hz):
  parts = []
  for hint in PROC_HINTS:
    if hint in prev or hint in cur:
      pct = cpu_percent(prev.get(hint), cur.get(hint), dt, hz)
      parts.append('%s=%s' % (hint, 'unknown' if pct is None else '%.1f%%' % pct))
  return ' '.join(parts) if parts else '(CPU unknown: no proc matched)'


def format_window(window):
  s = window.summary()
  execution = ('unknown' if s['exec_avg_ms'] is None else
               'avg=%.2fms max=%.2fms' % (s['exec_avg_ms'], s['exec_max_ms']))
  drop = 'unknown' if s['drop_avg_percent'] is None else '%.2f%%' % s['drop_avg_percent']
  return 'exec %s n=%d drop=%s n=%d counters=%s' % (
    execution, s['exec_samples'], drop, s['drop_samples'], s['counts'])


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--secs', type=float, default=30.0)
  ap.add_argument('--interval', type=float, default=1.0)
  args = ap.parse_args(argv)
  if any(not math.isfinite(x) or x <= 0 for x in (args.secs, args.interval)):
    ap.error('secs and interval must be finite and >0')
  import cereal.messaging as messaging
  sm = messaging.SubMaster(['modelV2'])
  hz = os.sysconf('SC_CLK_TCK')
  start = last = time.monotonic()
  previous_cpu = read_cpu()
  window = ModelWindow()
  total = ModelWindow()
  print('perf_probe: modelV2 top-level seconds/percent; CPU per logical core', flush=True)
  try:
    while time.monotonic() - start < args.secs:
      sm.update(50)
      fields = {'updated': boolean(sm.updated.get('modelV2')),
                'valid': boolean(sm.valid.get('modelV2')), 'alive': boolean(sm.alive.get('modelV2'))}
      if fields['updated'] is True:
        model = sm['modelV2']
        window.observe(model, **fields)
        total.observe(model, **fields)
      now = time.monotonic()
      if now - last >= args.interval:
        current_cpu = read_cpu()
        print('t=%.1fs %s | %s' % (now - start, format_window(window),
              fmt_cpu(previous_cpu, current_cpu, now - last, hz)), flush=True)
        last, previous_cpu, window = now, current_cpu, ModelWindow()
  except KeyboardInterrupt:
    pass
  # Include the last partial reporting window in the aggregate.
  elapsed = time.monotonic() - start
  print('done: %.1fs new_message_hz=%.2f %s' % (
    elapsed, total.counts['new_messages'] / max(elapsed, 1e-9), format_window(total)), flush=True)


if __name__ == '__main__':
  main()
