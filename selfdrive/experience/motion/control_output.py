"""Narrow LongControl output seam; the switch is constructor-injected, off.

Only a newly computed local command is stamped here. The stamp says nothing
about upstream sensor/model producer age. ``t_since_plan`` is receive age; its
budget is a bypass condition, never proof of source freshness.
"""
from ..contracts import SourceStamp
from .signals import MotionSample, finite_number
from .smoothing import AccelerationCommandSmoother


class LocalAccelerationCommandShaper:
  def __init__(self, enabled=False):
    self.smoother = AccelerationCommandSmoother(enabled=enabled)
    self.epoch = 0
    self.sequence = 0
    self.last_result = None

  @property
  def enabled(self):
    return self.smoother.enabled

  def reset(self):
    self.smoother.reset()
    self.epoch += 1
    self.sequence = 0
    self.last_result = None

  def update(self, baseline, *, lower, upper, now_ns, pid_active, can_valid,
             can_timeout, brake_pressed, gas_pressed, soft_hold, plan_receive_age_s):
    # Preserve the original object/value without timestamp work when off.
    if not self.enabled:
      self.smoother.reset()
      self.last_result = None
      return baseline
    self.sequence += 1
    epoch = 'local_command_epoch/' + str(self.epoch)
    sample = MotionSample(baseline, 'acceleration_command', 'm/s^2',
                          SourceStamp('longcontrol.output', 'unknown', 'monotonic', now_ns,
                                      sequence=self.sequence, epoch_id=epoch), True, 'ok', 'local_command_computation')
    bypass = (pid_active is not True or can_valid is not True or can_timeout is not False or
              brake_pressed is not False or gas_pressed is not False or soft_hold is not False or
              not finite_number(plan_receive_age_s) or not 0 <= plan_receive_age_s <= 0.1)
    self.last_result = self.smoother.update(sample, now_ns=now_ns, clock_domain='monotonic',
                                           epoch_id=epoch, lower=lower, upper=upper, bypass=bypass)
    return baseline if self.last_result.value is None else self.last_result.value
