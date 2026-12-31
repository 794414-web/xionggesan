"""Single-writer paths for public runtime channels; construction performs no I/O."""
from dataclasses import dataclass
import os
from opendbc.feature_compat import resolve_environment


@dataclass(frozen=True)
class FeaturePaths:
  traffic_light_state: str
  navigation_light_ahead: str
  navigation_lights: str
  navigation_goal: str
  command_audit_dir: str
  traffic_light_audit_dir: str

  @classmethod
  def from_environment(cls, env, runtime_dir='/dev/shm'):
    runtime_dir = '/dev/shm' if runtime_dir is None else str(runtime_dir)
    def selected(name, default):
      value = resolve_environment(name, env)
      return default if value is None else value
    return cls(
      selected('OP_TRAFFIC_LIGHT_STATE_PATH', os.path.join(runtime_dir, 'op_traffic_light_state')),
      selected('OP_NAV_LIGHT_AHEAD_PATH', os.path.join(runtime_dir, 'op_navigation_light_ahead')),
      selected('OP_NAV_LIGHTS_PATH', os.path.join(runtime_dir, 'op_navigation_lights')),
      '/tmp/op_navigation_goal',
      selected('OP_COMMAND_AUDIT_DIR', '/tmp/op_command_audit'),
      '/tmp/op_traffic_light_audit')
