"""Public parameter vocabulary and side-effect-free environment access."""
from types import MappingProxyType

# Keep the canonical names and their persistence classes in declaration order.
PARAM_POLICIES = MappingProxyType({
  'CruiseEngagementRequest': 'never_replay_transient_request',
  'CruiseSetSpeedRequestKph': 'never_replay_transient_request',
  'CruiseSpeedOffsetRequestKph': 'never_replay_transient_request',
  'NetaCruiseTargetKph': 'preserve_valid_persistent',
  'FanManualControlEnabled': 'preserve_valid_persistent',
  'FanManualSpeedPercent': 'preserve_valid_persistent',
  'HighBeamPulseCountRequest': 'never_replay_transient_request',
  'HighBeamPulseIntervalMs': 'preserve_valid_persistent',
  'LaneChangeSignalRequest': 'never_replay_transient_request',
  'DynamicCruiseSpeedEnabled': 'preserve_valid_persistent',
  'DynamicCruiseSpeedMaxKph': 'preserve_valid_persistent',
  'DynamicCruiseSpeedMaxPercent': 'preserve_valid_persistent',
  'AccResumeOnAcceleratorEnabled': 'preserve_valid_persistent',
  'AccResumeMinimumSpeedKph': 'preserve_valid_persistent',
  'DriverSteeringWeight': 'preserve_valid_persistent',
  'AccResumeOnClosingGapEnabled': 'preserve_valid_persistent',
  'HighBeamControlMode': 'preserve_valid_persistent',
  'HighBeamPulseCount': 'preserve_valid_persistent',
  'LateralOffsetTestMode': 'preserve_valid_persistent',
  'LaneCenteringAutoResumeEnabled': 'preserve_valid_persistent',
  'BrakeCancelsLaneCentering': 'preserve_valid_persistent',
  'SteeringButtonLayout': 'preserve_valid_persistent',
  'LaneCenteringIconMode': 'preserve_valid_persistent',
  'StockLongitudinalSwitchMaxSteeringAngleDeg': 'preserve_valid_persistent',
  'StockLongitudinalSwitchMaxLeadDistanceM': 'preserve_valid_persistent',
  'StockLongitudinalSwitchMaxEgoSpeedKph': 'preserve_valid_persistent',
  'StockLongitudinalSwitchMaxLeadSpeedKph': 'preserve_valid_persistent',
  'SteerResponseMode': 'preserve_valid_persistent',
  'DoublePressLaneChangeEnabled': 'preserve_valid_persistent',
  'DbcDebugEnabled': 'preserve_valid_persistent',
  'DbcDebugSignalFilter': 'preserve_valid_persistent',
  'Neta193TransmitEnabled': 'quarantine_control_enable',
  'Neta193LengthOverrideEnabled': 'quarantine_diagnostic_no_activation',
  'Neta193Byte3Override': 'quarantine_diagnostic_no_activation',
  'Neta193Byte6Override': 'quarantine_diagnostic_no_activation',
  'Neta193ForceRequest': 'quarantine_diagnostic_no_activation',
  'Neta193FrequencyHz': 'preserve_valid_persistent',
  'Neta08EDualBusDiagnostic': 'quarantine_diagnostic_no_activation',
  'Neta08EAccelOverrideCentiMS2': 'quarantine_diagnostic_no_activation',
  'Neta08EUseStockTemplate': 'preserve_missing_semantics',
  'TrafficLightFusionMode': 'preserve_valid_persistent',
  'TrafficLightVisionEnabled': 'preserve_valid_persistent',
  'TrafficLightVisionFrequencyHz': 'preserve_valid_persistent',
  'TrafficLightVisionModelPath': 'preserve_valid_persistent',
})
PUBLIC_PARAM_KEYS = tuple(PARAM_POLICIES)


def resolve_environment(public_name, env):
  return env.get(public_name)


def environment_value(public_name, env, default=None):
  value = resolve_environment(public_name, env)
  return default if value is None else value
