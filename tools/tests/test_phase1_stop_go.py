"""Draft: inspect NETA host frames only, without starting the Params writer or transmitting CAN."""
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class TestStopGo(unittest.TestCase):
  def test_state_and_acceleration_are_from_the_same_control_tick(self):
    from unittest.mock import Mock

    from cereal import car, log
    from openpilot.selfdrive.controls import controlsd

    class Inputs(dict):
      frame = 1
      recv_frame = {"longitudinalPlan": 1}

    cs = car.CarState.new_message()
    cs.gearShifter, cs.cruiseState.enabled = "drive", True
    sm = Inputs(carState=cs, onroadEvents=[], selfdriveState=SimpleNamespace(enabled=True, active=True),
                liveParameters=SimpleNamespace(stiffnessFactor=1., steerRatio=15., angleOffsetDeg=0., roll=0.),
                modelV2=log.ModelDataV2.new_message(), radarState=log.RadarState.new_message(),
                carrotMan=SimpleNamespace(vTurnSpeed=250), lateralPlan=SimpleNamespace(useLaneLines=False),
                longitudinalPlan=SimpleNamespace())
    state = car.CarControl.Actuators.LongControlState
    controls = SimpleNamespace(sm=sm, vision_gate=controlsd.VisionLeadGate(),
                               CP=Mock(brand="neta", openpilotLongitudinalControl=True), CI=Mock(),
                               update_control_param=Mock(), sr=1., custom_sr=0., custom_sr2=0., custom_sr_speed=0.,
                               custom_sr_speed2=0., VM=Mock(), LoC=Mock(long_control_state=state.stopping), LaC=Mock(),
                               desired_curvature=0., steer_limited_by_controls=False)
    controls.VM.calc_curvature.return_value = 0.
    controls.LaC.update.return_value = (0., 0., None)

    def transition(*_):
      controls.LoC.long_control_state = state.starting
      return .25, .25, 0.

    controls.LoC.update.side_effect = transition
    sm["radarState"].leadOne = dict(status=True, radar=True, dRel=12., vRel=-2.)
    with patch.object(controlsd, "effective_radar_state", return_value=sm["radarState"]) as select:
      cc, _ = controlsd.Controls.state_control(controls)
    select.assert_called_once()
    self.assertTrue(cc.hudControl.leadVisible)
    self.assertEqual((cc.hudControl.leadDistance, cc.hudControl.leadRelSpeed), (12., -2.))
    self.assertTrue(cc.longActive)
    self.assertEqual(cc.actuators.longControlState, state.starting)
    self.assertEqual(cc.actuators.accel, .25)

  def test_positive_slew_does_not_accumulate_during_lead_braking_or_hold(self):
    from cereal import car
    from opendbc.car.neta import carcontroller as neta
    from opendbc.car.neta.values import CAR, DBC

    cp = SimpleNamespace(carFingerprint=CAR.NETA_L_ARS513.value, openpilotLongitudinalControl=True)
    dbc = DBC[cp.carFingerprint][neta.Bus.pt]
    out = car.CarState.new_message()
    out.gearShifter, out.vEgo = "drive", 1.0
    out.canValid = out.cruiseState.enabled = True
    cs = SimpleNamespace(out=out, netacc_session=True, acc_enabled=True, _neta_command_valid=True,
                         stock_08e=bytes(16), Fr02_08E_raw_msg={}, ihbcstate=0)
    cmd = car.CarControl.new_message()
    cmd.enabled = cmd.longActive = True
    cmd.actuators.longControlState = neta.LongCtrlState.pid
    cmd.actuators.accel = 0.8
    cmd.hudControl.leadDistance, cmd.hudControl.leadRelSpeed = 6.0, -1.0

    def config(path, *_):
      if path == "/tmp/neta_acceleration_slew_limit":
        return StringIO(slew)
      raise FileNotFoundError(path)

    slew = "1.0"
    with (patch.object(neta, "open", create=True, side_effect=config), patch.object(neta, "time") as clock,
          patch.object(neta, "Params") as params, patch.object(neta, "threading"),
          patch.object(neta, "CanBus", return_value=SimpleNamespace(ECAN=0, CAM=2)),
          patch.object(neta.CarController, "_build_state_messages")):  # unrelated buttons and lane-change IPC
      params.return_value.get.return_value = None
      params.return_value.get_int.return_value = 60
      controller = neta.CarController({neta.Bus.pt: dbc, neta.Bus.cam: dbc}, cp)

      def frame(i):
        clock.monotonic.return_value = 10.0 + i * 0.02
        cs._neta_command_ns = 10_000_000_000 + i * 20_000_000
        _, messages = controller.update(cmd.as_reader(), cs, cs._neta_command_ns)
        data, = [data for addr, data, bus in messages if addr == 0x08E and bus == 0]
        self.assertEqual(data[12] & 7, 1)
        self.assertTrue(data[14] & 0x10)
        return (((data[13] << 3) | (data[14] >> 5)) - 1023) * neta.ACCEL_K

      tolerance = neta.ACCEL_K / 2
      self.assertAlmostEqual(frame(0), -2.8, delta=tolerance)
      cmd.hudControl.leadDistance, cmd.hudControl.leadRelSpeed = 20.0, 2.0
      for i in range(1, 76):  # 1.5 s latch while the planner still asks for propulsion
        self.assertAlmostEqual(frame(i), -2.8, delta=tolerance)
      self.assertAlmostEqual(frame(76), 0.02, delta=tolerance)
      cmd.actuators.longControlState = neta.LongCtrlState.stopping
      self.assertEqual(frame(77), 0.0)
      cmd.actuators.longControlState = neta.LongCtrlState.pid
      self.assertAlmostEqual(frame(78), 0.02, delta=tolerance)
      slew = "off"
      self.assertAlmostEqual(frame(79), 0.8, delta=tolerance)
