"""Run the real shell entry points with a private PATH containing no network clients."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class DeploymentNames(unittest.TestCase):
  def simulate(self, name, *args, **settings):
    with tempfile.TemporaryDirectory() as tmp:
      base = Path(tmp)
      tools = base / 'tools'
      tools.mkdir()
      script = tools / name
      script.write_bytes((ROOT / 'tools' / name).read_bytes())
      (tools / 'op_service.sh').write_bytes((ROOT / 'tools/op_service.sh').read_bytes())
      (base / 'uv.lock').symlink_to(ROOT / 'uv.lock')
      for folder in ('selfdrive', 'system', 'opendbc_repo'):
        (base / folder).symlink_to(ROOT / folder, target_is_directory=True)
      if settings.get('WITH_SOURCE'):
        for entry in (ROOT / 'tools').glob('*.py'):
          (tools / entry.name).symlink_to(entry)
      for cmd in ('dirname', 'date', 'python3', 'sha256sum'):
        (base / cmd).symlink_to('/usr/bin/' + cmd)
      for cmd in ('ssh', 'scp', 'mkdir'):
        stub = base / cmd
        stub.write_text('#!/bin/bash\necho "TRACE ${0##*/} $*"\nif [[ $* == *"bash -seu"* ]]; then\n  while IFS= read -r line; do echo "$line"; done\n  exit "${TARGET_RC:-0}"\nfi\nif [[ $* == *" --probe "* || $* == *" -c "* ]]; then exit "${PROBE_RC:-0}"; fi\n')
        stub.chmod(0o700)
      settings.setdefault('ROOT', '/srv/current/OP')
      return subprocess.run(['/bin/bash', str(script), 'dummy.invalid', *args], env={'PATH':tmp, 'HOME':tmp, **settings},
                            cwd=base, text=True, capture_output=True, timeout=10)

  def test_no_implicit_upload(self):
    for script in ('deploy_navbridge.sh', 'deploy_tl_vision.sh', 'deploy_trafficlight.sh'):
      for option in ([], ['--help'], ['--typo']):
        x = self.simulate(script, *option)
        self.assertEqual(x.returncode, 2 if option == ['--typo'] else 0)
        self.assertNotIn('TRACE', x.stdout)

  def test_target_required_before_remote_changes(self):
    for script in ('deploy_navbridge.sh', 'deploy_tl_vision.sh', 'deploy_trafficlight.sh'):
      x = self.simulate(script, '--upload', ROOT='')
      self.assertEqual(x.returncode, 2)
      self.assertNotIn('TRACE', x.stdout)
      x = self.simulate(script, '--upload', '--restart', TARGET_RC='1', WITH_SOURCE='1')
      self.assertEqual(x.returncode, 1)
      self.assertIn('WorkingDirectory', x.stdout)
      self.assertIn('ExecStart', x.stdout)
      self.assertIn('sha256sum --check', x.stdout)
      self.assertNotRegex(x.stdout, 'TRACE scp|cp -a|systemctl restart')

  def test_reports_leave_source_untouched(self):
    x = self.simulate('deploy_tl_vision.sh', '--lights', '--report', '--cmds')
    self.assertEqual(x.returncode, 0, x.stderr)
    self.assertNotIn('TRACE scp', x.stdout)
    self.assertNotRegex(x.stdout, 'bak_tlvis|os.makedirs|systemctl restart| --probe ')
    self.assertIn('tools.assistant_command_audit', x.stdout)

  def test_invalid_options_rejected(self):
    for opts in (['--hz'], ['--hz', 'inf'], ['--expose','-1'], ['--off','--enable'], ['--upload','--unknown']):
      x = self.simulate('deploy_tl_vision.sh', *opts)
      self.assertEqual(x.returncode, 2, opts)
      self.assertNotIn('TRACE', x.stdout)

  def test_upload_must_pass_check_first(self):
    for script in ('deploy_navbridge.sh', 'deploy_tl_vision.sh'):
      x = self.simulate(script, '--upload', '--restart', PROBE_RC='2')
      self.assertEqual(x.returncode, 2)
      self.assertNotRegex(x.stdout, 'TRACE scp|cp -a|systemctl restart')

  def test_upload_order(self):
    for name, count in [('deploy_navbridge.sh', 3), ('deploy_tl_vision.sh', 13), ('deploy_trafficlight.sh', 6)]:
      x = self.simulate(name, '--upload', '--restart', WITH_SOURCE='1')
      self.assertEqual(x.returncode, 0, x.stderr)
      self.assertEqual(x.stdout.count('TRACE scp '), count)
      if name != 'deploy_navbridge.sh':
        # The command writer and reader must use the same tuple contract.
        for module in ('carrot_man', 'carrot_serv'):
          self.assertIn(f'dummy.invalid:/srv/current/OP/selfdrive/carrot/{module}.py', x.stdout)
      self.assertLess(x.stdout.index('cp -a --parents'), x.stdout.index('TRACE scp '))
      self.assertLess(x.stdout.rindex('TRACE scp '), x.stdout.index('systemctl restart'))
      self.assertGreater(x.stdout.rindex('sha256sum --check'), x.stdout.rindex('TRACE scp '))
      self.assertNotIn('python tools/trafficlight_selftest.py', x.stdout)

  def test_coordinates(self):
    coordinates = dict(OP_NAV_POSITION='1,2', OP_NAV_DESTINATION='3,4')
    for env, expected in [({}, None), (coordinates, '1,2 --dest=3,4'),
                          (dict(coordinates, OP_NAV_POSITION='0,0', OP_NAV_DESTINATION='4,5'), '0,0 --dest=4,5'),
                          (dict(coordinates, OP_NAV_POSITION=''), None)]:
      with self.subTest(env=env):
        x = self.simulate('deploy_navbridge.sh', '--probe-lights', **env)
        self.assertEqual(x.returncode, 0, x.stderr)
        calls = [s for s in x.stdout.splitlines() if s.startswith('TRACE ssh') and '--probe-lights' in s]
        self.assertEqual(len(calls), int(expected is not None))
        if expected: self.assertIn('--pos=' + expected, calls[0])

  def test_vision(self):
    x = self.simulate('deploy_tl_vision.sh', '--off', '--hz', '3', '--cmds', '--lights', '--preflight', '--report')
    self.assertEqual(x.returncode, 0, x.stderr)
    for name in ('TrafficLightVisionEnabled', 'TrafficLightVisionFrequencyHz', 'TrafficLightFusionMode', 'tools.assistant_command_audit',
                 'tools.experience_diagnostics', '/dev/shm/op_navigation_light_ahead', '/dev/shm/op_navigation_lights',
                 '/dev/shm/op_traffic_light_state', '/tmp/op_command_audit', '/tmp/op_traffic_light_audit', '未检查相机'):
      self.assertIn(name, x.stdout)
    self.assertNotRegex(x.stdout, 'TLVisionEnable|TLVisionHz|TLFusionMode|相机都就绪')

  def test_failed_probe_stops_enable(self):
    x = self.simulate('deploy_tl_vision.sh', '--enable', '--restart', PROBE_RC='2')
    self.assertEqual(x.returncode, 2)
    self.assertNotIn('systemctl restart', x.stdout)
    self.assertNotIn("f.write(b'1')", x.stdout)

  def test_disable_remains_available(self):
    x = self.simulate('deploy_tl_vision.sh', '--off', '--restart', '--hz', '4', PROBE_RC='2')
    self.assertIn("os.path.join(d, 'TrafficLightVisionEnabled')", x.stdout)
    self.assertIn("f.write(b'0')", x.stdout)
    self.assertNotIn('systemctl restart', x.stdout)
    self.assertNotIn("f.write(b'4')", x.stdout)
    self.assertEqual(x.returncode, 2)

  def test_invalid_coordinate_stops_before_remote_access(self):
    x = self.simulate('deploy_navbridge.sh', '--probe-lights', OP_NAV_POSITION='91,0', OP_NAV_DESTINATION='1,2')
    self.assertNotEqual(x.returncode, 0)
    self.assertIn('Out of range', x.stderr)
    self.assertNotIn('TRACE', x.stdout)


if __name__ == '__main__':
  unittest.main()
