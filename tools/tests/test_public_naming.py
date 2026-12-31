"""Offline naming checks, including the actual compiled forwarding hook."""
import ast
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
DBC = ROOT / 'opendbc_repo/opendbc'


class PublicNaming(unittest.TestCase):
  def test_default_sources(self):
    for name in ('neta_forwarding_compat.h', 'safety_neta.h'):
      with self.subTest(header=name):
        source = (DBC / 'safety/safety' / name).read_text(encoding='utf-8')
        modes = set(re.findall(r'\b\w+_FWD_MODE\b', source))
        self.assertEqual(modes, {'NETA_08E_FWD_MODE', 'NETA_193_FWD_MODE'})

  def test_forwarding_options(self):
    tree = ast.parse((ROOT / 'tools/tests/test_safety_canfd_boundary.py').read_bytes())
    leaves = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == 'CLASSIC_LEAVES')
    source = leaves + '\nint forward(int bus, int addr) { return neta_fwd_hook(bus, addr); }\n'

    def compile_hook(**options):
      cmd = ['clang', '-O2', '-std=gnu11', '-I', str(ROOT / 'panda/board'), '-I.', '-x', 'c', '-c', '-', '-o', '-']
      result = subprocess.run(cmd + [f'-D{k}={v}' for k, v in options.items()], input=source.encode(), cwd=DBC / 'safety',
                              capture_output=True, timeout=20)
      self.assertEqual(result.returncode, 0, result.stderr)
      return result.stdout

    default = compile_hook()
    for msg in ('08E', '193'):
      with self.subTest(msg=msg):
        variants = [compile_hook(**{f'NETA_{msg}_FWD_MODE': value}) for value in range(3)]
        self.assertEqual(variants[1], default)
        self.assertEqual(len(set(variants)), 3)


if __name__ == '__main__':
  unittest.main()
