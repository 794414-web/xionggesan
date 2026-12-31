#!/usr/bin/env python3
"""Thin check-only CLI; tools/runtime_preflight.py owns every profile check."""
import argparse
import importlib.util
import json
from pathlib import Path


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
  parser.add_argument('--profile', required=True)
  parser.add_argument('--check-only', action='store_true', required=True)
  args = parser.parse_args(argv)
  root = args.root.resolve(strict=True)
  # Load the sole stdlib checker by exact path; no sys.path fallback or subject shim.
  spec = importlib.util.spec_from_file_location('runtime_preflight_entry', root/'tools/runtime_preflight.py')
  checker = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(checker)
  result = checker.check(root, args.profile)
  print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
  return 0 if result['success'] else 2


if __name__ == '__main__':
  raise SystemExit(main())
