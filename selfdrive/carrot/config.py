"""Compatibility import for the explicit navigation parameter adapter.

New consumers use FeatureParams with NavigationParamsAdapter. Importing this shim
no longer creates files; accessing the historical singleton constructs it explicitly.
"""
from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
UnifiedParams = NavigationParamsAdapter


def __getattr__(name):
  if name == 'unified_params':
    return NavigationParamsAdapter()
  raise AttributeError(name)
