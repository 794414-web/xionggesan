"""Calibrated modelV2 overlay for selfdrive.carrot.web_projection.

Schema: {frameId, ttlMs, path: [[u,v],...], lanes: [{prob,points}], edges?, targets?}.
Targets are projected ground anchors, NOT image detection boxes. A missing targets
field means radar data is unavailable, while [] means no visible lead.
Coordinates are full fcam image pixels / (config.width, config.height), origin
upper-left, u right, v down; offscreen values remain unclamped for canvas clipping.
Source: modeld.py camera selection, ui.cc VIEW_FROM_DEVICE * device_from_calib,
and qt/onroad/model.cc mapLineToPolygon: calib axes forward/right/down; add live
calibration height to position.z BEFORE rotation, never to lane/edge z. Replay's
1.22m is a fixed approximation of this height. Path is a +/-0.5m yellow ribbon;
color is frontend-owned. No camera, calibration or geometry fallback is used.
"""
import time

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame


def _add_targets(result, sm, now, rotation, intrinsics, size, height):
  """The radar stream may be absent or unhealthy without invalidating lane geometry."""
  radar = sm['radarState']
  age = max(now - sm.logMonoTime['radarState'] / 1e9, now - radar.mdMonoTime / 1e9)
  if (not 0 <= age < 0.5 or abs(radar.mdMonoTime - sm.logMonoTime['modelV2']) > 200_000_000
      or any(radar.radarErrors.to_dict().values())):
    return

  path = sm['modelV2'].position
  x, z = np.asarray(path.x, dtype=float), np.asarray(path.z, dtype=float)
  good = np.isfinite(x) & np.isfinite(z)
  if not good.any():
    return
  x, z = x[good], z[good]
  targets = []
  # leadTwo can be moved closer by radard for planning. Don't display that as a measurement.
  for role, lead in (('main', radar.leadOne), ('left', radar.leadLeft), ('right', radar.leadRight)):
    if not lead.status or not (0 < lead.dRel <= 200) or not np.isfinite(lead.yRel):
      continue
    # Same axes as ModelRenderer::update_leads: radar left is positive, model right is positive.
    ground = z[np.argmin(np.abs(x - lead.dRel))] + height
    view = rotation @ np.array([lead.dRel, -lead.yRel, ground])
    if not np.isfinite(view).all() or view[2] <= 0.1:
      continue
    uv = (intrinsics @ view)[:2] / view[2] / size
    if not ((uv >= 0) & (uv <= 1)).all():
      continue
    # A cut-in can also appear in the adjacent lane list.
    if role != 'main' and targets and targets[0]['role'] == 'main':
      main = radar.leadOne
      if ((lead.radar and main.radar and lead.radarTrackId >= 0 and lead.radarTrackId == main.radarTrackId)
          or (abs(main.dRel - lead.dRel) < 2 and abs(main.yRel - lead.yRel) < 1)):
        continue
    targets.append({'role': role, 'point': uv.tolist(), 'distanceM': round(lead.dRel, 1),
                    'speedKph': round(lead.vLead * 3.6) if 0 <= lead.vLead < 120 else None})
  result.update(targets=targets, targetTtlMs=int((0.5 - age) * 1000))


def build_model_overlay(sm, *, radar_available=False):
  """Return the exact overlay schema, or None (JSON null) for unusable data."""
  try:
    services = ("modelV2", "liveCalibration", "roadCameraState", "deviceState")
    # Native UI retains calibrated extrinsics: calibration.valid is transient upstream input health.
    if not all(sm.alive[s] and (s == "liveCalibration" or sm.valid[s]) for s in services):
      return None
    model, calibration, road, device = (sm[s] for s in services)
    now = time.monotonic()
    # Receipt alone can make an old queued message look new. Compare camera EOFs
    # to each other (same boot clock), not to the browser or Python wall clock.
    ages = (now - sm.recv_time['modelV2'], now - sm.logMonoTime['modelV2'] / 1e9,
            now - sm.recv_time['roadCameraState'], abs(road.timestampEof - model.timestampEof) / 1e9)
    if not road.timestampEof or not model.timestampEof or not all(0 <= a < 0.5 for a in ages):
      return None
    rpy = np.asarray(calibration.rpyCalib, dtype=float)
    height = np.asarray(calibration.height, dtype=float)
    if (str(calibration.calStatus) != "calibrated" or rpy.shape != (3,)
        or not np.isfinite(rpy).all() or height.shape != (1,)
        or not np.isfinite(height).all() or height[0] <= 0):
      return None
    config = DEVICE_CAMERAS[(str(device.deviceType), str(road.sensor))].fcam
    size = np.asarray((config.width, config.height), dtype=float)
    intrinsics = np.asarray(config.intrinsics, dtype=float)
    if (not np.isfinite(size).all() or (size <= 0).any()
        or not np.isfinite(config.focal_length) or config.focal_length <= 0
        or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()):
      return None
    rotation = get_view_frame_from_calib_frame(*rpy, 0.0)[:, :3]

    def project(line, half_width=0.0, z_offset=0.0):
      xyz = np.column_stack((line.x, line.y, line.z)).astype(float)
      if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        raise ValueError("Missing XYZ samples")
      offsets = (-half_width, half_width) if half_width else (0.0,)
      with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        view = np.stack([xyz + (0.0, side, z_offset) for side in offsets]) @ rotation.T
        finite = np.isfinite(view).all(axis=(0, 2))
        if finite.sum() * 2 < len(xyz):
          return []
        indices = np.flatnonzero(finite & (view[:, :, 2] > 0.1).all(axis=0))
        # Keep one contiguous run: never connect across invalid samples or the near plane.
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        keep = max(runs, key=len)
        if len(keep) < 2:
          return []
        pixels = view[:, keep] @ intrinsics.T
        uv = pixels[:, :, :2] / pixels[:, :, 2:3] / size
      if not np.isfinite(uv).all():
        raise ValueError("Nonfinite image points")
      points = np.concatenate((uv[0], uv[1, ::-1])) if half_width else uv[0]
      return points.tolist()

    def lines_with_probs(lines, probs):
      if len(lines) != len(probs):
        raise ValueError("Missing probabilities")
      result = []
      for line, prob in zip(lines, probs):
        prob = float(prob)
        if not np.isfinite(prob) or not 0 <= prob <= 1:
          raise ValueError("Invalid probability")
        result.append({"prob": prob, "points": project(line)})
      return result

    if not len(model.laneLines):
      return None
    result = {"frameId": int(model.frameId), "ttlMs": int((0.5 - max(ages)) * 1000),
              "path": project(model.position, 0.5, float(height[0])),
              "lanes": lines_with_probs(model.laneLines, model.laneLineProbs)}
    edges = getattr(model, "roadEdges", ()) or ()
    if len(edges):
      result["edges"] = []
      for edge, std in zip(edges, getattr(model, "roadEdgeStds", ()) or ()):
        try:
          std = float(std)
          if np.isfinite(std) and std >= 0:
            result["edges"].extend(lines_with_probs((edge,), (max(1.0 - std, 0.0),)))
        except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
          continue
    if radar_available:
      try:
        _add_targets(result, sm, now, rotation, intrinsics, size, float(height[0]))
      except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        pass  # Optional targets must never take down the road overlay or the HUD.
    return result
  except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
    return None
