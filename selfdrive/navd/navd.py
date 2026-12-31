#!/usr/bin/env python3
import json
import math
import os
import threading
import time
import importlib

import requests
import numpy as np

import cereal.messaging as messaging
from cereal import log
from openpilot.common.api import Api

from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.selfdrive.navd.helpers import (Coordinate, coordinate_from_param,
                                    distance_along_geometry, maxspeed_to_ms,
                                    minimum_distance,
                                    parse_banner_instructions)
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.carrot.nav_route_bridge import carrot_position


REROUTE_DISTANCE = 25
MANEUVER_TRANSITION_THRESHOLD = 10
REROUTE_COUNTER_MIN = 3


class RouteEngine:
  def __init__(self, sm, pm):
    self.name = "RouteEngine Instance"
    self.sm = sm
    self.pm = pm

    self.params = Params()

    # Get last gps position from params
    self.last_position,_ = coordinate_from_param("LastGPSPosition", self.params)
    self.last_bearing = None

    self.gps_ok = False
    self.localizer_valid = False

    self.nav_destination = None
    self.route_destination_snapshot = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None

    self.recompute_backoff = 0
    self.recompute_countdown = 0

    self.ui_pid = None

    self.reroute_counter = 0

    self.carrot_route_active = False

    if "MAPBOX_TOKEN" in os.environ:
      self.mapbox_token = os.environ["MAPBOX_TOKEN"]
      self.mapbox_host = "https://api.mapbox.com"
    elif self.params.get_int("PrimeType") == 0:
      self.mapbox_token = self.params.get("MapboxPublicKey")
      self.mapbox_host = "https://api.mapbox.com"
    else:
      try:
        self.mapbox_token = Api(self.params.get("DongleId")).get_token(expiry_hours=4 * 7 * 24)
      except FileNotFoundError:
        cloudlog.exception("Failed to generate mapbox token due to missing private key. Ensure device is registered.")
        self.mapbox_token = ""
      self.mapbox_host = "https://maps.comma.ai"

  def update(self):
    self.sm.update(0)

    if self.sm.updated["managerState"]:
      ui_pid = [p.pid for p in self.sm["managerState"].processes if p.name == "ui" and p.running]
      if ui_pid:
        if self.ui_pid and self.ui_pid != ui_pid[0]:
          cloudlog.warning("UI restarting, sending route")
          print("########## UI restarting, sending route")
          threading.Timer(5.0, self.send_route).start()
        self.ui_pid = ui_pid[0]

    self.update_location()

    if self.carrot_route_active:
      return

    try:
      self.recompute_route()
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")

  def update_location(self):

    position = carrot_position(self.sm, time.monotonic())
    if position is not None:
      self.last_bearing = float(self.sm['carrotMan'].xPosAngle)
      self.last_position = Coordinate(*position)
      self.localizer_valid = self.gps_ok = True
    else:
      self.localizer_valid = self.gps_ok = False
      self.carrot_route_active = False

  def recompute_route(self):
    if self.last_position is None:
      return

    destination_snapshot = coordinate_from_param("NavDestination", self.params)
    new_destination, place_name = destination_snapshot
    if new_destination is None:
      self.clear_route()
      self.reset_recompute_limits()
      return
    if place_name == "External Navi":
      # Stop internal instructions and UI replays without touching the external route.
      self.clear_route()
      self.recompute_countdown = max(0, self.recompute_countdown - 1)
      return
    # Invalidate a superseded last step even while the next HTTP request is
    # throttled. Otherwise it can report arrival and remove the new destination.
    if self.route is not None and (destination_snapshot != self.route_destination_snapshot or
                                   self.params.get('NavDestinationWaypoints')):
      self.clear_route()
    should_recompute = self.should_recompute()
    if new_destination != self.nav_destination:
      cloudlog.warning(f"Got new destination from NavDestination param {new_destination}")
      print(f"Got new destination from NavDestination param {new_destination} {self.nav_destination} {place_name}")
      should_recompute = True

    # Don't recompute when GPS drifts in tunnels
    if not self.gps_ok:
      return

    if self.recompute_countdown == 0 and should_recompute:
      self.recompute_countdown = 2**self.recompute_backoff
      self.recompute_backoff = min(6, self.recompute_backoff + 1)
      self.calculate_route(new_destination, destination_snapshot=destination_snapshot)
      self.reroute_counter = 0
    else:
      self.recompute_countdown = max(0, self.recompute_countdown - 1)

  def calculate_route(self, destination, *, destination_snapshot=None):
    # The UI timer can fire while HTTP is pending. Only expose a complete, current route.
    self.clear_route()
    if destination_snapshot is None:
      destination_snapshot = coordinate_from_param('NavDestination', self.params)
    if destination_snapshot[1] == 'External Navi':
      return
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    print(f"############## Calculating route {self.last_position} -> {destination}")

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    params = {
      'access_token': self.mapbox_token,
      'annotations': 'maxspeed',
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'alternatives': 'false',
      'language': lang,
    }

    # TODO: move waypoints into NavDestination param?
    waypoints = self.params.get('NavDestinationWaypoints')
    waypoint_coords = []
    if waypoints is not None and len(waypoints) > 0:
      waypoint_coords = json.loads(waypoints)

    coords = [
      (self.last_position.longitude, self.last_position.latitude),
      *waypoint_coords,
      (destination.longitude, destination.latitude)
    ]
    params['waypoints'] = f'0;{len(coords)-1}'
    if self.last_bearing is not None and math.isfinite(self.last_bearing):
      heading = round(self.last_bearing % 360) % 360
      params['bearings'] = f"{heading},90" + (';'*(len(coords)-1))

    coords_str = ';'.join([f'{lon},{lat}' for lon, lat in coords])
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params, timeout=10)
      if resp.status_code != 200:
        cloudlog.event("API request failed", status_code=resp.status_code, text=resp.text, error=True)
      resp.raise_for_status()

      r = resp.json()
      if len(r['routes']):
        route = r['routes'][0]['legs'][0]['steps']
        route_geometry = []

        maxspeed_idx = 0
        maxspeeds = r['routes'][0]['legs'][0]['annotation']['maxspeed']

        # Convert coordinates
        for step in route:
          coords = []

          for c in step['geometry']['coordinates']:
            coord = Coordinate.from_mapbox_tuple(c)

            # Last step does not have maxspeed
            if (maxspeed_idx < len(maxspeeds)):
              maxspeed = maxspeeds[maxspeed_idx]
              if ('unknown' not in maxspeed) and ('none' not in maxspeed):
                coord.annotations['maxspeed'] = maxspeed_to_ms(maxspeed)

            coords.append(coord)
            maxspeed_idx += 1

          route_geometry.append(coords)
          maxspeed_idx -= 1  # Every segment ends with the same coordinate as the start of the next

      # Check both inputs after conversion, including empty replies. Params has no atomic
      # compare-and-remove; never remove a waypoint list absent from this request.
      if (coordinate_from_param('NavDestination', self.params) != destination_snapshot or
          self.params.get('NavDestinationWaypoints') != waypoints):
        return
      if waypoints is not None:
        self.params.remove('NavDestinationWaypoints')

      if len(r['routes']):
        self.nav_destination = destination
        self.route_destination_snapshot = destination_snapshot
        self.route = route
        self.route_geometry = route_geometry
        self.step_idx = 0
      else:
        cloudlog.warning("Got empty route response")
        print("Got empty route response")

    except requests.exceptions.RequestException:
      cloudlog.exception("failed to get route")
      print("failed to get route")
      self.clear_route()

    self.send_route()

  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)
    #print("navd_navInstruction")
    if self.step_idx is None or not self.gps_ok or self.last_position is None:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return
    #print("navd_navInstruction")
    step = self.route[self.step_idx]
    geometry = self.route_geometry[self.step_idx]
    if len(geometry) == 2 and (length := geometry[0].distance_to(geometry[1])) > 0.0:
      # Signed projection on the local line (cosine rule). Do not clip at either end:
      # negative progress is before the start; an overrun drives the transition below.
      to_start = geometry[0].distance_to(self.last_position)
      to_end = geometry[1].distance_to(self.last_position)
      along_geometry = (length**2 + to_start**2 - to_end**2) / (2.0 * length)
      # At a turn, projection on the incoming road stops growing. Only use
      # forward progress on a connected outgoing segment closer to the fix.
      if self.step_idx + 1 < len(self.route_geometry):
        onward = self.route_geometry[self.step_idx + 1]
        if len(onward) >= 2 and geometry[1] == onward[0]:
          a, b = onward[:2]
          next_len = a.distance_to(b)
          if next_len >= 1.0:
            cross = minimum_distance(a, b, self.last_position)
            advance = (next_len**2 + to_end**2 - b.distance_to(self.last_position)**2) / (2.0 * next_len)
            if (0.0 < advance <= next_len and cross < MANEUVER_TRANSITION_THRESHOLD and
                cross < minimum_distance(geometry[0], geometry[1], self.last_position)):
              along_geometry = step['distance'] + advance
    else:
      along_geometry = distance_along_geometry(geometry, self.last_position)
    distance_to_maneuver_along_geometry = step['distance'] - along_geometry

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    if not len(banner_step['bannerInstructions']) and self.step_idx == len(self.route) - 1:
      banner_step = self.route[max(self.step_idx - 1, 0)]

    # Current instruction
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    instruction = parse_banner_instructions(banner_step['bannerInstructions'], distance_to_maneuver_along_geometry)
    if instruction is not None:
      for k,v in instruction.items():
        setattr(msg.navInstruction, k, v)

    # All instructions
    maneuvers = []
    for i, step_i in enumerate(self.route):
      if i < self.step_idx:
        distance_to_maneuver = -sum(self.route[j]['distance'] for j in range(i+1, self.step_idx)) - along_geometry
      elif i == self.step_idx:
        distance_to_maneuver = distance_to_maneuver_along_geometry
      else:
        distance_to_maneuver = distance_to_maneuver_along_geometry + sum(self.route[j]['distance'] for j in range(self.step_idx+1, i+1))

      instruction = parse_banner_instructions(step_i['bannerInstructions'], distance_to_maneuver)
      if instruction is None:
        continue
      maneuver = {'distance': distance_to_maneuver}
      if 'maneuverType' in instruction:
        maneuver['type'] = instruction['maneuverType']
      if 'maneuverModifier' in instruction:
        maneuver['modifier'] = instruction['maneuverModifier']
      maneuvers.append(maneuver)

    msg.navInstruction.allManeuvers = maneuvers

    # Compute total remaining time and distance
    remaining = 1.0 - along_geometry / max(step['distance'], 1)
    total_distance = step['distance'] * remaining
    total_time = step['duration'] * remaining

    if step['duration_typical'] is None:
      total_time_typical = total_time
    else:
      total_time_typical = step['duration_typical'] * remaining

    # Add up totals for future steps
    for i in range(self.step_idx + 1, len(self.route)):
      total_distance += self.route[i]['distance']
      total_time += self.route[i]['duration']
      if self.route[i]['duration_typical'] is None:
        total_time_typical += self.route[i]['duration']
      else:
        total_time_typical += self.route[i]['duration_typical']

    msg.navInstruction.distanceRemaining = total_distance
    msg.navInstruction.timeRemaining = total_time
    msg.navInstruction.timeRemainingTypical = total_time_typical

    # Speed limit
    closest_idx, closest = min(enumerate(geometry), key=lambda p: p[1].distance_to(self.last_position))
    if closest_idx > 0:
      # If we are not past the closest point, show previous
      if along_geometry < distance_along_geometry(geometry, geometry[closest_idx]):
        closest = geometry[closest_idx - 1]

    if ('maxspeed' in closest.annotations) and self.localizer_valid:
      msg.navInstruction.speedLimit = closest.annotations['maxspeed']
      print(closest.annotations)


    # Speed limit sign type
    if 'speedLimitSign' in step:
      if step['speedLimitSign'] == 'mutcd':
        msg.navInstruction.speedLimitSign = log.NavInstruction.SpeedLimitSign.mutcd
      elif step['speedLimitSign'] == 'vienna':
        msg.navInstruction.speedLimitSign = log.NavInstruction.SpeedLimitSign.vienna

    self.pm.send('navInstruction', msg)

    # Transition to next route segment
    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.reset_recompute_limits()
      else:
        cloudlog.warning("Destination reached")
        print("Destination reached")

        # Clear route if driving away from destination
        dist = self.nav_destination.distance_to(self.last_position)
        if dist > REROUTE_DISTANCE:
          if (coordinate_from_param('NavDestination', self.params) == self.route_destination_snapshot and
              not self.params.get('NavDestinationWaypoints')):
            self.params.remove("NavDestination")
          self.clear_route()

  def send_route(self):
    coords = []

    geometry = self.route_geometry
    destination = self.route_destination_snapshot
    if geometry is not None:
      for path in geometry:
        coords += [c.as_dict() for c in path]

    if len(coords) == 0:
      return
    #print("$$$$$$$$$$$$$$$$$$coords=",coords)
    msg = messaging.new_message('navRouteNavd', valid=True)
    msg.navRouteNavd.coordinates = coords
    # A delayed UI resend may run after Params changed but before update().
    # Check the inputs as well as the in-memory route, without consuming either.
    if (destination is not None and coordinate_from_param('NavDestination', self.params) == destination
        and not self.params.get('NavDestinationWaypoints') and geometry is self.route_geometry):
      self.pm.send('navRouteNavd', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.route_destination_snapshot = None
    self.step_idx = None
    self.nav_destination = None

  def reset_recompute_limits(self):
    self.recompute_backoff = 0
    self.recompute_countdown = 0

  def should_recompute(self):
    if self.step_idx is None or self.route is None:
      return True

    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    # Compute closest distance to all line segments in the current path
    min_d = REROUTE_DISTANCE + 1
    path = self.route_geometry[self.step_idx]
    for i in range(len(path) - 1):
      a = path[i]
      b = path[i + 1]

      if a.distance_to(b) < 1.0:
        continue

      min_d = min(min_d, minimum_distance(a, b, self.last_position))

    if min_d > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN
    # TODO: Check for going wrong way in segment

def main():
  pm = messaging.PubMaster(['navInstruction', 'navRouteNavd'])
  sm = messaging.SubMaster(['managerState', 'carrotMan'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
