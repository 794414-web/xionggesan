#!/usr/bin/env python3
import datetime
import os
import signal
import sys
import traceback

from cereal import log
import cereal.messaging as messaging
import openpilot.system.sentry as sentry
from openpilot.common.params import Params, ParamKeyFlag
from openpilot.common.text_window import TextWindow
from openpilot.system.hardware import HARDWARE
from openpilot.system.manager.helpers import unblock_stdout, write_onroad_params, save_bootlog
from openpilot.system.manager.process import ensure_running
from openpilot.system.manager.supported_cars import refresh_supported_cars
from openpilot.system.manager.process_config import managed_processes
from openpilot.system.athena.registration import register, UNREGISTERED_DONGLE_ID
from openpilot.common.swaglog import cloudlog, add_file_handler
from openpilot.system.version import get_build_metadata, terms_version, training_version
from openpilot.system.hardware.hw import Paths


def check_params_ready(params):
  """Never resume an interrupted offline transaction or clear its inputs."""
  import hashlib
  import json
  from pathlib import Path

  directory = Path(params.get_param_path()).resolve(strict=True)
  journal = directory.parent / 'public_feature_migration_v1.json'
  owner = directory.parent / 'public_feature_migration_v1.owner.json'
  archive = directory.parent / 'public_feature_sources_v1.json'
  records = (journal, owner, archive)
  if not {p.name for p in records}.intersection(os.listdir(directory.parent)):
    return

  def read_record(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
      raise ValueError('Invalid Params transaction record')
    return path.read_bytes()

  try:
    state = json.loads(read_record(journal, 1024 * 1024))
    binding = json.loads(read_record(owner, 65536))
    digest = hashlib.sha256(read_record(archive, 4 * 1024 * 1024)).hexdigest()
    stat = directory.stat()
    identity = [stat.st_dev, stat.st_ino]
    if (all(r['version'] == 1 and r['source'] == str(directory) and r['source_identity'] == identity
            and r['source_archive_sha256'] == digest for r in (state, binding))
        and binding['status'] == 'bound' and binding['ledger'] == str(journal)
        and state['kind'] == 'params' and state['status'] == 'committed'
        and state['destination'] == str(directory) and state['destination_identity'] == identity
        and all(record['status'] == 'committed' for record in state['files'].values())):
      return
  except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
    raise RuntimeError('Invalid Params transaction. Recover offline before startup.') from exc
  raise RuntimeError('Unresolved Params transaction. Recover offline before startup.')


def clear_runtime_params(params, flag):
  """Serialize each native clear with offline writers, including before journal creation."""
  import fcntl
  import stat
  from pathlib import Path

  alias = Path(params.get_param_path())
  directory = alias.resolve(strict=True)
  identity = directory.stat()
  lock = directory.parent / 'public_feature_sources_v1.json.lifecycle.lock'
  fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not stat.S_ISREG(os.fstat(fd).st_mode) or not os.path.samestat(os.fstat(fd), lock.lstat()):
      raise RuntimeError('Invalid Params lifecycle lock')
    check_params_ready(params)
    if not os.path.samestat(alias.stat(), identity):
      raise RuntimeError('Params directory changed before clear')
    params.clear_all(flag)
    if not os.path.samestat(alias.stat(), identity):
      raise RuntimeError('Params directory changed during clear')
  finally:
    os.close(fd)


def set_default_params():
  params = Params()
  for k in params.all_keys():
    default_value = params.get_default_value(k)
    if default_value is not None:
      params.put(k, default_value)
      print(f"SetToDefault[{k}]={default_value}")

def get_default_params_key():
  return Params().all_keys()
  #default_params = get_default_params()
  #all_keys = [key for key, _ in default_params]
  #return all_keys

def manager_init() -> None:
  save_bootlog()

  build_metadata = get_build_metadata()

  params = Params()
  # Back up and convert old installations offline first. Native clear deletes unknown keys.
  clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_MANAGER_START)
  clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION)
  clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_OFFROAD_TRANSITION)
  clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_IGNITION_ON)
  if build_metadata.release_channel:
    clear_runtime_params(params, ParamKeyFlag.DEVELOPMENT_ONLY)

  if params.get_bool("RecordFrontLock"):
    params.put_bool("RecordFront", True)

  # set unset params to their default value
  for k in params.all_keys():
    default_value = params.get_default_value(k)
    if default_value is not None and params.get(k) is None:
      params.put(k, default_value)

  # Create folders needed for msgq
  try:
    os.mkdir(Paths.shm_path())
  except FileExistsError:
    pass
  except PermissionError:
    print(f"WARNING: failed to make {Paths.shm_path()}")

  # set params
  serial = HARDWARE.get_serial()
  params.put("Version", build_metadata.openpilot.version)
  params.put("TermsVersion", terms_version)
  params.put("TrainingVersion", training_version)
  params.put("GitCommit", build_metadata.openpilot.git_commit)
  params.put("GitCommitDate", build_metadata.openpilot.git_commit_date)
  params.put("GitBranch", build_metadata.channel)
  params.put("GitRemote", build_metadata.openpilot.git_origin)
  params.put_bool("IsTestedBranch", build_metadata.tested_channel)
  params.put_bool("IsReleaseBranch", build_metadata.release_channel)
  params.put("HardwareSerial", serial)

  # set dongle id
  reg_res = register(show_spinner=True)
  if reg_res:
    dongle_id = reg_res
  else:
    raise Exception(f"Registration failed for device {serial}")
  os.environ['DONGLE_ID'] = dongle_id  # Needed for swaglog
  os.environ['GIT_ORIGIN'] = build_metadata.openpilot.git_normalized_origin # Needed for swaglog
  os.environ['GIT_BRANCH'] = build_metadata.channel # Needed for swaglog
  os.environ['GIT_COMMIT'] = build_metadata.openpilot.git_commit # Needed for swaglog

  if not build_metadata.openpilot.is_dirty:
    os.environ['CLEAN'] = '1'

  # init logging
  sentry.init(sentry.SentryProject.SELFDRIVE)
  cloudlog.bind_global(dongle_id=dongle_id,
                       version=build_metadata.openpilot.version,
                       origin=build_metadata.openpilot.git_normalized_origin,
                       branch=build_metadata.channel,
                       commit=build_metadata.openpilot.git_commit,
                       dirty=build_metadata.openpilot.is_dirty,
                       device=HARDWARE.get_device_type())

  # preimport all processes
  for p in managed_processes.values():
    p.prepare()


def manager_cleanup() -> None:
  # send signals to kill all procs
  for p in managed_processes.values():
    p.stop(block=False)

  # ensure all are killed
  for p in managed_processes.values():
    p.stop(block=True)

  cloudlog.info("everything is dead")


def manager_thread() -> None:
  cloudlog.bind(daemon="manager")
  cloudlog.info("manager start")
  cloudlog.info({"environ": os.environ})

  params = Params()

  ignore: list[str] = []
  if params.get("DongleId") in (None, UNREGISTERED_DONGLE_ID):
    ignore += ["manage_athenad", "uploader"]
  if os.getenv("NOBOARD") is not None:
    ignore.append("pandad")
  ignore += [x for x in os.getenv("BLOCK", "").split(",") if len(x) > 0]

  if params.get_bool("HardwareC3xLite"):
    ignore += ["micd", "soundd", "loggerd"]
    params.put_bool("RecordAudio", False)

  sm = messaging.SubMaster(['deviceState', 'carParams', 'pandaStates'], poll='deviceState')
  pm = messaging.PubMaster(['managerState'])

  write_onroad_params(False, params)
  print(f"################# ignore process list: {ignore} #################")
  ensure_running(managed_processes.values(), False, params=params, CP=sm['carParams'], not_run=ignore)

  print_timer = 0

  started_prev = False
  ignition_prev = False

  while True:
    sm.update(1000)

    started = sm['deviceState'].started

    if started and not started_prev:
      clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION)
    elif not started and started_prev:
      clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_OFFROAD_TRANSITION)

    ignition = any(ps.ignitionLine or ps.ignitionCan for ps in sm['pandaStates'] if ps.pandaType != log.PandaState.PandaType.unknown)
    if ignition and not ignition_prev:
      clear_runtime_params(params, ParamKeyFlag.CLEAR_ON_IGNITION_ON)

    # update onroad params, which drives pandad's safety setter thread
    if started != started_prev:
      write_onroad_params(started, params)

    started_prev = started
    ignition_prev = ignition

    ensure_running(managed_processes.values(), started, params=params, CP=sm['carParams'], not_run=ignore)

    running = ' '.join("{}{}\u001b[0m".format("\u001b[32m" if p.proc.is_alive() else "\u001b[31m", p.name)
                       for p in managed_processes.values() if p.proc)
    print_timer = (print_timer + 1)%10
    if print_timer == 0:
      print(running)
    cloudlog.debug(running)

    # send managerState
    msg = messaging.new_message('managerState', valid=True)
    msg.managerState.processes = [p.get_process_state_msg() for p in managed_processes.values()]
    pm.send('managerState', msg)

    # Exit main loop when uninstall/shutdown/reboot is needed
    shutdown = False
    for param in ("DoUninstall", "DoShutdown", "DoReboot"):
      if params.get_bool(param):
        shutdown = True
        params.put("LastManagerExitReason", f"{param} {datetime.datetime.now()}")
        cloudlog.warning(f"Shutting down manager - {param} set")

    if shutdown:
      break

def main() -> None:
  manager_init()
  for key, error in refresh_supported_cars(Params().get_param_path()).items():
    cloudlog.warning(f"Supported car-name cache unchanged for {key}: {error}")

  if os.getenv("PREPAREONLY") is not None:
    return

  # SystemExit on sigterm
  signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(1))

  try:
    manager_thread()
  except Exception:
    traceback.print_exc()
    sentry.capture_exception()
  finally:
    manager_cleanup()

  params = Params()
  if params.get_bool("DoUninstall"):
    cloudlog.warning("uninstalling")
    HARDWARE.uninstall()
  elif params.get_bool("DoReboot"):
    cloudlog.warning("reboot")
    HARDWARE.reboot()
  elif params.get_bool("DoShutdown"):
    cloudlog.warning("shutdown")
    HARDWARE.shutdown()


if __name__ == "__main__":
  unblock_stdout()

  try:
    main()
  except KeyboardInterrupt:
    print("got CTRL-C, exiting")
  except Exception:
    add_file_handler(cloudlog)
    cloudlog.exception("Manager failed to start")

    try:
      managed_processes['ui'].stop()
    except Exception:
      pass

    # Show last 3 lines of traceback
    error = traceback.format_exc(-3)
    error = "Manager failed to start\n\n" + error
    with TextWindow(error) as t:
      t.wait_for_exit()

    raise

  # manual exit because we are forked
  sys.exit(0)
