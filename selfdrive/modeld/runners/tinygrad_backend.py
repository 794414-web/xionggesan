"""modeld's existing tinygrad/OpenCL leaf, imported without opening a device."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

FrameHandle = Any
TensorHandle = Any
RunnerHandle = Any


class ModelRuntime(Protocol):
  def create_frame(self, context, frame_count: int) -> FrameHandle: ...
  def tensor_from_numpy(self, value: np.ndarray, *, device: str = 'NPY', dtype=None) -> TensorHandle: ...
  def load_runner(self, path: Path) -> RunnerHandle: ...
  def prepare_inputs(self, frames: Mapping[str, FrameHandle], bufs: Mapping[str, object],
                     transforms: Mapping[str, np.ndarray], input_shapes: Mapping[str, tuple[int, ...]]) -> Mapping[str, TensorHandle]: ...
  def run_graph(self, runner: RunnerHandle, inputs: Mapping[str, TensorHandle]) -> np.ndarray: ...
  def close(self) -> None: ...


class PcDspFrames:
  """Only the PC image warp and readback. No TinyJit loading or inference."""
  def create_frame(self, context, frame_count):
    from openpilot.selfdrive.modeld.models.commonmodel_pyx import DrivingModelFrame
    return DrivingModelFrame(context, frame_count)

  def prepare_inputs(self, frames, bufs, transforms, input_shapes):
    if set(frames) != {'img', 'big_img'} or bufs['img'] is bufs['big_img']:
      raise ValueError('DSP requires two separate camera buffers')
    tiles = {name: frame.prepare(bufs[name], transforms[name].flatten()) for name, frame in frames.items()}
    import numpy as np
    out = {name: np.ascontiguousarray(frames[name].buffer_from_cl(tile).reshape(input_shapes[name])) for name, tile in tiles.items()}
    if os.getenv("Q8B_DSP_DEBUG") == "1":
      import sys
      for name, arr in out.items():
        print("Q8B_DSP_INPUT", name, arr.shape, arr.dtype, arr.flags.c_contiguous, hex(arr.ctypes.data), float(arr.min()), float(arr.max()), file=sys.stderr, flush=True)
    return out

  def close(self):
    pass


class TinygradBackend:
  """Own acquired frames/tensors/runners, never the caller's CLContext.

  Native objects without close() release through their existing destructors when
  our last reference is dropped. No global tinygrad device/cache is shut down.
  """
  def __init__(self):
    usb_gpu = 'USBGPU' in os.environ
    self.device = 'AMD' if usb_gpu else ('QCOM' if os.path.isfile('/TICI') else 'GPU')
    os.environ['DEV'] = self.device
    if usb_gpu:
      os.environ['AMD_IFACE'] = 'USB'
    self._owned = []
    self._vision_inputs = {}
    self._closed = False

  def _healthy(self):
    if self._closed:
      raise RuntimeError('tinygrad runtime is closed')

  def create_frame(self, context, frame_count):
    self._healthy()
    from openpilot.selfdrive.modeld.models.commonmodel_pyx import DrivingModelFrame
    frame = DrivingModelFrame(context, frame_count)
    self._owned.append(frame)
    return frame

  def tensor_from_numpy(self, value, *, device='NPY', dtype=None):
    self._healthy()
    from tinygrad.tensor import Tensor
    # In particular, do not pass/cast a dtype for NPY policy inputs: the saved
    # graph must see subsequent writes to the exact staged NumPy allocation.
    tensor = Tensor(value, device=device, dtype=dtype)
    self._owned.append(tensor)
    return tensor.realize()

  def load_runner(self, path):
    self._healthy()
    with Path(path).open('rb') as stream:
      runner = pickle.load(stream)
    self._owned.append(runner)
    return runner

  def prepare_inputs(self, frames, bufs, transforms, input_shapes):
    self._healthy()
    from tinygrad.tensor import Tensor
    from tinygrad.dtype import dtypes
    images = {name: frame.prepare(bufs[name], transforms[name].flatten()) for name, frame in frames.items()}
    if self.device == 'QCOM':
      from openpilot.selfdrive.modeld.runners.tinygrad_helpers import qcom_tensor_from_opencl_address
      for name, image in images.items():
        if name not in self._vision_inputs:
          tensor = qcom_tensor_from_opencl_address(image.mem_address, input_shapes[name], dtype=dtypes.uint8)
          self._vision_inputs[name] = tensor
    else:
      for name, image in images.items():
        value = frames[name].buffer_from_cl(image).reshape(input_shapes[name])
        tensor = Tensor(value, dtype=dtypes.uint8)
        self._vision_inputs[name] = tensor.realize()
    return self._vision_inputs

  def run_graph(self, runner, inputs):
    self._healthy()
    # Keep the saved TinyJit and its existing continuous output-buffer path.
    return runner(**inputs).contiguous().realize().uop.base.buffer.numpy()

  def close(self):
    if self._closed:
      return
    self._closed = True
    errors = []
    resources = list(self._vision_inputs.values())
    self._vision_inputs.clear()
    # Prepared images are acquired after the constructor's frames/policy tensors
    # and runners. Drop all references in reverse acquisition order.
    while resources or self._owned:
      resource = resources.pop() if resources else self._owned.pop()
      try:
        close = getattr(resource, 'close', None)
        if close is not None:
          close()
      except Exception as exc:
        errors.append(exc)
      finally:
        del resource
    if errors:
      error = RuntimeError('tinygrad resource cleanup failed: ' + '; '.join(map(str, errors)))
      raise error from errors[0]
