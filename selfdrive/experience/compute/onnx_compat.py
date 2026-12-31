"""Targeted conversion compatibility changes; never patches an original model in place.

Gelu's approximate=tanh attribute is ignored by the observed QAIRT translator.
Lowering that exact semantic form to explicit FP32 arithmetic + Tanh avoids the
attribute ambiguity and FP16 x**3 overflow. It is a compatibility candidate, not
an explanation or repair of the previously observed policy NaNs.
"""
import copy
import math


def contiguous_gather_to_slice(model):
  """Lower the witnessed static D=25, [-9..-1] axis-zero GatherND to Slice.

  For static D and indices i_j with -D <= i_j < D, ONNX normalizes negative
  values to i_j+D. If normalized indices equal start..stop-1, Slice along
  axis zero selects exactly the same elements in the same order, with no
  arithmetic or dtype changes. Other GatherND forms are left unchanged.
  """
  import numpy as np
  import onnx
  from onnx import helper, numpy_helper
  candidate = copy.deepcopy(model)
  inferred = onnx.shape_inference.infer_shapes(candidate)
  dimensions = {row.name: tuple(dim.dim_value for dim in row.type.tensor_type.shape.dim)
                for row in (*inferred.graph.input, *inferred.graph.output, *inferred.graph.value_info)}
  constants = {row.name: numpy_helper.to_array(row) for row in candidate.graph.initializer}
  for node in candidate.graph.node:
    if node.op_type == 'Constant' and node.domain in ('', 'ai.onnx'):
      for attr in node.attribute:
        if attr.name == 'value':
          constants[node.output[0]] = numpy_helper.to_array(attr.t)
  used = {name for node in candidate.graph.node for name in (*node.input, *node.output)}
  used.update(row.name for row in candidate.graph.initializer)
  nodes, ledger = [], []
  for index, node in enumerate(candidate.graph.node):
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
    if node.op_type != 'GatherND' or node.domain not in ('', 'ai.onnx') or attrs.get('batch_dims', 0) != 0:
      nodes.append(node)
      continue
    shape = dimensions.get(node.input[0])
    indices = constants.get(node.input[1])
    if (not shape or shape[0] <= 0 or indices is None or indices.ndim != 2 or indices.shape[1] != 1
        or indices.shape[0] <= 0 or indices.dtype.kind != 'i'):
      nodes.append(node)
      continue
    original = indices[:, 0].astype(np.int64)
    if np.any(original < -shape[0]) or np.any(original >= shape[0]):
      raise ValueError('GatherND has out-of-bounds indices; never repair invalid semantics')
    normalized = np.where(original < 0, original + shape[0], original)
    if shape[0] != 25 or original.tolist() != list(range(-9, 0)) or np.any(np.diff(normalized) != 1):
      nodes.append(node)
      continue
    prefix = f'public_contiguous_gather_{index}_'
    names = [prefix + name for name in ('starts', 'ends', 'axes', 'steps')]
    if any(name in used for name in names):
      raise ValueError('slice lowering tensor collision')
    for name, value in zip(names, (normalized[0], normalized[-1] + 1, 0, 1)):
      candidate.graph.initializer.append(numpy_helper.from_array(np.asarray([value], np.int64), name))
    nodes.append(helper.make_node('Slice', [node.input[0], *names], list(node.output), name=prefix + 'slice'))
    ledger.append({'node': node.name, 'index': index, 'data_shape': shape, 'original_indices': original.tolist(),
                   'normalized_indices': normalized.tolist(), 'start': int(normalized[0]), 'stop': int(normalized[-1] + 1),
                   'axis': 0, 'step': 1, 'arithmetic_changed': False})
  del candidate.graph.node[:]
  candidate.graph.node.extend(nodes)
  onnx.checker.check_model(candidate)
  return candidate, tuple(ledger)


def explicit_tanh_gelu(model):
  """Return a new ONNX ModelProto and a precise ledger; ONNX is imported lazily.

  The final Cast restores the original output type. Whole-model parity remains
  mandatory: graph optimizers/fusion and FP16 rounding can change results.
  """
  import numpy as np
  import onnx
  from onnx import helper, numpy_helper
  candidate = copy.deepcopy(model)
  inferred = onnx.shape_inference.infer_shapes(candidate)
  types = {row.name: row.type.tensor_type.elem_type
           for row in (*inferred.graph.input, *inferred.graph.output, *inferred.graph.value_info)}
  used = {name for node in candidate.graph.node for name in (*node.input, *node.output)}
  used.update(row.name for row in candidate.graph.initializer)
  nodes, ledger = [], []
  for index, node in enumerate(candidate.graph.node):
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
    if node.op_type != 'Gelu' or node.domain not in ('', 'ai.onnx') or attrs.get('approximate', b'none') != b'tanh':
      nodes.append(node)
      continue
    if len(node.input) != 1 or len(node.output) != 1 or set(attrs) != {'approximate'}:
      raise ValueError('unsupported Gelu signature')
    dtype = types.get(node.input[0])
    if dtype not in (onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT):
      raise ValueError('Gelu requires known FP16 or FP32 IO')
    prefix = f'public_tanh_gelu_{index}_'
    names = {key: prefix + key for key in ('x','square','cube','weighted','sum','scaled','tanh','plusone','halfx','product','cubic','scale','one','half')}
    if any(name in used for name in names.values()):
      raise ValueError('lowering tensor collision')
    used.update(names.values())
    for key, value in (('cubic', .044715), ('scale', math.sqrt(2 / math.pi)), ('one', 1.), ('half', .5)):
      candidate.graph.initializer.append(numpy_helper.from_array(np.asarray(value, np.float32), names[key]))
    def op(kind, inputs, output, **attrs):
      nodes.append(helper.make_node(kind, inputs, [output], name=output + '_node', **attrs))
    op('Cast', [node.input[0]], names['x'], to=onnx.TensorProto.FLOAT)
    op('Mul', [names['x'], names['x']], names['square'])
    op('Mul', [names['square'], names['x']], names['cube'])
    op('Mul', [names['cube'], names['cubic']], names['weighted'])
    op('Add', [names['x'], names['weighted']], names['sum'])
    op('Mul', [names['sum'], names['scale']], names['scaled'])
    op('Tanh', [names['scaled']], names['tanh'])
    op('Add', [names['tanh'], names['one']], names['plusone'])
    op('Mul', [names['x'], names['half']], names['halfx'])
    op('Mul', [names['halfx'], names['plusone']], names['product'])
    op('Cast', [names['product']], node.output[0], to=dtype)
    ledger.append({'node': node.name, 'index': index, 'input': node.input[0], 'output': node.output[0],
                   'native_dtype': onnx.TensorProto.DataType.Name(dtype), 'arithmetic_dtype': 'FLOAT',
                   'formula': '.5*x*(1+tanh(sqrt(2/pi)*(x+.044715*x*x*x)))'})
  if not ledger:
    raise ValueError('no explicit tanh Gelu nodes found; no candidate produced')
  del candidate.graph.node[:]
  candidate.graph.node.extend(nodes)
  onnx.checker.check_model(candidate)
  return candidate, tuple(ledger)
