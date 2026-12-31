"""Standalone HTP inference worker. No QNN/FASTRPC state in modeld's process."""
import json, os, socket, struct, sys, time
from pathlib import Path
import numpy as np
C = Path(os.environ.get('Q8B_ROOT', '/home/sxq/q8b_deploy/20261220_local_mainline_final_r3/candidate'))
sys.path.insert(0, str(C))
from openpilot.selfdrive.modeld import dsp_candidate as dc
from openpilot.selfdrive.modeld.modeld import get_model_paths
from openpilot.selfdrive.modeld.model_artifacts import bundle_preflight
from openpilot.selfdrive.experience.compute import BackendSpec, InferenceSession
from openpilot.selfdrive.modeld.runners.inference_backend import SessionBundleRunner

bundle = Path(os.environ['Q8B_DSP_BUNDLE'])
sock_path = os.environ['Q8B_WORKER_SOCK']
c = json.loads((bundle / 'split_contract.json').read_text())
dc._verify_target(bundle, c)
p0 = get_model_paths()[0].parent
profile = bundle_preflight(p0, 'GPU').profile
graphs = tuple(dc._graph(bundle, c['graphs'][k]) for k in ('vision', 'policy'))
opt = dc.QnnOptions(bundle / 'libq8b_qnn_runner.so', c['native_library_sha256'],
                    bundle / 'lib', tuple(sorted(c['runtime_library_sha256'].items())))
spec = BackendSpec('DSP', graphs, profile=profile, profile_directory=p0)
session = InferenceSession(driver_factory=lambda x: dc.QnnDriver(x, options=opt))
session.open(spec)
runner = SessionBundleRunner(session, spec, profile, {k: c['graphs'][k]['graph_name'] for k in ('vision', 'policy')})
VISION_BYTES = 12 * 128 * 256
POLICY_BYTES = 25 * 8 * 2 + 1 * 2 * 2 + 25 * 512 * 2
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
if os.path.exists(sock_path): os.unlink(sock_path)
srv.bind(sock_path)
srv.listen(1)
print('Q8B_WORKER_READY', os.getpid(), flush=True)
conn, _ = srv.accept()
conn.settimeout(10.0)
def recvall(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk: raise EOFError('worker socket closed')
        buf.extend(chunk)
    return bytes(buf)
try:
    while True:
        tag = recvall(1)
        if tag == b'V':
            raw = recvall(2 * VISION_BYTES)
            role = 'vision'
            feed = {'img': np.frombuffer(raw[:VISION_BYTES], dtype=np.uint8).reshape(1, 12, 128, 256),
                    'big_img': np.frombuffer(raw[VISION_BYTES:], dtype=np.uint8).reshape(1, 12, 128, 256)}
        elif tag == b'P':
            raw = recvall(POLICY_BYTES)
            role = 'policy'
            n0, n1, n2 = 25 * 8 * 2, 1 * 2 * 2, 25 * 512 * 2
            feed = {'desire_pulse': np.frombuffer(raw[:n0], dtype=np.float16).reshape(1, 25, 8),
                    'traffic_convention': np.frombuffer(raw[n0:n0+n1], dtype=np.float16).reshape(1, 2),
                    'features_buffer': np.frombuffer(raw[n0+n1:], dtype=np.float16).reshape(1, 25, 512)}
        else:
            raise ValueError('unapproved worker tag ' + repr(tag))
        result = runner.run_graph(role, feed)
        ns = runner.last_timings.get(role, {}).get('native_execute_ns') or 0
        conn.sendall(b'O' + result.tobytes() + struct.pack('>Q', ns))
except Exception as exc:
    try: conn.sendall(b'E' + repr(exc).encode('utf8', 'replace'))
    except Exception: pass
    print('Q8B_WORKER_ERROR', repr(exc), file=sys.stderr, flush=True)
finally:
    try: conn.close()
    except Exception: pass
    try: srv.close()
    except Exception: pass
    try: os.unlink(sock_path)
    except Exception: pass
    try: runner.close(); session.close()
    except Exception: pass
