#!/usr/bin/env python3
"""
OpenPilot 彩色视频流服务器
正式版本 - 优化性能与颜色校正
"""

import time
import threading
import numpy as np


def _load_dependencies() -> bool:
    global Flask, Response, render_template_string, cv2
    try:
        from flask import Flask, Response, render_template_string
        import cv2
    except ImportError as e:
        print(f"[WARN] Lane 视频流依赖未就绪，30 秒后重试: {e}")
        return False
    return True


# 全局变量
latest_frames = {}  # 灰度/彩色分别缓存 (camerad EOF 纳秒, JPEG)
FRAME_MAX_AGE_NS = 500_000_000
SNAPSHOT_IDLE_SEC = 2.0
vipc_width = None
vipc_height = None
vipc_stride = None
target_width = 416
target_height = 416
JPEG_QUALITY = 50
gray_img = False

# 请求统计
req_lock = threading.Condition()  # 保护请求与帧缓存，空闲时等待新请求
req_count = 0
req_window_start = time.monotonic()
REQ_WINDOW = 2.0   # 统计 2 秒内的请求数
req_frame_time = 0.05

last_snapshot_time = None
status_text = "waiting app connect..."
status_lock = threading.Lock()

HTML = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Lane Detect</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body {
            margin: 0;
            background: black;
            color: #0f0;
            font-family: monospace;
            font-size: 18px;
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100vh;
        }
        #text {
            white-space: pre;
        }
    </style>
</head>
<body>
<div id="text">waiting app connect...</div>
<script>
    const el = document.getElementById("text");
    function update() {
        fetch("/status")
            .then(r => r.text())
            .then(t => el.textContent = t)
            .catch(() => {});
    }
    update();
    setInterval(update, 1000);   //每秒刷新一次
</script>
</body>
</html>
"""

def y_to_jpeg(buf, w, h, stride, target_w, target_h, quality=70):
  """
  快速灰度 JPEG（Y plane）
  - 整数下采样，低 CPU
  - 中心裁剪到 target_w × target_h
  - 避免 cv2.resize
  """
  try:
    # 取 Y plane
    data = np.frombuffer(buf, dtype=np.uint8)
    y_plane = data[:h * stride].reshape(h, stride)[:, :w]

    # 计算缩放比例（覆盖目标尺寸）
    scale_x = target_w / w
    scale_y = target_h / h
    scale = max(scale_x, scale_y)

    # 计算整数下采样步长
    step_x = max(1, int(1 / scale))
    step_y = max(1, int(1 / scale))

    # 下采样
    y_ds = y_plane[0:h:step_y, 0:w:step_x]
    ds_h, ds_w = y_ds.shape

    # 中心裁剪
    start_x = max(0, (ds_w - target_w) // 2)
    start_y = max(0, (ds_h - target_h) // 2)
    y_crop = y_ds[start_y:start_y + target_h, start_x:start_x + target_w]

    # 确保偶数尺寸（Skia 安全）
    y_crop = y_crop[:target_h & ~1, :target_w & ~1]

    # JPEG 编码
    ok, jpg = cv2.imencode(
      ".jpg",
      y_crop,
      [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    return jpg.tobytes() if ok else None

  except Exception as e:
    print("Y->JPEG fast error:", e)
    return None

def convert_yuv_to_bgr(yuv_data, width, height, stride):
    """YUV NV12 转 BGR (OpenCV默认顺序)"""
    try:
        y_size = height * stride
        y_plane = yuv_data[:y_size].reshape(height, stride)
        uv_plane = yuv_data[y_size:y_size + (height//2) * stride].reshape(height//2, stride)

        if stride > width:
            y_plane = y_plane[:, :width]
            uv_plane = uv_plane[:, :width]

        yuv_nv12 = np.vstack([y_plane, uv_plane])
        bgr_img = cv2.cvtColor(yuv_nv12, cv2.COLOR_YUV2BGR_NV12)
        return bgr_img
    except:
        return None

def yuv_nv12_to_small_bgr(yuv_data, width, height, stride, target_w, target_h):
  """
  用整数下采样先缩小 NV12，再转 BGR
  """
  y_size = height * stride
  y_plane = yuv_data[:y_size].reshape(height, stride)[:, :width]
  uv_plane = yuv_data[y_size:y_size + (height // 2) * stride].reshape(height // 2, stride)[:, :width]

  # 计算下采样倍数，确保大于 target
  scale_h = height // target_h
  scale_w = width // target_w
  scale = max(1, min(scale_h, scale_w))  # 整数倍采样

  # Y plane 下采样
  y_small = y_plane[::scale, ::scale]

  # UV plane 下采样（每两行、两列采样）
  uv_small = uv_plane[::scale, ::scale]

  # 合并回 NV12 小尺寸
  nv12_small = np.vstack([y_small, uv_small])

  # 转成 BGR
  bgr_img = cv2.cvtColor(nv12_small, cv2.COLOR_YUV2BGR_NV12)

  return bgr_img

def encode_to_jpg(image, target_w, target_h, quality):
  """
  固定尺寸 + 低延迟 JPEG
  """
  # 固定尺寸 resize（不等比例）
  if image.shape[1] != target_w or image.shape[0] != target_h:
    image = cv2.resize(
      image,
      (target_w, target_h),
      interpolation=cv2.INTER_AREA  #更快
    )
  # JPEG 编码（去掉 OPTIMIZE）
  success, jpeg = cv2.imencode(
    ".jpg",
    image,
    [cv2.IMWRITE_JPEG_QUALITY, quality]
  )
  return jpeg.tobytes() if success else None

def frame_fresh(eof_ns):
  # camerad 的 EOF 来自 CLOCK_BOOTTIME（含挂起的单调时钟），不能用接收或编码时间给旧帧续期。
  return eof_ns > 0 and 0 <= time.clock_gettime_ns(time.CLOCK_BOOTTIME) - eof_ns < FRAME_MAX_AGE_NS

def request_frame(gray):
  global gray_img, last_snapshot_time, req_count, req_frame_time, req_window_start
  with req_lock:
    now = time.monotonic()
    if last_snapshot_time is None or now - last_snapshot_time >= SNAPSHOT_IDLE_SEC:
      latest_frames.clear()
      req_count, req_frame_time, req_window_start = 0, 0.05, now
    elif now - req_window_start > REQ_WINDOW:
      if req_count:
        # 低频请求时也在有效期内更新，避免每次取图恰好都已过期。
        req_frame_time = min(REQ_WINDOW / req_count, FRAME_MAX_AGE_NS / 1e9 / 2)
      req_count, req_window_start = 0, now
    req_count += 1
    gray_img, last_snapshot_time = gray, now
    eof_ns, jpeg = latest_frames.get(gray, (0, None))
    if frame_fresh(eof_ns):
      return jpeg
    # First request or format switch: allow the camera to supply a fresh frame.
    # wait_for releases the lock; a wake-up for the other format cannot satisfy it.
    req_lock.notify_all()
    req_lock.wait_for(lambda: frame_fresh(latest_frames.get(gray, (0, None))[0]), timeout=0.15)
    eof_ns, jpeg = latest_frames.get(gray, (0, None))
    return jpeg if frame_fresh(eof_ns) else None

def camera_thread():
  global status_text
  global vipc_width, vipc_height, vipc_stride

  from msgq.visionipc.visionipc_pyx import VisionIpcClient, VisionStreamType

  vipc_client = VisionIpcClient(
    "camerad",
    VisionStreamType.VISION_STREAM_ROAD,
    True  # 只取最新帧，恢复请求时不逐帧追赶空闲期积压
  )

  last_print = time.monotonic()
  frame_times = []

  while True:
    with req_lock:
      req_lock.wait_for(lambda: last_snapshot_time is not None and time.monotonic() - last_snapshot_time < SNAPSHOT_IDLE_SEC)
      gray = gray_img

    # 有请求时持续重试；服务端重启后重新获取当前缓冲区。
    if not vipc_client.is_connected():
      if not vipc_client.connect(False):
        time.sleep(1)
        continue
      vipc_width = vipc_client.width
      vipc_height = vipc_client.height
      vipc_stride = vipc_client.stride

    yuv_buf = vipc_client.recv()
    if not yuv_buf or not frame_fresh(vipc_client.timestamp_eof):
      time.sleep(0.05)
      continue
    eof_ns = vipc_client.timestamp_eof
    start_time = time.monotonic()

    bgr = None
    if gray: #只处理灰度图像
      jpeg = y_to_jpeg(yuv_buf.data, vipc_width, vipc_height, vipc_stride, target_width, target_height, JPEG_QUALITY)
    else:
      bgr = convert_yuv_to_bgr(yuv_buf.data,vipc_width,vipc_height,vipc_stride) # YUV → BGR（临时）
      #bgr = yuv_nv12_to_small_bgr(yuv_buf.data, vipc_width, vipc_height, vipc_stride, target_width, target_height)
      if bgr is None:
        time.sleep(0.05)
        continue
      # BGR → JPEG（唯一输出）
      jpeg = encode_to_jpg(bgr, target_width, target_height, JPEG_QUALITY)
    if jpeg is None:
      time.sleep(0.05)
      continue
    with req_lock:
      latest_frames[gray] = (eof_ns, jpeg)
      req_lock.notify_all()

    # 统计
    t = time.monotonic() - start_time
    frame_times.append(t * 1000)

    if time.monotonic() - last_print > 2.0:
      if frame_times:
        text = (
          f"JPEG {target_width}x{target_height} | "
          f"avg {np.mean(frame_times):.1f} ms | "
          f"FPS {len(frame_times) / 2:.1f}"
        )
        #print(text)
        with status_lock:
          status_text = text
      frame_times.clear()
      last_print = time.monotonic()

    # 显式释放（帮助 GC）
    if bgr is not None:
      del bgr

    #是否需要延时
    with req_lock:
      if req_frame_time > t and gray_img == gray:
        req_lock.wait(timeout=req_frame_time - t)


def main():
    # 只在服务子进程内等待，两个依赖都可用后再启动相机线程。
    while not _load_dependencies():
        time.sleep(30)

    import logging
    logging.getLogger('werkzeug').setLevel(logging.ERROR)

    print("=" * 60)
    print("车道线服务程序")
    print("访问: http://0.0.0.0:8888")
    print("=" * 60)

    cam_thread = threading.Thread(target=camera_thread, daemon=True)
    cam_thread.start()

    time.sleep(1)

    app = Flask(__name__)

    @app.route('/')
    def index():
      return render_template_string(HTML)

    @app.route("/status")
    def status():
      with status_lock:
        return status_text

    @app.route("/roadrgb.jpg")
    def roadrgb():
      """返回最新一帧 JPEG，用于 Android 单帧抓取"""
      jpeg = request_frame(False)
      origin = "camera" if jpeg is not None else "placeholder"
      # 如果没有帧，返回一张黑色占位图
      if jpeg is None:
        import numpy as np
        import cv2
        placeholder = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', placeholder)
        jpeg = jpeg.tobytes()

      return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store", "X-OP-Frame": origin})

    @app.route("/roadgray.jpg")
    def roadgray():
      """返回最新一帧灰度 JPEG，用于 Android 单帧抓取"""
      jpeg = request_frame(True)
      origin = "camera" if jpeg is not None else "placeholder"

      if jpeg is None:
        placeholder = np.zeros((target_height, target_width), dtype=np.uint8)
        ok, jpeg = cv2.imencode(
          ".jpg",
          placeholder,
          [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )
        jpeg = jpeg.tobytes() if ok else b""

      return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store", "X-OP-Frame": origin})

    from werkzeug.serving import run_simple
    run_simple('0.0.0.0', 8888, app, threaded=True, processes=1, use_reloader=False)

if __name__ == "__main__":
    main()
