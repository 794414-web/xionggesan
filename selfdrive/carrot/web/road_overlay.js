// Display only. Road video and telemetry arrive independently; there is no
// frame ID in the browser's WebRTC track. Never hold a drawing on a frozen feed.
(() => {
  const el = id => document.getElementById(id);
  const video = el('rtcVideo'), wrap = el('rtcWrap'), canvas = el('roadCanvas');
  const ctx = canvas.getContext('2d');
  const labels = {
    zh: { roadRaw: '原图', roadAssist: '辅助', full: '全屏', exit: '退出', keyPath: '预测轨迹',
      keyLanes: '车道线', keyEdges: '路沿', keyLead: '前车', keySide: '侧方目标',
      roadNote: '位置估计，非逐帧同步，仅供观察', wait: '等待有效标定和感知数据',
      video: '等待视频帧', unavailable: '目标数据不可用', left: '左', right: '右' },
    en: { roadRaw: 'Raw', roadAssist: 'Overlay', full: 'Full', exit: 'Exit', keyPath: 'Prediction',
      keyLanes: 'Lanes', keyEdges: 'Road edges', keyLead: 'Lead', keySide: 'Side targets',
      roadNote: 'Estimated positions · not frame-synced · for observation only', wait: 'Waiting for calibration and model',
      video: 'Waiting for video', unavailable: 'Targets unavailable', left: 'L', right: 'R' },
    ko: { roadRaw: '원본', roadAssist: '보조', full: '전체 화면', exit: '나가기', keyPath: '예측 경로',
      keyLanes: '차선', keyEdges: '도로 경계', keyLead: '선행차', keySide: '측면 대상',
      roadNote: '추정 위치 · 프레임 동기화 안 됨 · 관찰용', wait: '보정 및 모델 데이터 대기 중',
      video: '영상 대기 중', unavailable: '대상 데이터 없음', left: '좌', right: '우' },
  };
  const pref = 'carrot.roadView';
  let text = labels.zh, enabled = true;
  try { enabled = localStorage.getItem(pref) !== 'raw'; } catch {}
  let w = 0, h = 0, data = null, deadline = 0, targetDeadline = 0;
  let lastFrame = -Infinity, lastCounter = null, firstSeen = 0, lastId = null;
  const hasFrames = typeof video.requestVideoFrameCallback === 'function';

  function state(message, live = false) {
    const status = el('roadState');
    if (status.textContent !== message) status.textContent = message;
    if (status.dataset.live !== String(live)) status.dataset.live = String(live);
  }

  function clear(message) {
    if (!canvas.hidden) {
      canvas.hidden = true;
      ctx.clearRect(0, 0, w, h);
    }
    state(enabled ? message : text.roadRaw);
  }

  function reset() {
    lastId = lastCounter = data = null;
    lastFrame = -Infinity;
    clear(text.video);
  }

  // The HUD and road layer share the *image* rectangle, not the video element
  // (object-fit: contain can add bars on either axis).
  function layout(left, top, width, height) {
    if (!(width > 0 && height > 0)) { w = h = 0; reset(); return; }
    const dpr = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(2400000 / (width * height)));
    const pw = Math.max(1, Math.round(width * dpr)), ph = Math.max(1, Math.round(height * dpr));
    canvas.style.left = `${left}px`;
    canvas.style.top = `${top}px`;
    if (w === width && h === height && canvas.width === pw && canvas.height === ph) return;
    w = width; h = height;
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    canvas.width = pw; canvas.height = ph;
    ctx.setTransform(pw / w, 0, 0, ph / h, 0, 0);
    render();
  }

  function point(p) {
    return Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  }

  function trace(points, closed = false) {
    if (!Array.isArray(points) || points.length < (closed ? 4 : 2) || !points.every(point)) return false;
    ctx.beginPath();
    ctx.moveTo(points[0][0] * w, points[0][1] * h);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0] * w, points[i][1] * h);
    if (closed) ctx.closePath();
    return true;
  }

  function stroke(color, width) {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  function lines(items, color, width) {
    if (!Array.isArray(items)) return;
    for (const line of items) {
      if (!Number.isFinite(line?.prob) || line.prob < 0.35 || line.prob > 1 || !trace(line.points)) continue;
      ctx.globalAlpha = line.prob;
      stroke('rgba(0,15,28,.62)', width + 2);
      stroke(color, width);
    }
    ctx.globalAlpha = 1;
  }

  function marker(target, unit) {
    if (!point(target?.point) || !target.point.every(v => v >= 0 && v <= 1) ||
        !Number.isFinite(target.distanceM) || target.distanceM <= 0) return;
    const [u, v] = target.point, x = u * w, y = v * h;
    const main = target.role === 'main', r = (main ? 10 : 6) * unit;
    const color = main ? '#55ffbd' : '#ffd36a';
    // The tip is the projected contact point. Marker size does not imply vehicle size.
    ctx.beginPath();
    ctx.moveTo(x - r, y - r * .72); ctx.lineTo(x, y); ctx.lineTo(x + r, y - r * .72);
    stroke('#041626dc', 5 * unit);
    stroke(color, 3 * unit);
    if (!main) return;
    const speed = Number.isFinite(target.speedKph) ? `  ·  ${target.speedKph} km/h` : '';
    const label = `${text.keyLead}  ${target.distanceM.toFixed(1)} m${speed}`;
    ctx.font = `600 ${Math.round(12 * unit)}px system-ui, sans-serif`;
    const boxW = ctx.measureText(label).width + 16 * unit, boxH = 23 * unit;
    if (boxW > w - 8 || boxH > h - 8) return;
    const left = Math.max(4, Math.min(w - boxW - 4, x - boxW / 2));
    const top = y > boxH + 2 * r ? y - boxH - 1.5 * r : y + 4;
    ctx.fillStyle = 'rgba(3,19,27,.9)';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(left, top, boxW, boxH, 6 * unit);
    else ctx.rect(left, top, boxW, boxH);
    ctx.fill();
    ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(label, left + boxW / 2, top + boxH / 2);
  }

  function render() {
    const now = performance.now();
    if (!enabled || document.hidden || !w || !h || video.paused || video.readyState < 2 ||
        now - lastFrame >= 500) return clear(text.video);
    if (!data || now >= deadline) return clear(text.wait);
    const unit = Math.max(.92, Math.min(1.6, w / 760));
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = ctx.lineCap = 'round';
    if (trace(data.path, true)) {
      const tint = ctx.createLinearGradient(0, h * .35, 0, h);
      tint.addColorStop(0, 'rgba(67,239,166,.08)');
      tint.addColorStop(1, 'rgba(67,239,166,.40)');
      ctx.fillStyle = tint;
      ctx.fill();
      stroke('rgba(95,255,191,.74)', 1.3 * unit);
    }
    lines(data.edges, '#ff806d', 2 * unit);
    lines(data.lanes, '#7ddfff', 2.5 * unit);
    const targets = Array.isArray(data.targets) && now < targetDeadline ? data.targets : null;
    if (targets) for (const item of targets.slice(0, 3).reverse()) marker(item, unit);
    const prob = index => {
      const p = data.lanes[index]?.prob;
      return Number.isFinite(p) && p >= 0 && p <= 1 ? `${Math.round(p * 100)}%` : '—';
    };
    const lanes = data.lanes.length === 4 ? `${text.keyLanes}  ${text.left} ${prob(1)}  ${text.right} ${prob(2)}` : text.roadAssist;
    state(targets ? lanes : `${lanes} · ${text.unavailable}`, true);
    canvas.hidden = false;
  }

  function update(frame) {
    const now = performance.now();
    if (!enabled || document.hidden || !Number.isInteger(frame?.frameId) || !Array.isArray(frame.lanes) ||
        !Number.isFinite(frame.ttlMs) || frame.ttlMs <= 0) {
      data = null;
      return clear(text.wait);
    }
    if (lastId !== frame.frameId) { lastId = frame.frameId; firstSeen = now; }
    data = frame;
    deadline = Math.min(firstSeen + 500, now + frame.ttlMs);
    targetDeadline = Number.isFinite(frame.targetTtlMs) ? Math.min(deadline, now + frame.targetTtlMs) : 0;
    render();
  }

  function mode(assist) {
    enabled = assist;
    wrap.classList.toggle('rawView', !enabled);
    el('roadRaw').setAttribute('aria-pressed', String(!enabled));
    el('roadAssist').setAttribute('aria-pressed', String(enabled));
    el('roadLegend').hidden = !enabled;
    update(null);
    try { localStorage.setItem(pref, enabled ? 'assist' : 'raw'); } catch {}
  }

  function language(lang) {
    text = labels[lang] || labels.en;
    for (const id of ['roadRaw', 'roadAssist', 'keyPath', 'keyLanes', 'keyEdges', 'keyLead', 'keySide', 'roadNote']) {
      el(id).textContent = text[id];
    }
    el('btnRtcFs').textContent = (document.fullscreenElement || document.webkitFullscreenElement) ? text.exit : text.full;
    render();
  }

  if (!ctx) { el('roadAssist').disabled = true; state('Canvas unavailable'); return; }
  el('roadRaw').onclick = () => mode(false);
  el('roadAssist').onclick = () => mode(true);
  for (const event of ['pause', 'waiting', 'emptied', 'ended', 'error']) video.addEventListener(event, reset);
  document.addEventListener('visibilitychange', reset);
  if (hasFrames) {
    const presented = now => { lastFrame = now; video.requestVideoFrameCallback(presented); };
    video.requestVideoFrameCallback(presented);
  }
  setInterval(() => {
    const now = performance.now();
    if (!hasFrames && !video.paused && video.readyState >= 2) {
      const counter = video.getVideoPlaybackQuality?.().totalVideoFrames ?? video.currentTime;
      if (lastCounter !== null && counter !== lastCounter) lastFrame = now;
      lastCounter = counter;
    }
    if (!data) return;
    if (now >= deadline || now - lastFrame >= 500) {
      data = null;
      clear(now >= deadline ? text.wait : text.video);
    } else if (targetDeadline && now >= targetDeadline) {
      targetDeadline = 0;
      render();
    }
  }, 80);

  mode(enabled);
  window.RoadOverlay = { layout, update, reset, language };
})();
