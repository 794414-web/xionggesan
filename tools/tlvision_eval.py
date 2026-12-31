#!/usr/bin/env python3
"""车载红绿灯模型精度评估（mAP@0.5 + 危险混淆）。

为什么单独做
------------
之前只验证了「模型能跑通、能出框」，这是必要但不充分：真正决定能不能上车的
是两个数——
  1. 每类的 mAP/召回：漏检红灯 = 该停没停；
  2. 红绿互串次数：把红判成绿，就是这个路口直接走。
尤其是第 2 项，汇总成 mAP 是看不见的（红绿各错一半，mAP 依然好看）。

数据格式：YOLO 检测集
--------------------
  images/xxx.jpg        labels/xxx.txt        # 每行: cls cx cy w h（归一化 0~1）
  没有 txt 的图按「负样本」处理（只产生误检，不计漏检），路口空景就靠它。

用法
----
  python3 tools/tlvision_eval.py --images /data/tl/images --labels /data/tl/labels
  python3 tools/tlvision_eval.py --check --images ... --labels ...   # 只看数据集
  python3 tools/tlvision_eval.py --selftest                          # 验证指标算法

判读建议（本车场景）
  mAP50 >= 0.85 且 红灯召回 >= 0.90 才算可用；红->绿 混淆必须 < 0.5%。
  达不到就先补数据（夜间/逆光/远距离/大角度），别急着调融合阈值——阈值只能
  在两个都差不多的源之间取舍，救不了一个方向性错误的模型。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

CLASSES = ['GREEN', 'GREEN', 'RED', 'RED_LEFT', 'YELLOW', 'GREEN_LEFT', 'RED_YELLOW']
# 颜色组：判决只看颜色，箭头与否另算
COLOR_GROUP = {0: 'green', 1: 'green', 5: 'green',
               2: 'red', 3: 'red', 6: 'red',
               4: 'yellow'}
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


# ---------------------------------------------------------------- 几何/匹配

def iou(a, b):
  """a/b = (x1,y1,x2,y2)"""
  x1 = max(a[0], b[0])
  y1 = max(a[1], b[1])
  x2 = min(a[2], b[2])
  y2 = min(a[3], b[3])
  w = max(0.0, x2 - x1)
  h = max(0.0, y2 - y1)
  inter = w * h
  aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
  bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
  u = aa + bb - inter
  return inter / u if u > 0 else 0.0


def match_image(gt, dets, iou_thr=0.5):
  """单图匹配。返回 (matched, conf_mat, assign)。

  matched: 与 gt 等长的 bool，标出哪些 GT 被正确类别的框覆盖；
  conf_mat: [(gt_cls, det_cls)] 每个 GT 的最佳重叠框（不分类别），用于红绿互串；
  assign: 每个 det 是否算 TP（按 conf 从高到低贪心，一框一 GT）。
  """
  gt_used = [False] * len(gt)
  det_tp = [False] * len(dets)
  matched = [False] * len(gt)
  conf_mat = []

  order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
  for i in order:
    best, best_iou = -1, 0.0
    for j, g in enumerate(gt):
      if gt_used[j]:
        continue
      v = iou(dets[i][2:6], g[1:5])
      if v > best_iou:
        best, best_iou = j, v
    if best >= 0 and best_iou >= iou_thr:
      gt_used[best] = True
      if dets[i][0] == gt[best][0]:
        det_tp[i] = True
        matched[best] = True

  for j, g in enumerate(gt):
    bi, bv = -1, 0.0
    for i, d in enumerate(dets):
      v = iou(d[2:6], g[1:5])
      if v > bv:
        bi, bv = i, v
    if bi >= 0 and bv >= iou_thr:
      conf_mat.append((g[0], dets[bi][0]))
  return matched, conf_mat, det_tp


def ap_from_pr(recall, precision):
  """全点插值 AP（VOC2010+）。输入是按 conf 降序的逐点 recall/precision。"""
  if not len(recall):
    return 0.0
  mrec = np.concatenate(([0.0], np.asarray(recall), [1.0]))
  mpre = np.concatenate(([0.0], np.asarray(precision), [0.0]))
  for i in range(len(mpre) - 2, -1, -1):
    mpre[i] = max(mpre[i], mpre[i + 1])
  idx = np.where(mrec[1:] != mrec[:-1])[0]
  return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_class(preds, n_gt, cls):
  """preds: [(img_idx, conf, tp)]；返回 (ap, p, r, tp, fp, n_pred)。"""
  if n_gt == 0:
    return None
  rows = sorted([p for p in preds if p[3] == cls], key=lambda x: -x[1])
  if not rows:
    return (0.0, 0.0, 0.0, 0, 0, 0)
  tp = fp = 0
  rec, pre = [], []
  for (_, _, is_tp, _c) in rows:
    tp += 1 if is_tp else 0
    fp += 0 if is_tp else 1
    rec.append(tp / float(n_gt))
    pre.append(tp / float(tp + fp))
  ap = ap_from_pr(rec, pre)
  P = tp / float(tp + fp) if tp + fp else 0.0
  R = tp / float(n_gt)
  return (ap, P, R, tp, fp, len(rows))


def pr_at(preds, n_gt, cls, conf):
  """工作点（实际部署用的 conf）上的 P/R。"""
  if n_gt == 0:
    return (0.0, 0.0, 0, 0)
  tp = fp = 0
  for (_, cf, is_tp, c) in preds:
    if c != cls or cf < conf:
      continue
    tp += 1 if is_tp else 0
    fp += 0 if is_tp else 1
  return (tp / float(tp + fp) if tp + fp else 0.0, tp / float(n_gt), tp, fp)


# ---------------------------------------------------------------- 数据集

def load_labels(path, img_w, img_h):
  """读 YOLO txt -> [(cls, x1,y1,x2,y2)] 像素坐标。坏行跳过并计数。"""
  out, bad = [], 0
  try:
    with open(path, encoding='utf-8') as f:
      for line in f:
        p = line.split()
        if len(p) < 5:
          if line.strip():
            bad += 1
          continue
        try:
          c = int(float(p[0]))
          cx, cy, w, h = (float(v) for v in p[1:5])
        except ValueError:
          bad += 1
          continue
        if not (0 <= c < len(CLASSES)):
          bad += 1
          continue
        out.append((c, (cx - w / 2) * img_w, (cy - h / 2) * img_h,
                    (cx + w / 2) * img_w, (cy + h / 2) * img_h))
  except OSError:
    pass
  return out, bad


def scan_dataset(images_dir, labels_dir):
  names = []
  for n in sorted(os.listdir(images_dir)):
    if n.lower().endswith(IMG_EXT):
      names.append(n)
  pairs = []
  no_label = 0
  for n in names:
    stem = os.path.splitext(n)[0]
    lp = os.path.join(labels_dir, stem + '.txt')
    if os.path.exists(lp):
      pairs.append((os.path.join(images_dir, n), lp))
    else:
      no_label += 1
      pairs.append((os.path.join(images_dir, n), ''))
  return pairs, no_label


def dataset_report(images_dir, labels_dir):
  pairs, no_label = scan_dataset(images_dir, labels_dir)
  hist = {i: 0 for i in range(len(CLASSES))}
  bad = 0
  empty = 0
  for _, lp in pairs:
    if not lp:
      continue
    gt, b = load_labels(lp, 1928, 1208)   # 归一化，尺寸无关
    bad += b
    if not gt:
      empty += 1
    for g in gt:
      hist[g[0]] += 1
  print('图片 %d 张（无标注文件 %d -> 当负样本）' % (len(pairs), no_label))
  print('标注框 %d 个，坏行 %d，空标注文件 %d' % (sum(hist.values()), bad, empty))
  for i, name in enumerate(CLASSES):
    print('  %-12s %5d' % (name, hist[i]))
  if sum(hist.values()) == 0:
    print('\n!! 一个框都没有。labels 目录是否和 images 同名对应？')
    return 1
  if no_label == len(pairs):
    print('\n!! 所有图都缺标注文件，检查 labels 路径')
    return 1
  red = hist[2] + hist[3] + hist[6]
  if red < 100:
    print('\n提示：红灯样本只有 %d 个，红灯召回会很不稳；建议 >= 300。' % red)
  return 0


# ---------------------------------------------------------------- 主评估

def collect(images_dir, labels_dir, backend, limit, iou_match):
  """跑一遍推理，留下两类中间结果。

    preds     —— 全量低分框（AP 与工作点无关，一次算好）
    per_image —— 每张图的 gt 与 dets（在工作点上重算混淆要用）

  分开存的原因：AP 需要完整的 PR 曲线，而「红判绿」这种危险混淆必须在
  部署工作点上统计。用 conf=0.001 收集来的噪声框去算混淆，等于把「模型
  在 0.01 分上瞎猜」记成「模型把红灯认成绿灯」，而那个百分比直接决定能
  不能上车，不能这么糊过去。
  """
  import cv2
  pairs, _ = scan_dataset(images_dir, labels_dir)
  if limit:
    pairs = pairs[:limit]
  if not pairs:
    return None

  gt_counts = {i: 0 for i in range(len(CLASSES))}
  preds = []
  per_image = {}
  n_img = n_box_gt = n_box_det = bad = 0

  for k, (ip, lp) in enumerate(pairs):
    img = cv2.imread(ip)
    if img is None:
      continue
    h, w = img.shape[:2]
    gt = []
    if lp:
      gt, b = load_labels(lp, w, h)
      bad += b
    n_img += 1
    n_box_gt += len(gt)
    for g in gt:
      gt_counts[g[0]] += 1
    dets = backend.infer(img)
    n_box_det += len(dets)
    _matched, _cm, det_tp = match_image(gt, dets, iou_match)
    per_image[k] = (gt, dets)
    for n, dd in enumerate(dets):
      preds.append((k, float(dd[1]), det_tp[n], int(dd[0])))

  return {'preds': preds, 'per_image': per_image, 'gt_counts': gt_counts,
          'n_img': n_img, 'n_box_gt': n_box_gt, 'n_box_det': n_box_det, 'bad': bad}


def confusion_at(per_image, conf, iou_match=0.5, weights=None):
  """工作点上的颜色混淆：只在 conf 以上的框里给每个 GT 找最佳重叠。

  weights 给每张图一个权重（默认 1）。按遭遇加权时用 episode_weights() 的结果，
  否则一段 40 秒红灯的几百张近似重复图会把百分比压成「停留时长」的函数。
  """
  cm = {}
  for k, (gt, dets) in per_image.items():
    w = 1.0 if weights is None else float(weights.get(k, 1.0))
    usable = [d for d in dets if float(d[1]) >= conf]
    if not usable:
      continue
    _m, pair, _t = match_image(gt, usable, iou_match)
    for gc, dc in pair:
      key = (COLOR_GROUP.get(gc, '?'), COLOR_GROUP.get(dc, '?'))
      cm[key] = cm.get(key, 0) + w
  return cm


def color_series(per_image):
  """按图序输出每张图的真值颜色：'red' / 'green' / 'none' / 'mixed'。"""
  out = []
  for k in sorted(per_image):
    gt = per_image[k][0]
    groups = {COLOR_GROUP.get(g[0], '?') for g in gt}
    groups.discard('?')
    if not groups:
      out.append((k, 'none'))
    elif len(groups) == 1:
      out.append((k, groups.pop()))
    else:
      out.append((k, 'mixed'))
  return out


def episode_weights(per_image):
  """同色连续段 = 一次遭遇；每段总权重 1，段内每帧 1/段长。

  每帧都是独立样本的前提不成立：相邻视频帧几乎完全相同，一段长红灯等待
  会刷出几百帧重复证据。zoompilot 的 train_transition_probe 也按
  1/每个(遭遇×颜色) 加权，注释写的是「neighboring video frames are not
  independent evidence, and a long red wait must not dominate optimization」。
  """
  series = color_series(per_image)
  weights = {}
  start = 0
  for i in range(1, len(series) + 1):
    if i == len(series) or series[i][1] != series[start][1]:
      size = max(1, i - start)
      for j in range(start, i):
        weights[series[j][0]] = 1.0 / size
      start = i
  return weights


def _image_vote(gt, dets, conf, iou_match):
  """一张图被判成什么颜色：出现红框就算红（保守），全绿才算绿。"""
  usable = [d for d in dets if float(d[1]) >= conf]
  _m, pair, _t = match_image(gt, usable, iou_match)
  groups = {COLOR_GROUP.get(dc, '?') for _gc, dc in pair}
  groups.discard('?')
  if 'red' in groups:
    return 'red'
  return 'green' if groups == {'green'} else 'none'


def episode_confusion(per_image, conf, iou_match=0.5):
  """遭遇口径的颜色混淆：一次遭遇只投一票，不按帧数计。

  这是上车的真正问题：**这个路口会不会直接开过去**。按帧统计时，一段红灯
  只要中间有 5% 的帧判绿，指标就是 5%；按遭遇统计则是「每 20 个路口错 1 个」
  —— 后者才是驾驶员能感知、也是门槛该衡量的东西。

  段内过半帧判绿，这次遭遇才记「红判绿」。单帧抖动不升级成一次错误。
  """
  series = color_series(per_image)
  cm = {}
  n_ep = {'red': 0, 'green': 0, 'none': 0, 'mixed': 0}
  start = 0
  for i in range(1, len(series) + 1):
    if i == len(series) or series[i][1] != series[start][1]:
      truth = series[start][1]
      n_ep[truth] = n_ep.get(truth, 0) + 1
      if truth in ('red', 'green'):
        votes = [_image_vote(per_image[series[j][0]][0], per_image[series[j][0]][1],
                             conf, iou_match) for j in range(start, i)]
        n = len(votes)
        if votes.count('green') * 2 > n:
          pred = 'green'
        elif votes.count('red') * 2 > n:
          pred = 'red'
        else:
          pred = 'none'
        cm[(truth, pred)] = cm.get((truth, pred), 0) + 1
      start = i
  return cm, n_ep


def summarize(d, conf, iou_match=0.5):
  """给定工作点 conf，算出全部指标。纯函数，扫描阈值时反复调用。"""
  preds, gt_counts = d['preds'], d['gt_counts']
  aps, per = {}, []
  for c in range(len(CLASSES)):
    n_gt = gt_counts[c]
    e = eval_class(preds, n_gt, c)
    if e is None:
      continue
    ap = e[0]
    P, R, tp, fp = pr_at(preds, n_gt, c, conf)
    f1 = 2 * P * R / (P + R) if P + R else 0.0
    aps[c] = ap
    per.append((c, n_gt, ap, P, R, f1, tp, fp))

  cm = confusion_at(d['per_image'], conf, iou_match)
  cm_ep, n_ep = episode_confusion(d['per_image'], conf, iou_match)
  n_red = sum(gt_counts[c] for c in range(len(CLASSES)) if COLOR_GROUP.get(c) == 'red')
  n_green = sum(gt_counts[c] for c in range(len(CLASSES)) if COLOR_GROUP.get(c) == 'green')
  rg = cm.get(('red', 'green'), 0)
  gr = cm.get(('green', 'red'), 0)
  egg = cm_ep.get(('red', 'green'), 0)
  return {'map50': float(np.mean(list(aps.values()))) if aps else 0.0,
          'red_rec': _group_recall(preds, gt_counts, conf, ('red',)),
          'r2g': (rg / float(n_red) * 100) if n_red else 0.0,
          'g2r': (gr / float(n_green) * 100) if n_green else 0.0,
          'rg': rg, 'gr': gr, 'n_red': n_red, 'per': per, 'cm': cm,
          # 遭遇口径：一次遭遇投一票（过半帧判绿才算这次路口走了）
          'cm_ep': cm_ep, 'ep': n_ep,
          'rg_ep': egg,
          'r2g_ep': (egg / float(n_ep['red']) * 100) if n_ep.get('red') else 0.0}


def print_report(d, s, conf):
  print('\n评估 %d 张图：GT %d 框，检出 %d 框，坏标注行 %d\n'
        % (d['n_img'], d['n_box_gt'], d['n_box_det'], d['bad']))
  hdr = '%-12s %6s %8s %8s %8s %8s' % ('类别', 'GT', 'AP50', 'P@%.2f' % conf,
                                       'R@%.2f' % conf, 'F1')
  print(hdr)
  print('-' * len(hdr))
  for (c, n_gt, ap, P, R, f1, tp, fp) in s['per']:
    print('%-12s %6d %8.3f %8.3f %8.3f %8.3f   (tp %d / fp %d)'
          % (CLASSES[c], n_gt, ap, P, R, f1, tp, fp))
  print('-' * len(hdr))
  print('mAP@0.5 = %.3f   红组召回 = %.3f' % (s['map50'], s['red_rec']))
  print('危险混淆：红判绿 %d 次（%.2f%%）  绿判红 %d 次（%.2f%%）'
        % (s['rg'], s['r2g'], s['gr'], s['g2r']))
  ep = s.get('ep') or {}
  if ep.get('red') or ep.get('green'):
    print('遭遇口径：红遭遇 %d 次，其中判绿 %d 次（%.2f%%，每 %.0f 个路口错 1 个）'
          % (ep.get('red', 0), s['rg_ep'], s['r2g_ep'],
             (100.0 / s['r2g_ep']) if s['r2g_ep'] else 0.0))
    print('          绿遭遇 %d 次，其中判红 %d 次'
          % (ep.get('green', 0), s['cm_ep'].get(('green', 'red'), 0)))


def verdict_issues(s):
  """上车门槛。阈值是固定的，不看运行参数，以免被调参掩盖问题。"""
  issues = []
  if s['map50'] < 0.85:
    issues.append('mAP@0.5 %.3f < 0.85：整体不可用，先补数据/再训' % s['map50'])
  if s['n_red'] and s['red_rec'] < 0.90:
    issues.append('红灯召回 %.3f < 0.90：会漏停，先别上车' % s['red_rec'])
  if s['r2g'] >= 0.5:
    issues.append('红判绿 %.2f%% >= 0.5%%：等于这个路口直接走' % s['r2g'])
  # 遭遇口径更贴近「驾驶员会不会被带走」：段内过半帧判绿才算一次，容不下抖动。
  # 一次都不能有 —— 一个这样的路口就是一次闯红灯。
  if s.get('rg_ep', 0) > 0:
    issues.append('遭遇口径出现 %d 次红灯整段判绿：这些路口会直接开过去'
                  % s['rg_ep'])
  return issues


def print_verdict(s):
  issues = verdict_issues(s)
  print('')
  if issues:
    for x in issues:
      print(' FAIL  %s' % x)
    return 1
  print(' PASS  精度达标（阈值见脚本头注释）')
  return 0


def scan_conf(d, confs, iou_match=0.5):
  """扫工作点。AP 与 conf 无关，所以这里只重算工作点指标，不重跑推理。"""
  print('\n%-6s %8s %9s %9s %9s' % ('conf', 'mAP50', 'red-R', 'r->g %', 'g->r %'))
  rows = []
  for c in confs:
    s = summarize(d, c, iou_match)
    rows.append((c, s))
    print('%-6.2f %8.3f %9.3f %9.2f %9.2f'
          % (c, s['map50'], s['red_rec'], s['r2g'], s['g2r']))
  ok = [(c, s) for (c, s) in rows if not verdict_issues(s)]
  if ok:
    print('  满足上车门槛的阈值: %s' % ', '.join('%.2f' % c for c, _ in ok))
  else:
    print('  没有任何阈值能同时满足门槛 —— 是模型问题，不是阈值问题')
  return rows


def scan_resize(images_dir, labels_dir, model, imgsz, iou_nms, iou_match, limit, confs):
  """同一模型、同一标注集，只换预处理，看哪个更准。

  这是「预处理该用哪种」唯一诚实的答案来源：别人在别的数据集上量到的
  差距（例如 91.8% vs 77.7%）不能套到我们的模型和我们的路口上。
  """
  from selfdrive.carrot.trafficlight_vision import YoloBackend

  rows = []
  for mode in ('letterbox', 'squash'):
    backend = YoloBackend(model, imgsz=imgsz, conf=0.001, iou=iou_nms, resize=mode)
    d = collect(images_dir, labels_dir, backend, limit, iou_match)
    if d is None:
      print('没找到图片: %s' % images_dir)
      return None
    for c in confs:
      rows.append((mode, backend.kind, c, summarize(d, c, iou_match)))

  print('\n%-9s %-13s %6s %8s %9s %9s'
        % ('resize', '后端', 'conf', 'mAP50', 'red-R', 'r->g %'))
  for (mode, kind, c, st) in rows:
    print('%-9s %-13s %6.2f %8.3f %9.3f %9.2f'
          % (mode, kind, c, st['map50'], st['red_rec'], st['r2g']))
  return rows


def run(images_dir, labels_dir, model, conf, iou_nms, iou_match, limit, imgsz,
        resize='letterbox'):
  try:
    from selfdrive.carrot.trafficlight_vision import YoloBackend
  except Exception as e:
    print('无法加载视觉模块（需要在 openpilot 仓库根目录跑）: %s' % e)
    return 2
  try:
    import cv2  # noqa: F401
  except ImportError:
    print('需要 cv2 读图：pip3 install opencv-python-headless')
    return 2

  backend = YoloBackend(model, imgsz=imgsz, conf=0.001, iou=iou_nms, resize=resize)
  print('模型 %s  后端 %s  输入 %d  预处理 %s'
        % (os.path.basename(model), backend.kind, backend.imgsz, backend.resize))

  d = collect(images_dir, labels_dir, backend, limit, iou_match)
  if d is None:
    print('没找到图片: %s' % images_dir)
    return 2
  s = summarize(d, conf, iou_match)
  print_report(d, s, conf)
  return print_verdict(s)


def _group_recall(preds, gt_counts, conf, groups):
  """某一组颜色的合并召回（红组内部各相位算一类看）。"""
  n_gt = sum(gt_counts[c] for c in range(len(CLASSES))
             if COLOR_GROUP.get(c) in groups)
  if n_gt == 0:
    return 0.0
  tp = 0
  for (_, cf, is_tp, c) in preds:
    if cf >= conf and is_tp and COLOR_GROUP.get(c) in groups:
      tp += 1
  return tp / float(n_gt)


# ---------------------------------------------------------------- 自测

def selftest():
  """验证指标算法本身。指标算错比模型差更可怕——会给出虚假的安全感。"""
  fails = []

  def ck(name, cond, detail=''):
    if cond:
      print('  PASS %s' % name)
    else:
      fails.append(name)
      print('  FAIL %s  %s' % (name, detail))

  print('[E1] IoU')
  ck('完全重合 = 1', abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6)
  ck('不重叠 = 0', iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0)
  ck('半重叠 = 1/3', abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3.0) < 1e-6,
     iou((0, 0, 10, 10), (5, 0, 15, 10)))

  print('\n[E2] AP：完美预测 = 1.0')
  gt = [(2, 0, 0, 10, 10), (2, 100, 100, 110, 110)]
  dets = [(2, 0.9, 0, 0, 10, 10), (2, 0.8, 100, 100, 110, 110)]
  m, cm, tp = match_image(gt, dets)
  ck('两个都算 TP', tp == [True, True], tp)
  preds = [(0, 0.9, True, 2), (0, 0.8, True, 2)]
  e = eval_class(preds, 2, 2)
  ck('AP = 1.0', abs(e[0] - 1.0) < 1e-6, e[0])

  print('\n[E3] AP：漏一个 = 0.5~0.75（全点插值）')
  e = eval_class([(0, 0.9, True, 2), (0, 0.8, True, 2)], 3, 2)
  ck('未达 1.0 且 > 0', 0 < e[0] < 1.0, e[0])
  ck('漏检时 R=2/3', abs(e[2] - 2 / 3.0) < 1e-6, e[2])
  print('     （该值 = %.3f，反映「排在前面的都对，但只召回一半多」）' % e[0])

  print('\n[E4] 重复检测要扣分')
  gt = [(2, 0, 0, 10, 10)]
  dets = [(2, 0.9, 0, 0, 10, 10), (2, 0.7, 1, 1, 11, 11)]
  m, cm, tp = match_image(gt, dets)
  ck('一框一 GT：第二个是 FP', tp == [True, False], tp)
  # 只有一个 GT 时，AP 在召回=1 处饱和，多出来的 FP 不影响面积（VOC 定义如此）。
  # 要看见扣分，得让 FP 夹在两个 TP 中间、把低召回段的精度拉下去。
  gt2 = [(2, 0, 0, 10, 10), (2, 100, 100, 110, 110)]
  dets2 = [(2, 0.9, 0, 0, 10, 10), (2, 0.8, 1, 1, 11, 11), (2, 0.6, 100, 100, 110, 110)]
  m2, _, tp2 = match_image(gt2, dets2)
  ck('中间那个重复框被判 FP', tp2 == [True, False, True], tp2)
  e = eval_class([(0, 0.9, True, 2), (0, 0.8, False, 2), (0, 0.6, True, 2)], 2, 2)
  ck('AP < 1（被重复框拉低）', e[0] < 1.0, e[0])
  ck('P = 2/3', abs(e[1] - 2 / 3.0) < 1e-6, e[1])

  print('\n[E5] 类别错 = 不算 TP，但要记红绿互串')
  gt = [(2, 0, 0, 10, 10)]          # 红
  dets = [(0, 0.9, 0, 0, 10, 10)]   # 绿色（错）
  m, cm, tp = match_image(gt, dets)
  ck('类别不对不算命中', tp == [False], tp)
  ck('记录了错配 (red=2 -> green=0)', (2, 0) in cm, cm)
  ck('颜色组映射 red->green', COLOR_GROUP[2] == 'red' and COLOR_GROUP[0] == 'green')

  print('\n[E6] 工作点 P/R')
  preds = [(0, 0.9, True, 2), (0, 0.8, False, 2), (0, 0.2, True, 2)]
  P, R, tp, fp = pr_at(preds, 2, 2, 0.35)
  ck('conf>=0.35 才计入', (tp, fp) == (1, 1), (tp, fp))
  ck('P=0.5', abs(P - 0.5) < 1e-6, P)
  ck('R=0.5', abs(R - 0.5) < 1e-6, R)

  print('\n[E7] 空 GT / 空预测不炸')
  ck('无 GT 返回 None', eval_class(preds, 0, 2) is None)
  ck('无预测 AP=0', eval_class([], 3, 2)[0] == 0.0)

  print('\n[E8] 标注解析')
  import tempfile
  tmp = tempfile.mkdtemp(prefix='tleval_')
  p = os.path.join(tmp, 'a.txt')
  with open(p, 'w', encoding='utf-8') as f:
    f.write('2 0.5 0.5 0.1 0.1\n')
    f.write('9 0.5 0.5 0.1 0.1\n')     # 非法类别
    f.write('bad line\n')
    f.write('\n')
  gt, bad = load_labels(p, 1000, 800)
  ck('合法行解析出来', len(gt) == 1, len(gt))
  ck('坏行计数', bad == 2, bad)
  ck('反归一化正确', abs(gt[0][1] - 450) < 1 and abs(gt[0][3] - 550) < 1, gt[0])

  print('\n[E9] 危险混淆必须按工作点统计')
  # 一个红灯 GT：红框 IoU 0.81（0.90 分），绿框 IoU 1.00（0.01 分）。
  # 旧实现在全量框里给每个 GT 找「最佳 IoU」，必然选中那个 0.01 分的绿框，
  # 于是报出一次「红判绿」—— 可它在部署工作点上根本不会被输出。
  # 这个数直接决定能不能上车，虚高会让人一直不敢上，虚低会掩盖真问题。
  per_image = {0: ([(2, 0, 0, 10, 10)],
                    [(2, 0.90, 0, 0, 9, 9), (0, 0.01, 0, 0, 10, 10)])}
  cm_lo = confusion_at(per_image, 0.001)
  cm_hi = confusion_at(per_image, 0.35)
  ck('全量统计会误报红判绿', cm_lo.get(('red', 'green')) == 1, cm_lo)
  ck('工作点统计不误报', ('red', 'green') not in cm_hi, cm_hi)
  ck('工作点仍看见红', cm_hi.get(('red', 'red')) == 1, cm_hi)

  d = {'preds': [(0, 0.90, True, 2), (0, 0.01, False, 0)],
       'per_image': per_image,
       'gt_counts': {c: (1 if c == 2 else 0) for c in range(len(CLASSES))},
       'n_img': 1, 'n_box_gt': 1, 'n_box_det': 2, 'bad': 0}
  s_lo = summarize(d, 0.001)
  s_hi = summarize(d, 0.35)
  ck('低工作点红判绿 = 100%', abs(s_lo['r2g'] - 100.0) < 1e-6, s_lo['r2g'])
  ck('工作点红判绿 = 0', s_hi['r2g'] == 0.0, s_hi['r2g'])
  ck('AP 与工作点无关', abs(s_lo['map50'] - s_hi['map50']) < 1e-9,
     (s_lo['map50'], s_hi['map50']))

  print('\n[E10] 阈值扫描参数')
  ck(': 形式', parse_confs('0.15:0.55:0.05', 0.35) ==
     [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55],
     parse_confs('0.15:0.55:0.05', 0.35))
  ck(', 形式', parse_confs('0.2,0.3', 0.35) == [0.2, 0.3])
  ck('空串用默认', parse_confs('', 0.35) == [0.35])

  print('\n[E11] 遭遇口径（一次遭遇投一票，不按帧数）')
  red_cls = next(i for i in range(len(CLASSES)) if COLOR_GROUP.get(i) == 'red')
  green_cls = next(i for i in range(len(CLASSES)) if COLOR_GROUP.get(i) == 'green')

  def one(cls, det_cls):
    return ([(cls, 0, 0, 10, 10)], [(det_cls, 0.9, 0, 0, 10, 10)])

  def build(n_red, red_green_frames, n_green, green_red_frames=0):
    pi = {}
    k = 0
    for _ in range(n_red):
      pi[k] = one(red_cls, green_cls if k < red_green_frames else red_cls)
      k += 1
    for _ in range(n_green):
      pi[k] = one(green_cls, red_cls if (k - n_red) < green_red_frames else green_cls)
      k += 1
    return pi

  # 200 帧红 + 10 帧绿：两个遭遇，段内权重各为 1/200 与 1/10（合计 2）
  pi = build(200, 0, 10)
  w = episode_weights(pi)
  ck('权重总和 = 遭遇数', abs(sum(w.values()) - 2.0) < 1e-9, sum(w.values()))
  ck('红段每帧 1/200', abs(w[0] - 1 / 200.0) < 1e-12, w[0])
  ck('绿段每帧 1/10', abs(w[200] - 1 / 10.0) < 1e-12, w[200])

  cm, n_ep = episode_confusion(pi, 0.35)
  ck('遭遇数：红 1 绿 1', n_ep['red'] == 1 and n_ep['green'] == 1, n_ep)
  ck('完美预测无红判绿', cm.get(('red', 'green'), 0) == 0, cm)

  # 200 帧里 3 帧判绿（1.5%）：帧口径看得见，遭遇口径不该升级成一次错误
  pi_a = build(200, 3, 10)
  cm_a, _ = episode_confusion(pi_a, 0.35)
  cmf_a = confusion_at(pi_a, 0.35)
  ck('帧口径看见 3 帧红判绿', abs(cmf_a.get(('red', 'green'), 0) - 3) < 1e-9, cmf_a)
  ck('遭遇口径不升级单帧抖动', cm_a.get(('red', 'green'), 0) == 0, cm_a)

  # 200 帧里 120 帧判绿（过半）：这一次遭遇就是「直接开过去」
  pi_b = build(200, 120, 10)
  cm_b, _ = episode_confusion(pi_b, 0.35)
  ck('过半判绿算一次红判绿', cm_b.get(('red', 'green'), 0) == 1, cm_b)

  # 两段红分开计：段内权重相等，不会被更长的段压过
  pi_c = build(200, 0, 10)
  pi_c.update({k + 210: v for k, v in build(20, 20, 0).items()})
  cm_c, n_ep_c = episode_confusion(pi_c, 0.35)
  ck('红遭遇计到 2 次', n_ep_c['red'] == 2, n_ep_c)
  ck('第二段整段判绿记 1 次', cm_c.get(('red', 'green'), 0) == 1, cm_c)

  # 无 GT 的段不算遭遇，也不进分母
  pi_d = {0: ([], []), 1: ([], [])}
  cm_d, n_ep_d = episode_confusion(pi_d, 0.35)
  ck('无 GT 段不计红绿遭遇', n_ep_d['red'] == 0 and n_ep_d['green'] == 0, n_ep_d)

  # E9 的教训：工作点以下的噪声框不能当结论
  pi_e = {k: ([(red_cls, 0, 0, 10, 10)], [(green_cls, 0.01, 0, 0, 10, 10)]) for k in range(4)}
  cm_e, _ = episode_confusion(pi_e, 0.35)
  ck('工作点以下不记红判绿', cm_e.get(('red', 'green'), 0) == 0, cm_e)

  print('')
  if fails:
    print('%d 项失败: %s' % (len(fails), fails))
    return 1
  print('全部通过')
  return 0


def parse_confs(text, default):
  """'0.15:0.55:0.05' 或 '0.2,0.3' -> 阈值列表。空串返回 [default]。"""
  text = (text or '').strip()
  if not text:
    return [default]
  if ':' in text:
    parts = text.split(':')
    if len(parts) != 3:
      raise ValueError('扫描格式应为 start:stop:step，例如 0.15:0.55:0.05')
    lo, hi, step = (float(x) for x in parts)
    if step <= 0:
      raise ValueError('步长必须 > 0')
    out, v = [], lo
    while v <= hi + 1e-9:
      out.append(round(v, 4))
      v += step
    return out
  return [float(x) for x in text.split(',') if x.strip()]


def main():
  ap = argparse.ArgumentParser(description='车载红绿灯模型精度评估')
  ap.add_argument('--images', default='')
  ap.add_argument('--labels', default='')
  ap.add_argument('--model', default=os.path.join(ROOT, 'tools/camerastream/best.onnx'))
  ap.add_argument('--conf', type=float, default=0.35, help='工作点置信度（部署时用的那个）')
  ap.add_argument('--iou-nms', type=float, default=0.45)
  ap.add_argument('--iou-match', type=float, default=0.5, help='AP 的 IoU 阈值')
  ap.add_argument('--imgsz', type=int, default=0, help='0=自动读模型')
  ap.add_argument('--limit', type=int, default=0, help='只跑前 N 张（快速冒烟）')
  ap.add_argument('--check', action='store_true', help='只检查数据集结构')
  ap.add_argument('--json', default='', help='结果写到 json')
  ap.add_argument('--resize', default='letterbox', choices=['letterbox', 'squash'],
                  help='预处理方式（与车上 --resize 一致）')
  ap.add_argument('--scan-conf', default='',
                  help='扫工作点：0.15:0.55:0.05 或 0.2,0.3,0.35；不重跑推理')
  ap.add_argument('--scan-resize', action='store_true',
                  help='letterbox 与 squash 各跑一遍，用数据决定预处理')
  ap.add_argument('--selftest', action='store_true')
  a = ap.parse_args()

  if a.selftest:
    return selftest()
  if not a.images or not a.labels:
    ap.error('--images 与 --labels 必填（或用 --selftest）')
  if not os.path.isdir(a.images):
    print('images 目录不存在: %s' % a.images)
    return 2
  if not os.path.isdir(a.labels):
    print('labels 目录不存在: %s' % a.labels)
    return 2
  if a.check:
    return dataset_report(a.images, a.labels)

  confs = parse_confs(a.scan_conf, a.conf)
  if a.scan_resize:
    scan_resize(a.images, a.labels, a.model, a.imgsz, a.iou_nms, a.iou_match,
                a.limit, confs)
    return 0
  if a.scan_conf:
    from selfdrive.carrot.trafficlight_vision import YoloBackend
    backend = YoloBackend(a.model, imgsz=a.imgsz, conf=0.001, iou=a.iou_nms,
                          resize=a.resize)
    d = collect(a.images, a.labels, backend, a.limit, a.iou_match)
    if d is None:
      print('没找到图片: %s' % a.images)
      return 2
    scan_conf(d, confs, a.iou_match)
    return 0

  return run(a.images, a.labels, a.model, a.conf, a.iou_nms, a.iou_match,
             a.limit, a.imgsz, a.resize)


if __name__ == '__main__':
  sys.exit(main())
