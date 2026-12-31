# -*- coding: utf-8 -*-
"""车道归属（road corridor）影子模式框架。

作用：交叉路口存在多条道路，每条道路有自己的红绿灯。当前视觉链路
把所有灯都当"本车前方"处理，导致路口把对向/侧向的灯也算进来。

本模块在影子模式（mode=1）下，把每个红绿灯检测框投影到地面世界坐标，
计算其相对本车的横向偏移，判断属于「本车道前方 / 左路 / 右路 / 对向」，
并记录到日志供离线分析。mode=2 的控制分支预留，暂不接主链。

相机内参来自 18 号文档标定：focal=1141.5, 主点(672,380)。
用法：
  rc = RoadCorridor(mode=1)   # 0=关 1=影子记录 2=控制(预留)
  for det in detections:
      rc.project(det)          # det = (x1,y1,x2,y2,cls,conf)
"""

FOCAL = 1141.5
CX, CY = 672.0, 380.0
# 相机外参（安装高度、俯仰角），18号文档未标定，先用可逆默认值
CAM_HEIGHT = 1.2        # m
CAM_PITCH = 0.0         # rad，俯仰（下视为正）
CAM_YAW = 0.0           # rad
IMG_W, IMG_H = 1280, 960


def _ground_project(cx_px, y_px):
    """检测框底边中点像素 -> 地面世界坐标 (x_forward, y_lateral)，单位 m。

    针孔模型 + 地面平面假设（z=0）。y 轴朝右为正。
    """
    # 以光心为原点的归一化像平面坐标
    x_n = (cx_px - CX) / FOCAL
    y_n = (y_px - CY) / FOCAL
    # 相机坐标系（x前 y右 z下），地面 z=0：
    # 图像点 (x_n, y_n) 对应地面点深度 depth = CAM_HEIGHT / (sin(pitch) + y_n*cos(pitch))
    import math
    sin_p = math.sin(CAM_PITCH)
    cos_p = math.cos(CAM_PITCH)
    denom = sin_p + y_n * cos_p
    if abs(denom) < 1e-6:
        return None
    depth = CAM_HEIGHT / denom
    x_fwd = depth * cos_p
    y_lat = depth * x_n
    return x_fwd, y_lat


def classify_lateral(y_lat):
    """横向偏移 -> 车道归属类别。"""
    if abs(y_lat) < 1.5:
        return "ahead"      # 本车道前方
    if y_lat < 0:
        return "left"       # 左路
    return "right"          # 右路


class RoadCorridor:
    def __init__(self, mode=0, log_path="/data/road_corridor.log"):
        self.mode = mode
        self.log_path = log_path

    def project(self, det):
        """det = (x1, y1, x2, y2, cls, conf)，返回 (corridor, x_fwd, y_lat)。"""
        x1, y1, x2, y2, cls, conf = det
        cx_px = (x1 + x2) / 2.0
        y_px = y2                      # 底边中点（灯在地面上的位置）
        g = _ground_project(cx_px, y_px)
        if g is None:
            return None
        x_fwd, y_lat = g
        corridor = classify_lateral(y_lat)

        if self.mode >= 1:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{x_fwd:.2f},{y_lat:.2f},{corridor},{cls},{conf:.2f}\n")
        if self.mode >= 2:
            # 控制分支预留：返回 corridor 供上游过滤非 ahead 的灯
            return corridor, x_fwd, y_lat
        return corridor, x_fwd, y_lat
