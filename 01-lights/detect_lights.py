#!/usr/bin/env python3
"""第一项考核：能量机关“待激活 / 已激活”灯效识别与标注工具（与 single_target.cpp 完全同构）。

支持：
- 蓝方 / 红方自动或指定识别（HSV + 通道差 + 3x3 开运算去噪）
- 任意旋转角度、单靶近景示意图与 Gazebo 仿真多靶相机画面
- 紧凑靶标包围盒、灯条质心与清晰状态标签标注

用法示例：
  python3 detect_lights.py target_waiting.png result_waiting.png
  python3 detect_lights.py target_activated.png result_activated.png
  python3 detect_lights.py ../03-04-auto-aim/live_screenshots/task3_raw.png result_sim_gazebo.png --team=blue
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LightBar:
    cx: float
    cy: float
    length: float
    width: float
    dir_x: float
    dir_y: float
    area: float
    box: np.ndarray


@dataclass
class BarPair:
    i: int
    j: int
    mid_x: float
    mid_y: float
    span: float
    axis_x: float
    axis_y: float
    score: float


@dataclass
class TargetResult:
    state: str  # "PENDING" or "ACTIVE"
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]  # x, y, w, h
    bar_centers: list[tuple[float, float]]
    confidence: float


def imread_unicode(path: str) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def build_team_mask(bgr: np.ndarray, hsv: np.ndarray, team: str) -> np.ndarray:
    b16 = bgr[:, :, 0].astype(np.int16)
    r16 = bgr[:, :, 2].astype(np.int16)
    if team == "blue":
        hsv_mask = cv2.inRange(hsv, (92, 85, 85), (138, 255, 255))
        diff_mask = ((b16 - r16) >= 55).astype(np.uint8) * 255
    else:
        m1 = cv2.inRange(hsv, (0, 85, 85), (14, 255, 255))
        m2 = cv2.inRange(hsv, (165, 85, 85), (179, 255, 255))
        hsv_mask = cv2.bitwise_or(m1, m2)
        diff_mask = ((r16 - b16) >= 55).astype(np.uint8) * 255
    mask = cv2.bitwise_and(hsv_mask, diff_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def midpoint_is_unlit(mask: np.ndarray, mx: float, my: float) -> bool:
    h, w = mask.shape[:2]
    ix, iy = int(round(mx)), int(round(my))
    if ix < 1 or iy < 1 or ix >= w - 1 or iy >= h - 1:
        return False
    return int(np.count_nonzero(mask[iy - 1 : iy + 2, ix - 1 : ix + 2])) <= 1


def bbox_from_span(
    cx: float, cy: float, span: float, img_w: int, img_h: int, radius_ratio: float = 1.05
) -> tuple[int, int, int, int]:
    # 物理靶板半径 97.5 mm / 相对灯条中心距 95.0 mm ≈ 1.026，取 1.05 紧凑包围完整圆靶
    half_side = max(14.0, span * radius_ratio)
    rx0 = max(0, int(math.floor(cx - half_side)))
    ry0 = max(0, int(math.floor(cy - half_side)))
    rx1 = min(img_w - 1, int(math.ceil(cx + half_side)))
    ry1 = min(img_h - 1, int(math.ceil(cy + half_side)))
    return rx0, ry0, max(1, rx1 - rx0 + 1), max(1, ry1 - ry0 + 1)


def detect_rune_lights(
    bgr: np.ndarray, team: str = "auto"
) -> tuple[str, np.ndarray, list[LightBar], list[TargetResult]]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if team == "auto":
        bm = build_team_mask(bgr, hsv, "blue")
        rm = build_team_mask(bgr, hsv, "red")
        if int(np.count_nonzero(rm)) > int(np.count_nonzero(bm)):
            team, mask = "red", rm
        else:
            team, mask = "blue", bm
    else:
        mask = build_team_mask(bgr, hsv, team)

    h_img, w_img = bgr.shape[:2]
    max_bar_area = max(4000.0, float(w_img * h_img) * 0.08)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars: list[LightBar] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 40.0 or area > max_bar_area:
            continue
        rect = cv2.minAreaRect(cnt)
        (rx, ry), (rw, rh), _ = rect
        length, width = max(float(rw), float(rh)), min(float(rw), float(rh))
        if width < 2.0 or length < 8.0:
            continue
        aspect = length / width
        if aspect < 1.15 or aspect > 4.8:
            continue
        if area / max(length * width, 1e-3) < 0.45:
            continue
        m = cv2.moments(cnt)
        cx = float(m["m10"] / m["m00"]) if m["m00"] > 1e-6 else float(rx)
        cy = float(m["m01"] / m["m00"]) if m["m00"] > 1e-6 else float(ry)
        box = cv2.boxPoints(rect)
        e0, e1 = box[1] - box[0], box[2] - box[1]
        n0, n1 = float(np.hypot(e0[0], e0[1])), float(np.hypot(e1[0], e1[1]))
        if n0 >= n1:
            dx, dy = float(e0[0]) / max(n0, 1e-6), float(e0[1]) / max(n0, 1e-6)
        else:
            dx, dy = float(e1[0]) / max(n1, 1e-6), float(e1[1]) / max(n1, 1e-6)
        bars.append(LightBar(cx, cy, length, width, dx, dy, area, box))

    cos_collinear = math.cos(math.radians(24.0))
    cos_axis = math.cos(math.radians(24.0))
    pairs: list[BarPair] = []
    for i in range(len(bars)):
        for j in range(i + 1, len(bars)):
            dx = bars[j].cx - bars[i].cx
            dy = bars[j].cy - bars[i].cy
            span = math.hypot(dx, dy)
            if span < 18.0:
                continue
            len_ratio = max(bars[i].length, bars[j].length) / max(
                min(bars[i].length, bars[j].length), 1e-3
            )
            if len_ratio > 1.65:
                continue
            avg_len = 0.5 * (bars[i].length + bars[j].length)
            span_len_ratio = span / max(avg_len, 1e-3)
            if span_len_ratio < 1.30 or span_len_ratio > 3.60:
                continue
            ux, uy = dx / span, dy / span
            dot_ij = abs(bars[i].dir_x * bars[j].dir_x + bars[i].dir_y * bars[j].dir_y)
            dot_i = abs(bars[i].dir_x * ux + bars[i].dir_y * uy)
            dot_j = abs(bars[j].dir_x * ux + bars[j].dir_y * uy)
            if dot_ij < cos_axis or dot_i < cos_collinear or dot_j < cos_collinear:
                continue
            mx, my = 0.5 * (bars[i].cx + bars[j].cx), 0.5 * (bars[i].cy + bars[j].cy)
            if not midpoint_is_unlit(mask, mx, my):
                continue
            score = (
                (1.0 - dot_i)
                + (1.0 - dot_j)
                + (1.0 - dot_ij)
                + 0.25 * abs(span_len_ratio - 2.317)
                + 0.30 * (len_ratio - 1.0)
            )
            pairs.append(BarPair(i, j, mx, my, span, ux, uy, score))
    pairs.sort(key=lambda p: p.score)

    sin_ortho = math.sin(math.radians(22.0))
    crosses: list[tuple[float, int, int]] = []
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            pa, pb = pairs[a], pairs[b]
            if len({pa.i, pa.j, pb.i, pb.j}) < 4:
                continue
            avg_span = 0.5 * (pa.span + pb.span)
            center_dist = math.hypot(pa.mid_x - pb.mid_x, pa.mid_y - pb.mid_y)
            if center_dist > 0.28 * avg_span:
                continue
            ortho_dot = abs(pa.axis_x * pb.axis_x + pa.axis_y * pb.axis_y)
            if ortho_dot > sin_ortho:
                continue
            span_ratio = max(pa.span, pb.span) / max(min(pa.span, pb.span), 1e-3)
            if span_ratio > 1.35:
                continue
            cost = (
                pa.score
                + pb.score
                + 2.0 * (center_dist / max(avg_span, 1e-3))
                + 1.5 * ortho_dot
                + 0.8 * (span_ratio - 1.0)
            )
            crosses.append((cost, a, b))
    crosses.sort(key=lambda x: x[0])

    used: set[int] = set()
    targets: list[TargetResult] = []
    for cost, a, b in crosses:
        pa, pb = pairs[a], pairs[b]
        idxs = [pa.i, pa.j, pb.i, pb.j]
        if any(i in used for i in idxs):
            continue
        used.update(idxs)
        cx = sum(bars[i].cx for i in idxs) / 4.0
        cy = sum(bars[i].cy for i in idxs) / 4.0
        conf = max(0.05, min(0.99, math.exp(-0.45 * cost)))
        targets.append(
            TargetResult(
                state="PENDING",
                center=(cx, cy),
                bbox=bbox_from_span(cx, cy, 0.5 * (pa.span + pb.span), w_img, h_img),
                bar_centers=[(bars[i].cx, bars[i].cy) for i in idxs],
                confidence=conf,
            )
        )

    for p in pairs:
        if p.i in used or p.j in used:
            continue
        used.update([p.i, p.j])
        conf = max(0.05, min(0.99, math.exp(-0.55 * p.score)))
        targets.append(
            TargetResult(
                state="ACTIVE",
                center=(p.mid_x, p.mid_y),
                bbox=bbox_from_span(p.mid_x, p.mid_y, p.span, w_img, h_img),
                bar_centers=[(bars[p.i].cx, bars[p.i].cy), (bars[p.j].cx, bars[p.j].cy)],
                confidence=conf,
            )
        )

    return team, mask, bars, targets


def annotate_targets(bgr: np.ndarray, targets: list[TargetResult]) -> np.ndarray:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    min_dim = min(w, h)
    scale = max(0.45, min(1.30, min_dim / 650.0))
    box_thick = 2 if min_dim < 360 else max(2, int(round(2.0 * scale)))
    txt_thick = 1 if min_dim < 360 else box_thick

    if not targets:
        cv2.putText(
            vis, "OFF (Unselected)", (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX, scale, (120, 120, 120), txt_thick, cv2.LINE_AA
        )
        return vis

    for t in targets:
        is_pending = t.state == "PENDING"
        color = (0, 210, 40) if is_pending else (0, 165, 255)
        x, y, bw, bh = t.bbox
        cv2.rectangle(vis, (x, y), (x + bw - 1, y + bh - 1), color, box_thick)
        cv2.circle(vis, (int(round(t.center[0])), int(round(t.center[1]))), max(3, box_thick * 2), color, -1)
        for bx, by in t.bar_centers:
            cv2.circle(vis, (int(round(bx)), int(round(by))), max(3, box_thick + 1), (255, 255, 0), -1)

        label = f"PENDING ({t.confidence:.2f})" if is_pending else f"ACTIVE ({t.confidence:.2f})"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.78, txt_thick)
        tx = max(4, min(x + 2, max(4, w - tw - 8)))
        ty = (y - 6) if (y - th - 10 >= 0) else min(h - 8, y + th + 10)
        cv2.rectangle(vis, (tx - 4, ty - th - 4), (tx + tw + 4, ty + base + 2), color, -1)
        cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.78, (15, 15, 15), txt_thick, cv2.LINE_AA)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="ROBOMINI 2027 第一项能量机关灯效识别与标注")
    parser.add_argument("input", nargs="?", default="target_waiting.png", help="输入图像路径")
    parser.add_argument("output", nargs="?", default="single_result.png", help="标注输出路径")
    parser.add_argument("--team", choices=["auto", "blue", "red"], default="auto", help="阵营颜色")
    parser.add_argument("--mask", default="", help="可选：保存二值掩膜路径")
    args = parser.parse_args()

    img = imread_unicode(args.input)
    if img is None:
        print(f"Error: Could not open image: {args.input}", file=sys.stderr)
        return 1

    team, mask, bars, targets = detect_rune_lights(img, team=args.team)
    vis = annotate_targets(img, targets)
    if args.mask:
        imwrite_unicode(args.mask, mask)
    if not imwrite_unicode(args.output, vis):
        print(f"Error: Failed to write output: {args.output}", file=sys.stderr)
        return 1

    print(f"Image: {args.input} ({img.shape[1]}x{img.shape[0]}) | Team: {team} | Bars: {len(bars)} | Targets: {len(targets)}")
    for idx, t in enumerate(targets, 1):
        print(f"  [{idx}] {t.state} (bars={len(t.bar_centers)}, conf={t.confidence:.2f}) center=({t.center[0]:.1f}, {t.center[1]:.1f}) bbox={t.bbox}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
