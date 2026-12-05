"""能量机关灯条检测、状态分类（待激活 / 已激活）与可视化标注模块。

依据官方模型 ``assets/models/energy_rune/model.sdf`` 与赛规 5.5.4：
- 每个靶面内含 4 条灯条（2 条径向 + 2 条切向），中心距靶心均为 47.5 mm，
  每条尺寸 41 mm × 20 mm，长轴均指向靶心，构成对称十字结构。
- 待激活（pending）：4 条灯条全亮（两组共线正交对）。
- 已激活（active）：仅 2 条切向灯条亮（单组共线对）。
- 未激活（off）：4 条全灭。

本模块利用共线指向性、间距/长度比、中点暗区校验与正交十字几何分组，
可可靠过滤场地地面蓝/红标线与红色发射架底座等背景干扰。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

from .config import DetectorConfig

try:
    import cv2
    import numpy as np
except ImportError:  # 允许在无 OpenCV 的离线单测环境中导入数据结构
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


@dataclass
class LightBar:
    """单个候选灯条的图像几何描述。"""

    cx: float
    cy: float
    length: float
    width: float
    dir_x: float          # 长轴单位方向向量（x 分量）
    dir_y: float          # 长轴单位方向向量（y 分量）
    area: float
    box_pts: tuple[tuple[float, float], ...] = ()


@dataclass
class BarPair:
    """一对共线对称灯条（可能组成已激活靶，或组成待激活靶的一组轴）。"""

    i: int
    j: int
    mid_x: float
    mid_y: float
    span: float           # 两灯条中心距（px）
    axis_x: float         # 从 bar[i] 指向 bar[j] 的单位向量
    axis_y: float
    avg_length: float
    score: float          # 越小越好


@dataclass
class TargetDetection:
    """单个识别出的能量机关靶标（待激活或已激活）。"""

    state: str            # "pending" 或 "active"
    center_px: tuple[float, float]
    # 对 pending 靶：按图像 atan2(v - vc, u - uc) 升序排列的 4 个灯条中心点，
    # 对应右手系模型点 [(+r,0,0), (0,+r,0), (-r,0,0), (0,-r,0)]（相差平面内旋转）。
    # 对 active 靶：2 个切向灯条中心点。
    bar_centers_px: list[tuple[float, float]]
    bbox_xyxy: tuple[int, int, int, int]
    span_px: float        # 相对灯条中心距均值（px），对应物理 95 mm
    confidence: float
    bars: list[LightBar] = field(default_factory=list)


class RuneDetector:
    """能量机关视觉检测器（兼容蓝方与红方）。"""

    def __init__(self, cfg: Optional[DetectorConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else DetectorConfig()

    def build_color_mask(self, bgr) -> "np.ndarray":
        """根据队色构建发光灯条二值掩膜（HSV + 通道差联合过滤）。"""
        if cv2 is None or np is None:
            raise RuntimeError("RuneDetector 需要安装 opencv-python 与 numpy")

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        b_ch = bgr[:, :, 0].astype(np.int16)
        r_ch = bgr[:, :, 2].astype(np.int16)

        if self.cfg.team == "blue":
            hsv_mask = cv2.inRange(
                hsv,
                (self.cfg.blue_h_min, self.cfg.blue_s_min, self.cfg.blue_v_min),
                (self.cfg.blue_h_max, 255, 255),
            )
            diff_mask = ((b_ch - r_ch) >= self.cfg.blue_diff_min).astype(np.uint8) * 255
        elif self.cfg.team == "red":
            m1 = cv2.inRange(
                hsv,
                (0, self.cfg.red_s_min, self.cfg.red_v_min),
                (self.cfg.red_h1_max, 255, 255),
            )
            m2 = cv2.inRange(
                hsv,
                (self.cfg.red_h2_min, self.cfg.red_s_min, self.cfg.red_v_min),
                (179, 255, 255),
            )
            hsv_mask = cv2.bitwise_or(m1, m2)
            diff_mask = ((r_ch - b_ch) >= self.cfg.red_diff_min).astype(np.uint8) * 255
        else:
            raise ValueError(f"team 必须为 'blue' 或 'red'，收到 {self.cfg.team!r}")

        mask = cv2.bitwise_and(hsv_mask, diff_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask

    def extract_light_bars(self, mask) -> list[LightBar]:
        """从掩膜中提取符合灯条几何形状的候选区域。"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars: list[LightBar] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.cfg.bar_min_area or area > self.cfg.bar_max_area:
                continue

            rect = cv2.minAreaRect(cnt)
            (rx, ry), (rw, rh), _ = rect
            length = max(float(rw), float(rh))
            width = min(float(rw), float(rh))
            if width < 2.0 or length < self.cfg.bar_min_length or length > self.cfg.bar_max_length:
                continue

            aspect = length / width
            if aspect < self.cfg.bar_min_aspect or aspect > self.cfg.bar_max_aspect:
                continue

            rect_area = max(length * width, 1e-3)
            if area / rect_area < self.cfg.bar_min_fill_ratio:
                continue

            # 用轮廓一阶矩求亚像素质心，比外接矩形中心更抗离散化抖动
            m = cv2.moments(cnt)
            if m["m00"] > 1e-6:
                cx = float(m["m10"] / m["m00"])
                cy = float(m["m01"] / m["m00"])
            else:
                cx, cy = float(rx), float(ry)

            # 直接从 boxPoints 较长边求长轴方向，完全避免不同版本 OpenCV minAreaRect 角度定义差异
            box = cv2.boxPoints(rect)
            e0 = box[1] - box[0]
            e1 = box[2] - box[1]
            n0 = float(math.hypot(e0[0], e0[1]))
            n1 = float(math.hypot(e1[0], e1[1]))
            if n0 >= n1:
                dx, dy = float(e0[0]) / max(n0, 1e-6), float(e0[1]) / max(n0, 1e-6)
            else:
                dx, dy = float(e1[0]) / max(n1, 1e-6), float(e1[1]) / max(n1, 1e-6)

            box_tuple = tuple((float(p[0]), float(p[1])) for p in box)
            bars.append(
                LightBar(
                    cx=cx,
                    cy=cy,
                    length=length,
                    width=width,
                    dir_x=dx,
                    dir_y=dy,
                    area=area,
                    box_pts=box_tuple,
                )
            )
        return bars

    def _midpoint_is_unlit(self, mask, mx: float, my: float) -> bool:
        """确认两灯条中点区域在掩膜中未点亮，防止将连续蓝/红地面标线误配对。"""
        h, w = mask.shape[:2]
        ix = int(round(mx))
        iy = int(round(my))
        if ix < 1 or iy < 1 or ix >= w - 1 or iy >= h - 1:
            return False
        patch = mask[iy - 1 : iy + 2, ix - 1 : ix + 2]
        return int(np.count_nonzero(patch)) <= 1

    def find_collinear_pairs(self, bars: list[LightBar], mask) -> list[BarPair]:
        """配对所有共线且长轴相互指向的对称灯条对。"""
        pairs: list[BarPair] = []
        cos_collinear = math.cos(math.radians(self.cfg.pair_collinear_max_deg))
        cos_axis = math.cos(math.radians(self.cfg.pair_axis_align_max_deg))

        n = len(bars)
        for i in range(n):
            bi = bars[i]
            for j in range(i + 1, n):
                bj = bars[j]
                dx = bj.cx - bi.cx
                dy = bj.cy - bi.cy
                span = math.hypot(dx, dy)
                if span < self.cfg.pair_min_dist_px or span > self.cfg.pair_max_dist_px:
                    continue

                len_ratio = max(bi.length, bj.length) / max(min(bi.length, bj.length), 1e-3)
                if len_ratio > self.cfg.pair_len_ratio_max:
                    continue

                avg_len = 0.5 * (bi.length + bj.length)
                # 理论值：2 * 0.0475 / 0.041 = 2.317
                span_len_ratio = span / max(avg_len, 1e-3)
                if span_len_ratio < 1.30 or span_len_ratio > 3.60:
                    continue

                ux = dx / span
                uy = dy / span
                dot_ij = abs(bi.dir_x * bj.dir_x + bi.dir_y * bj.dir_y)
                dot_i = abs(bi.dir_x * ux + bi.dir_y * uy)
                dot_j = abs(bj.dir_x * ux + bj.dir_y * uy)
                if dot_ij < cos_axis or dot_i < cos_collinear or dot_j < cos_collinear:
                    continue

                mx = 0.5 * (bi.cx + bj.cx)
                my = 0.5 * (bi.cy + bj.cy)
                if not self._midpoint_is_unlit(mask, mx, my):
                    continue

                # 几何匹配代价（越小越标准）
                score = (
                    (1.0 - dot_i)
                    + (1.0 - dot_j)
                    + (1.0 - dot_ij)
                    + 0.25 * abs(span_len_ratio - 2.317)
                    + 0.30 * (len_ratio - 1.0)
                )
                pairs.append(
                    BarPair(
                        i=i,
                        j=j,
                        mid_x=mx,
                        mid_y=my,
                        span=span,
                        axis_x=ux,
                        axis_y=uy,
                        avg_length=avg_len,
                        score=score,
                    )
                )
        pairs.sort(key=lambda p: p.score)
        return pairs

    @staticmethod
    def _order_cross_points(pts: list[tuple[float, float]]) -> tuple[tuple[float, float], list[tuple[float, float]]]:
        """将十字 4 个灯条中心按图像系 atan2(v-vc, u-uc) 升序排列，保证右手系手性一致。"""
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        return (cx, cy), ordered

    @staticmethod
    def _bbox_from_bars(bars: list[LightBar], pad_ratio: float = 0.35) -> tuple[int, int, int, int]:
        xs: list[float] = []
        ys: list[float] = []
        for b in bars:
            if b.box_pts:
                for px, py in b.box_pts:
                    xs.append(px)
                    ys.append(py)
            else:
                xs.extend([b.cx - b.length * 0.5, b.cx + b.length * 0.5])
                ys.extend([b.cy - b.length * 0.5, b.cy + b.length * 0.5])
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        w = max(x1 - x0, 10.0)
        h = max(y1 - y0, 10.0)
        pad = pad_ratio * max(w, h)
        return (int(round(x0 - pad)), int(round(y0 - pad)), int(round(x1 + pad)), int(round(y1 + pad)))

    def detect(self, bgr) -> tuple[list[TargetDetection], list[LightBar]]:
        """检测图像中的全部待激活（pending）与已激活（active）靶标。

        :return: ``(detections, light_bars)``，其中 ``detections`` 按
                 pending 优先、置信度降序排列。
        """
        mask = self.build_color_mask(bgr)
        bars = self.extract_light_bars(mask)
        pairs = self.find_collinear_pairs(bars, mask)

        # 1) 组合正交灯条对 -> 待激活靶（4 灯全亮十字）
        sin_ortho = math.sin(math.radians(self.cfg.cross_ortho_tol_deg))
        cross_candidates: list[tuple[float, BarPair, BarPair]] = []
        m = len(pairs)
        for a in range(m):
            pa = pairs[a]
            for b in range(a + 1, m):
                pb = pairs[b]
                if len({pa.i, pa.j, pb.i, pb.j}) < 4:
                    continue
                avg_span = 0.5 * (pa.span + pb.span)
                center_dist = math.hypot(pa.mid_x - pb.mid_x, pa.mid_y - pb.mid_y)
                if center_dist > self.cfg.cross_center_max_ratio * avg_span:
                    continue
                ortho_dot = abs(pa.axis_x * pb.axis_x + pa.axis_y * pb.axis_y)
                if ortho_dot > sin_ortho:
                    continue
                span_ratio = max(pa.span, pb.span) / max(min(pa.span, pb.span), 1e-3)
                if span_ratio > self.cfg.cross_span_ratio_max:
                    continue

                cost = (
                    pa.score
                    + pb.score
                    + 2.0 * (center_dist / max(avg_span, 1e-3))
                    + 1.5 * ortho_dot
                    + 0.8 * (span_ratio - 1.0)
                )
                cross_candidates.append((cost, pa, pb))

        cross_candidates.sort(key=lambda item: item[0])

        used_bars: set[int] = set()
        detections: list[TargetDetection] = []

        for cost, pa, pb in cross_candidates:
            idxs = (pa.i, pa.j, pb.i, pb.j)
            if any(idx in used_bars for idx in idxs):
                continue
            used_bars.update(idxs)
            four_bars = [bars[idx] for idx in idxs]
            center_px, ordered_pts = self._order_cross_points([(b.cx, b.cy) for b in four_bars])
            conf = max(0.05, min(0.99, math.exp(-0.45 * cost)))
            detections.append(
                TargetDetection(
                    state="pending",
                    center_px=center_px,
                    bar_centers_px=ordered_pts,
                    bbox_xyxy=self._bbox_from_bars(four_bars, pad_ratio=0.32),
                    span_px=0.5 * (pa.span + pb.span),
                    confidence=conf,
                    bars=four_bars,
                )
            )

        # 2) 剩余独立共线灯条对 -> 已激活靶（仅 2 条切向灯亮）
        for p in pairs:
            if p.i in used_bars or p.j in used_bars:
                continue
            used_bars.add(p.i)
            used_bars.add(p.j)
            two_bars = [bars[p.i], bars[p.j]]
            conf = max(0.05, min(0.99, math.exp(-0.55 * p.score)))
            detections.append(
                TargetDetection(
                    state="active",
                    center_px=(p.mid_x, p.mid_y),
                    bar_centers_px=[(bars[p.i].cx, bars[p.i].cy), (bars[p.j].cx, bars[p.j].cy)],
                    bbox_xyxy=self._bbox_from_bars(two_bars, pad_ratio=0.38),
                    span_px=p.span,
                    confidence=conf,
                    bars=two_bars,
                )
            )

        detections.sort(key=lambda d: (0 if d.state == "pending" else 1, -d.confidence))
        return detections, bars

    @staticmethod
    def draw_annotations(
        bgr,
        detections: list[TargetDetection],
        pose_info: Optional[dict] = None,
        predicted_px: Optional[tuple[float, float]] = None,
        wheel_center_px: Optional[tuple[float, float]] = None,
        hud_lines: Optional[list[str]] = None,
    ):
        """在图像上绘制检测框、状态标签、特征点、预测瞄准点与第3/4项遥测 HUD。"""
        if cv2 is None:
            raise RuntimeError("draw_annotations 需要安装 opencv-python")

        vis = bgr.copy()
        h, w = vis.shape[:2]

        # 画面中心准星（相机光轴）
        cv2.line(vis, (w // 2 - 14, h // 2), (w // 2 + 14, h // 2), (200, 200, 200), 1)
        cv2.line(vis, (w // 2, h // 2 - 14), (w // 2, h // 2 + 14), (200, 200, 200), 1)

        if wheel_center_px is not None:
            wx, wy = int(round(wheel_center_px[0])), int(round(wheel_center_px[1]))
            if 0 <= wx < w and 0 <= wy < h:
                cv2.drawMarker(vis, (wx, wy), (0, 255, 255), cv2.MARKER_DIAMOND, 14, 2)
                cv2.putText(vis, "HUB", (wx + 8, wy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        for det in detections:
            x0, y0, x1, y1 = det.bbox_xyxy
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w - 1, x1), min(h - 1, y1)
            is_pending = det.state == "pending"
            color = (0, 255, 0) if is_pending else (0, 180, 255)
            label = f"PENDING ({det.confidence:.2f})" if is_pending else f"ACTIVE ({det.confidence:.2f})"

            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
            cv2.putText(
                vis,
                label,
                (x0, max(18, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

            cx, cy = int(round(det.center_px[0])), int(round(det.center_px[1]))
            cv2.circle(vis, (cx, cy), 4, color, -1)
            for idx, (px, py) in enumerate(det.bar_centers_px):
                ipx, ipy = int(round(px)), int(round(py))
                cv2.circle(vis, (ipx, ipy), 3, (255, 255, 0) if is_pending else (255, 160, 0), -1)
                if is_pending:
                    cv2.putText(vis, str(idx), (ipx + 4, ipy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        if predicted_px is not None:
            px, py = int(round(predicted_px[0])), int(round(predicted_px[1]))
            if 0 <= px < w and 0 <= py < h:
                cv2.drawMarker(vis, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(vis, "AIM", (px + 10, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)

        # 绘制位姿三维坐标轴（若有 PnP 结果与内参）
        if pose_info is not None and "axes_2d" in pose_info:
            axes = pose_info["axes_2d"]
            origin = (int(round(axes["o"][0])), int(round(axes["o"][1])))
            for key, col in (("x", (0, 0, 255)), ("y", (0, 255, 0)), ("z", (255, 120, 0))):
                pt = (int(round(axes[key][0])), int(round(axes[key][1])))
                cv2.line(vis, origin, pt, col, 2, cv2.LINE_AA)

        # 左上角半透明遥测 HUD（展示第3项位姿与转角、第4项预测与火控状态）
        if hud_lines:
            box_h = 16 + 22 * len(hud_lines)
            box_w = min(w - 20, 660)
            overlay = vis.copy()
            cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 24, 30), -1)
            cv2.addWeighted(overlay, 0.65, vis, 0.35, 0.0, vis)
            for idx, line in enumerate(hud_lines):
                cv2.putText(
                    vis,
                    line,
                    (18, 32 + idx * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (235, 245, 255),
                    1,
                    cv2.LINE_AA,
                )

        return vis
