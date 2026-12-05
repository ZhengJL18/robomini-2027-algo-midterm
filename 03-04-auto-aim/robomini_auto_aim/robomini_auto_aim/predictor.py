"""算法考核第 4 项核心：四阶段能量机关圆周建模、状态辨识、正弦预测与火控决策。

设计原则（严格遵守实车/仿真算法边界）：
- 仅使用视觉检测 + PnP 位姿 + ``/gimbal_to_vision`` 反馈，**绝不订阅** ``/rune/state`` 等裁判真值；
- 兼容蓝方（顺时针）与红方（逆时针），自动识别旋转方向；
- 自动在线标定能量机关平面深度 ``y_plane`` 与旋转轴心 ``C = (cx, y_plane, cz)``（固定已知半径 R = 0.350 m）；
- 利用五靶 72°（2π/5）旋转对称性做扇区解包裹，在待激活靶切换瞬间依然保持轮盘相位与角速度序列连续，
  大能量机关正弦参数辨识不中断；
- 自动区分静止（fixed / random_fixed）、匀速（small）与变速正弦（big）模式，
  并在切换阶段时通过近期残差检测自动截断过期历史、快速重拟合；
- 联合弹丸飞行时间迭代与中心差分，输出带前馈角速度/角加速度的 ``VisionToGimbal`` 控制量。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional, Sequence

from . import config
from .pose_solver import (
    CameraIntrinsics,
    R_PITCH_FROM_CAM,
    Vec3,
    _solve_linear_system,
    cam_to_base,
    clamp,
    mat_mul,
    mat_vec,
    r_base_from_pitch,
    solve_aim_angles_in_base,
    vec_add,
    vec_norm,
    vec_scale,
    wrap_pi,
)


SECTOR_ANGLE: float = 2.0 * math.pi / config.TARGET_COUNT  # 72 deg = 1.256637 rad


def wrap_sector(angle: float, sector: float = SECTOR_ANGLE) -> float:
    """将角度折叠至 (-sector/2, +sector/2]，用于在五靶切换时保持轮盘相位连续。"""
    return math.atan2(math.sin(angle * (2.0 * math.pi / sector)),
                      math.cos(angle * (2.0 * math.pi / sector))) * (sector / (2.0 * math.pi))


@dataclass
class AimCommand:
    """单帧预测与火控输出（直接映射为 VisionToGimbal 消息）。"""

    mode: int                    # 0=不控制, 1=跟踪不开火, 2=跟踪并开火
    yaw: float
    yaw_vel: float
    yaw_acc: float
    pitch: float
    pitch_vel: float
    pitch_acc: float

    # 调试/遥测状态
    motion_mode: str             # "searching" / "static" / "moving_linear" / "moving_quad" / "small" / "big"
    wheel_center_base: Optional[Vec3]
    predicted_target_base: Optional[Vec3]
    flight_time: float
    total_lead_time: float
    est_speed_rad_s: float
    big_a: Optional[float]
    big_omega: Optional[float]
    big_phi: Optional[float]
    yaw_err: float
    pitch_err: float
    fire_reason: str


@dataclass
class _BigSinParams:
    t_ref: float
    c0: float
    a: float
    omega: float
    phi: float
    rmse: float


class RunePredictor:
    """四阶段能量机关运动追踪、参数辨识与弹道前馈火控器（纯 Python 实现）。"""

    def __init__(self, cfg: Optional[config.AimConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else config.AimConfig()
        self.reset()

    def reset(self) -> None:
        """清空全部历史状态（用于 /sim/reset 或重新开始）。"""
        self._y_samples: deque[float] = deque(maxlen=80)
        self._y_plane: Optional[float] = None

        # 36 个 10° 角度分桶（用于均匀拟合能量机关圆心）+ 原始弧点
        self._raw_circle_pts: list[tuple[float, float]] = []
        self._bucket_sums: dict[int, list[float]] = {}  # bucket -> [sum_x, sum_z, count]
        self._wheel_center_xz: Optional[tuple[float, float]] = None
        self._wheel_radius: float = config.TARGET_RADIUS
        self._wheel_center_rms: float = 1e9

        # 连续轮盘相位序列（t_img, unwrapped_alpha_wheel）
        self._phase_history: deque[tuple[float, float]] = deque(maxlen=320)
        self._last_pending_alpha: Optional[float] = None
        self._last_pending_t: Optional[float] = None
        self._last_pending_pos: Optional[Vec3] = None
        self._prev_pending_pos_vel: deque[tuple[float, Vec3]] = deque(maxlen=15)

        self._spin_sign: float = -1.0  # 自动识别：蓝方为 -1（顺时针），红方为 +1（逆时针）
        self._spin_sign_locked: bool = False
        self._motion_mode: str = "static"
        self._big_params: Optional[_BigSinParams] = None
        self._const_speed: float = 0.0
        self._last_big_fit_t: float = -1e9
        self._static_streak_start: Optional[float] = None

        # 目标追踪与火控状态
        self._pending_streak: int = 0
        self._track_start_t: Optional[float] = None
        self._last_seen_t: Optional[float] = None
        self._last_fire_t: float = -1e9
        self._last_aim_angles: tuple[float, float] = (config.SEARCH_YAW, config.SEARCH_PITCH)

    @property
    def wheel_center_base(self) -> Optional[Vec3]:
        if self._wheel_center_xz is None or self._y_plane is None:
            return None
        return (self._wheel_center_xz[0], self._y_plane, self._wheel_center_xz[1])

    # ------------------------------------------------------------------
    # 1. 射线-靶面求交（显著抑制单帧 4 灯条 PnP 深度噪声）
    # ------------------------------------------------------------------

    @staticmethod
    def intersect_pixel_with_y_plane(
        pixel_uv: tuple[float, float],
        intr: CameraIntrinsics,
        yaw: float,
        pitch: float,
        y_plane: float,
    ) -> Optional[Vec3]:
        """将像素中心射线与靶面平面 y = y_plane 求交，返回发射架局部 base_link 坐标。"""
        xn = (pixel_uv[0] - intr.cx) / intr.fx
        yn = (pixel_uv[1] - intr.cy) / intr.fy
        ray_cam = (xn, yn, 1.0)
        r_base_cam = mat_mul(r_base_from_pitch(yaw, pitch), R_PITCH_FROM_CAM)
        ray_base = mat_vec(r_base_cam, ray_cam)
        if abs(ray_base[1]) < 1e-4:
            return None
        cam_origin_base = cam_to_base((0.0, 0.0, 0.0), yaw, pitch)
        s = (y_plane - cam_origin_base[1]) / ray_base[1]
        if s <= 0.2 or s > 10.0:
            return None
        return vec_add(cam_origin_base, vec_scale(ray_base, s))

    def _update_y_plane(self, y_meas: float) -> float:
        if 0.4 < y_meas < 6.0:
            self._y_samples.append(y_meas)
            ordered = sorted(self._y_samples)
            self._y_plane = ordered[len(ordered) // 2]
        return self._y_plane if self._y_plane is not None else y_meas

    # ------------------------------------------------------------------
    # 2. 在线固定半径（R = 0.350 m）圆心拟合
    # ------------------------------------------------------------------

    def _add_circle_point(self, x: float, z: float) -> None:
        if self._wheel_center_xz is not None:
            cx, cz = self._wheel_center_xz
            r_err = abs(math.hypot(x - cx, z - cz) - self._wheel_radius)
            if r_err > 0.06:
                # 明显离群点不污染已锁定的圆心
                return
            ang = math.atan2(z - cz, x - cx)
            bucket = int(math.floor((ang + math.pi) / (2.0 * math.pi) * 36.0)) % 36
            entry = self._bucket_sums.get(bucket)
            if entry is None:
                self._bucket_sums[bucket] = [x, z, 1.0]
            elif entry[2] < 40.0:
                entry[0] += x
                entry[1] += z
                entry[2] += 1.0
            else:
                # 指数滑动维持新鲜度
                entry[0] = entry[0] * 0.95 + x * (entry[2] * 0.05)
                entry[1] = entry[1] * 0.95 + z * (entry[2] * 0.05)
        else:
            if not self._raw_circle_pts or all(
                math.hypot(x - px, z - pz) > 0.012 for px, pz in self._raw_circle_pts[-8:]
            ):
                self._raw_circle_pts.append((x, z))
                if len(self._raw_circle_pts) > 120:
                    self._raw_circle_pts.pop(0)

    def _fit_circle_fixed_radius(self, pts: Sequence[tuple[float, float]]) -> Optional[tuple[float, float, float, float]]:
        """给定平面点集，拟合能量机关轮盘圆心与有效半径 ``(cx, cz, radius, rms)``。

        两路径自适应：
        - 宽跨度点集（多靶或大弧，最大弦高 >= 0.045 m）：采用 3x3 线性 Kåsa 最小二乘直接求 (cx, cz, r_est)，
          无镜像歧义且天然支持 180°/360° 完整圆周，再用 Gauss-Newton 精化；
        - 短弧点集（冷启动前 0.3 s，0.0045 <= 弦高 < 0.045 m）：以已知 R = 0.350 m 构造弦双解初值并精化。
        """
        n = len(pts)
        if n < 3:
            return None

        r_nom = config.TARGET_RADIUS
        max_d = -1.0
        p1 = pts[0]
        p2 = pts[1]
        for i in range(n):
            xi, zi = pts[i]
            for j in range(i + 1, n):
                d = math.hypot(pts[j][0] - xi, pts[j][1] - zi)
                if d > max_d:
                    max_d = d
                    p1 = (xi, zi)
                    p2 = pts[j]

        if max_d < 0.075:
            return None

        ux = (p2[0] - p1[0]) / max_d
        uz = (p2[1] - p1[1]) / max_d
        px, pz = -uz, ux

        max_sagitta = 0.0
        for x, z in pts:
            d1 = math.hypot(x - p1[0], z - p1[1])
            d2 = math.hypot(x - p2[0], z - p2[1])
            if min(d1, d2) < 0.045:
                continue
            perp = abs((x - p1[0]) * px + (z - p1[1]) * pz)
            if perp > max_sagitta:
                max_sagitta = perp

        def rms_of(cx_v: float, cz_v: float, r_v: float) -> float:
            s = 0.0
            for x, z in pts:
                e = math.hypot(x - cx_v, z - cz_v) - r_v
                s += e * e
            return math.sqrt(s / n)

        cx = cz = 0.0
        r_fit = r_nom

        if max_sagitta >= 0.045:
            # 路径 A：Kåsa 线性圆拟合 [2x, 2z, 1] · [cx, cz, c] = x^2 + z^2（无直径奇异、无镜像歧义）
            ata = [[0.0] * 3 for _ in range(3)]
            atb = [0.0] * 3
            for x, z in pts:
                row = (2.0 * x, 2.0 * z, 1.0)
                rhs = x * x + z * z
                for a in range(3):
                    atb[a] += row[a] * rhs
                    for b in range(3):
                        ata[a][b] += row[a] * row[b]
            sol = _solve_linear_system(ata, atb)
            if sol is None:
                return None
            cx, cz, c_term = sol
            r_sq = c_term + cx * cx + cz * cz
            if r_sq <= 0.0:
                return None
            r_est = math.sqrt(r_sq)
            if not (0.29 <= r_est <= 0.41):
                return None
            r_fit = clamp(r_est, 0.31, 0.39)
        else:
            # 路径 B：短弧冷启动（0.075 <= 弦长 <= 0.56 m 且弦高 >= 0.0045 m）
            if max_d > 0.56 or max_sagitta < 0.0045:
                return None
            mx = 0.5 * (p1[0] + p2[0])
            mz = 0.5 * (p1[1] + p2[1])
            h = math.sqrt(max(0.0, r_nom * r_nom - 0.25 * max_d * max_d))
            cands = [(mx + h * px, mz + h * pz), (mx - h * px, mz - h * pz)]
            scored = sorted(((rms_of(c[0], c[1], r_nom), c[0], c[1]) for c in cands), key=lambda t: t[0])
            best_rms, cx, cz = scored[0]
            second_rms = scored[1][0]
            if best_rms > 0.018 or second_rms < best_rms * 1.8 + 0.003:
                return None
            r_fit = r_nom

        # Gauss-Newton 精化圆心
        for _ in range(10):
            h00 = h01 = h11 = 0.0
            g0 = g1 = 0.0
            for x, z in pts:
                dx = cx - x
                dz = cz - z
                dist = math.hypot(dx, dz)
                if dist < 1e-6:
                    continue
                res = dist - r_fit
                jx = dx / dist
                jz = dz / dist
                h00 += jx * jx
                h01 += jx * jz
                h11 += jz * jz
                g0 -= jx * res
                g1 -= jz * res
            det = h00 * h11 - h01 * h01
            if abs(det) < 1e-9:
                break
            step_x = (h11 * g0 - h01 * g1) / det
            step_z = (-h01 * g0 + h00 * g1) / det
            cx += step_x
            cz += step_z
            if math.hypot(step_x, step_z) < 1e-6:
                break

        final_rms = rms_of(cx, cz, r_fit)
        if final_rms > 0.022:
            return None
        return (cx, cz, r_fit, final_rms)

    def _update_wheel_center(self) -> None:
        if self._wheel_center_xz is None:
            res = self._fit_circle_fixed_radius(self._raw_circle_pts)
            if res is not None:
                cx, cz, r_fit, rms = res
                self._wheel_center_xz = (cx, cz)
                self._wheel_radius = r_fit
                self._wheel_center_rms = rms
                # 将已有原始点导入角度分桶
                for x, z in self._raw_circle_pts:
                    self._add_circle_point(x, z)
        elif len(self._bucket_sums) >= 4:
            pts = [(v[0] / v[2], v[1] / v[2]) for v in self._bucket_sums.values()]
            res = self._fit_circle_fixed_radius(pts)
            if res is not None and res[3] <= 0.018:
                cx, cz, r_fit, rms = res
                ox, oz = self._wheel_center_xz
                self._wheel_center_xz = (0.85 * ox + 0.15 * cx, 0.85 * oz + 0.15 * cz)
                self._wheel_radius = 0.85 * self._wheel_radius + 0.15 * r_fit
                self._wheel_center_rms = rms

    # ------------------------------------------------------------------
    # 3. 连续轮盘相位跟踪与四阶段正弦参数辨识
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_linear_window(samples: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
        """线性最小二乘 y(t) = c0 + slope * (t - t0)，返回 (c0, slope, rmse)。"""
        n = len(samples)
        if n < 2:
            return (samples[0][1] if n == 1 else 0.0, 0.0, 0.0)
        t0 = samples[0][0]
        sx = sy = sxx = sxy = 0.0
        for t, y in samples:
            dt = t - t0
            sx += dt
            sy += y
            sxx += dt * dt
            sxy += dt * y
        denom = n * sxx - sx * sx
        if abs(denom) < 1e-12:
            return (sy / n, 0.0, 0.0)
        slope = (n * sxy - sx * sy) / denom
        c0 = (sy - slope * sx) / n
        err_sq = 0.0
        for t, y in samples:
            e = (c0 + slope * (t - t0)) - y
            err_sq += e * e
        return (c0, slope, math.sqrt(err_sq / n))

    @staticmethod
    def _fit_quadratic_window(samples: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
        """局部二次拟合 y(t) = c0 + v*(t - t_end) + 0.5*acc*(t - t_end)^2。"""
        n = len(samples)
        if n < 4:
            c0, slope, rmse = RunePredictor._fit_linear_window(samples)
            return (samples[-1][1], slope, 0.0, rmse)
        t_end = samples[-1][0]
        ata = [[0.0] * 3 for _ in range(3)]
        aty = [0.0] * 3
        for t, y in samples:
            dt = t - t_end
            row = (1.0, dt, 0.5 * dt * dt)
            for a in range(3):
                aty[a] += row[a] * y
                for b in range(3):
                    ata[a][b] += row[a] * row[b]
        # 轻度正则防止短窗病态
        ata[2][2] += 1e-5
        sol = _solve_linear_system(ata, aty)
        if sol is None:
            _, slope, rmse = RunePredictor._fit_linear_window(samples)
            return (samples[-1][1], slope, 0.0, rmse)
        c0, v, acc = sol
        err_sq = 0.0
        for t, y in samples:
            dt = t - t_end
            e = (c0 + v * dt + 0.5 * acc * dt * dt) - y
            err_sq += e * e
        return (c0, v, acc, math.sqrt(err_sq / n))

    @staticmethod
    def _fit_big_sine_direct(samples: Sequence[tuple[float, float]], sign: float) -> Optional[_BigSinParams]:
        """直接对展开后的正向轮盘相位 ψ(t) = c0 + (2.090 - a)*t - (a/ω)*cos(ω*t + φ) 做正弦辨识。

        两阶段求解：
          1) 在合法频率区间 ω ∈ [1.884, 2.000] 做 1D 网格扫描，每个 ω 用 4x4 线性最小二乘求初值 (a, φ)；
          2) 从最优网格点出发做 4 参数阻尼 Gauss-Newton 精化并严格约束 a ∈ [0.780, 1.045], ω ∈ [1.884, 2.000]。
        """
        n = len(samples)
        if n < 24:
            return None
        t_ref = samples[0][0]
        ts = [t - t_ref for t, _ in samples]
        ys = [sign * y for _, y in samples]
        if ts[-1] < 0.75:
            return None

        a_lo, a_hi = config.BIG_A_RANGE
        w_lo, w_hi = config.BIG_OMEGA_RANGE
        s_sum = config.BIG_SPEED_SUM

        def eval_opt_c0_and_sse(a_val: float, w_val: float, phi_val: float) -> tuple[float, float]:
            b_val = s_sum - a_val
            inv_w = a_val / w_val
            diffs = [ys[i] - (b_val * ts[i] - inv_w * math.cos(w_val * ts[i] + phi_val)) for i in range(n)]
            c0_opt = sum(diffs) / n
            sse = sum((d - c0_opt) ** 2 for d in diffs)
            return c0_opt, sse

        # 阶段 1：1D 网格扫描 ω
        best_sse = 1e18
        best_init = (0.0, 0.9, 1.94, 0.0)
        grid_steps = 15
        for k in range(grid_steps + 1):
            w_cand = w_lo + (w_hi - w_lo) * (k / grid_steps)
            # 线性模型：y ≈ c0 + b*t + A*cos(wt) + B*sin(wt)
            ata = [[0.0] * 4 for _ in range(4)]
            aty = [0.0] * 4
            for i in range(n):
                ti = ts[i]
                yi = ys[i]
                row = (1.0, ti, math.cos(w_cand * ti), math.sin(w_cand * ti))
                for r_idx in range(4):
                    aty[r_idx] += row[r_idx] * yi
                    for c_idx in range(4):
                        ata[r_idx][c_idx] += row[r_idx] * row[c_idx]
            ata[1][1] += 1e-6
            ata[2][2] += 1e-6
            ata[3][3] += 1e-6
            sol = _solve_linear_system(ata, aty)
            if sol is None:
                continue
            _, _, coef_a, coef_b = sol
            # -(a/w)*cos(wt+phi) = -(a/w)cos(phi)*cos(wt) + (a/w)sin(phi)*sin(wt)
            a_cand = clamp(w_cand * math.hypot(coef_a, coef_b), a_lo, a_hi)
            phi_cand = math.atan2(coef_b, -coef_a)
            c0_cand, sse = eval_opt_c0_and_sse(a_cand, w_cand, phi_cand)
            if sse < best_sse:
                best_sse = sse
                best_init = (c0_cand, a_cand, w_cand, phi_cand)

        # 阶段 2：4 参数 Levenberg-Marquardt 精化 (c0, a, w, phi)
        c0, a_val, w_val, phi_val = best_init
        lam = 1e-3
        curr_sse = best_sse

        for _ in range(14):
            jtj = [[0.0] * 4 for _ in range(4)]
            jtr = [0.0] * 4
            b_val = s_sum - a_val
            inv_w = 1.0 / w_val
            for i in range(n):
                ti = ts[i]
                ang = w_val * ti + phi_val
                ca = math.cos(ang)
                sa = math.sin(ang)
                pred = c0 + b_val * ti - (a_val * inv_w) * ca
                res = pred - ys[i]
                # 解析雅可比
                j0 = 1.0
                j1 = -ti - inv_w * ca
                j2 = a_val * inv_w * inv_w * ca + (a_val * inv_w) * ti * sa
                j3 = (a_val * inv_w) * sa
                jac = (j0, j1, j2, j3)
                for r_idx in range(4):
                    jtr[r_idx] -= jac[r_idx] * res
                    for c_idx in range(4):
                        jtj[r_idx][c_idx] += jac[r_idx] * jac[c_idx]
            for d_idx in range(4):
                jtj[d_idx][d_idx] += lam * max(jtj[d_idx][d_idx], 1.0)
            step = _solve_linear_system(jtj, jtr)
            if step is None:
                break

            n_c0 = c0 + step[0]
            n_a = clamp(a_val + step[1], a_lo, a_hi)
            n_w = clamp(w_val + step[2], w_lo, w_hi)
            n_phi = wrap_pi(phi_val + step[3])

            n_b = s_sum - n_a
            n_sse = 0.0
            for i in range(n):
                ti = ts[i]
                pred = n_c0 + n_b * ti - (n_a / n_w) * math.cos(n_w * ti + n_phi)
                e = pred - ys[i]
                n_sse += e * e

            if n_sse < curr_sse:
                c0, a_val, w_val, phi_val = n_c0, n_a, n_w, n_phi
                if abs(curr_sse - n_sse) < 1e-10:
                    curr_sse = n_sse
                    break
                curr_sse = n_sse
                lam = max(1e-6, lam * 0.35)
            else:
                lam *= 5.0

        rmse = math.sqrt(curr_sse / n)
        return _BigSinParams(t_ref=t_ref, c0=c0, a=a_val, omega=w_val, phi=phi_val, rmse=rmse)

    def _recent_samples(self, window_sec: float) -> list[tuple[float, float]]:
        if not self._phase_history:
            return []
        t_latest = self._phase_history[-1][0]
        cutoff = t_latest - window_sec
        return [s for s in self._phase_history if s[0] >= cutoff]

    def _trim_phase_history_to(self, keep_sec: float) -> None:
        if not self._phase_history:
            return
        cutoff = self._phase_history[-1][0] - keep_sec
        while len(self._phase_history) > 2 and self._phase_history[0][0] < cutoff:
            self._phase_history.popleft()

    def _update_motion_model(self, t_img: float) -> None:
        """根据连续轮盘相位历史识别当前运动模式并更新预测模型。"""
        if len(self._phase_history) < 4:
            self._motion_mode = "static"
            self._const_speed = 0.0
            return

        # 1) 先看最近 0.25 s 窗口的瞬时角速度，快速响应 静止 <-> 旋转 阶段切换
        recent = self._recent_samples(0.28)
        if len(recent) < 3:
            recent = list(self._phase_history)[-4:]
        _, slope_short, _ = self._fit_linear_window(recent)

        if abs(slope_short) < self.cfg.static_speed_thresh:
            if self._static_streak_start is None:
                self._static_streak_start = t_img
            # 大符波谷极短瞬间（a≈1.045 时速度可能短暂贴近 0，但仅持续 ~0.2s），
            # 若已有高置信大符模型且停顿不足 0.45 s，不误判回静止
            hold_static = 0.45 if self._motion_mode == "big" else 0.15
            if t_img - self._static_streak_start >= hold_static:
                self._motion_mode = "static"
                self._const_speed = 0.0
                self._big_params = None
                self._trim_phase_history_to(0.35)
                return
        else:
            self._static_streak_start = None
            if self._motion_mode == "static":
                # 刚从静止进入旋转：丢弃旧静止段
                self._trim_phase_history_to(0.28)
                self._big_params = None

        # 自动确定旋转方向符号
        all_samples = list(self._phase_history)
        dur_all = all_samples[-1][0] - all_samples[0][0]
        if abs(slope_short) > 0.25:
            cand_sign = 1.0 if slope_short > 0.0 else -1.0
            if not self._spin_sign_locked:
                self._spin_sign = cand_sign
                if dur_all > 0.25:
                    self._spin_sign_locked = True
            elif cand_sign != self._spin_sign and dur_all > 0.35:
                # 若测试中途强制反转方向，自动切新方向并重置历史
                self._spin_sign = cand_sign
                self._trim_phase_history_to(0.28)
                self._big_params = None
                all_samples = list(self._phase_history)
                dur_all = all_samples[-1][0] - all_samples[0][0]

        # 2) 检测模式突变（例如 small -> big 或 big 切换新一轮随机参数）
        if self._big_params is not None and len(recent) >= 6:
            bp = self._big_params
            b_val = config.BIG_SPEED_SUM - bp.a
            # 比较近期真实增量与大符模型预测增量
            t_a, y_a = recent[0]
            t_b, y_b = recent[-1]
            pred_delta = (
                b_val * (t_b - t_a)
                + (bp.a / bp.omega)
                * (math.cos(bp.omega * (t_a - bp.t_ref) + bp.phi)
                   - math.cos(bp.omega * (t_b - bp.t_ref) + bp.phi))
            )
            obs_delta = self._spin_sign * (y_b - y_a)
            if abs(obs_delta - pred_delta) > 0.065:
                # 预测明显失配 -> 截断旧段重拟合
                self._trim_phase_history_to(0.50)
                self._big_params = None
                all_samples = list(self._phase_history)
                dur_all = all_samples[-1][0] - all_samples[0][0]

        # 保持最多 4.2 s 历史（足够覆盖完整大符周期 ~3.2 s，又不会无限累积滞后）
        if dur_all > 4.2:
            self._trim_phase_history_to(4.2)
            all_samples = list(self._phase_history)
            dur_all = all_samples[-1][0] - all_samples[0][0]

        # 3) 匀速模型拟合
        _, slope_all, rmse_const = self._fit_linear_window(all_samples)
        self._const_speed = abs(slope_all)

        # 若之前认为在 small（匀速），但近期速度明显偏离 π/3 或整体线性误差变大，截断旧匀速段加速大符收敛
        if self._motion_mode == "small" and dur_all > 1.2 and rmse_const > 0.018:
            self._trim_phase_history_to(0.95)
            all_samples = list(self._phase_history)
            dur_all = all_samples[-1][0] - all_samples[0][0]
            _, slope_all, rmse_const = self._fit_linear_window(all_samples)
            self._const_speed = abs(slope_all)

        # 4) 历史足够长时尝试大符正弦拟合（每 0.08 s 刷新一次以节省 CPU）
        if dur_all >= self.cfg.big_fit_min_duration and (
            self._big_params is None or (t_img - self._last_big_fit_t) >= 0.08
        ):
            self._last_big_fit_t = t_img
            cand_big = self._fit_big_sine_direct(all_samples, self._spin_sign)
            if cand_big is not None:
                self._big_params = cand_big

        # 5) 模型选择（small 匀速 vs big 正弦 vs 短窗二次外推）
        if (
            self._big_params is not None
            and dur_all >= self.cfg.big_fit_min_duration
            and self._big_params.rmse < 0.025
            and self._big_params.rmse < rmse_const * 0.72
            and rmse_const > 0.008
        ):
            self._motion_mode = "big"
        elif dur_all >= 0.40 and rmse_const < 0.012 and abs(abs(slope_all) - config.SMALL_RUNE_SPEED) < 0.18:
            self._motion_mode = "small"
        else:
            self._motion_mode = "moving_quad"

    def _predict_delta_alpha(self, t_img: float, lead_time: float) -> tuple[float, float]:
        """预测未来 ``lead_time`` 秒后目标极角相对 ``t_img`` 时刻的增量 ``(delta_alpha, est_speed_abs)``。"""
        if self._motion_mode == "static":
            return (0.0, 0.0)

        if self._motion_mode == "big" and self._big_params is not None:
            bp = self._big_params
            b_val = config.BIG_SPEED_SUM - bp.a
            t1 = t_img - bp.t_ref
            t2 = t1 + lead_time
            delta_psi = b_val * lead_time + (bp.a / bp.omega) * (
                math.cos(bp.omega * t1 + bp.phi) - math.cos(bp.omega * t2 + bp.phi)
            )
            spd_fut = bp.a * math.sin(bp.omega * t2 + bp.phi) + b_val
            return (self._spin_sign * delta_psi, spd_fut)

        if self._motion_mode == "small":
            # 小能量机关速度已知接近 π/3，用实测均值融合降低噪声
            spd = 0.5 * self._const_speed + 0.5 * config.SMALL_RUNE_SPEED
            return (self._spin_sign * spd * lead_time, spd)

        # moving_quad：局部二次拟合（在大符前 0.85 s 内 0.17 s 前瞻误差仅 ~1.2 mm）
        quad_win = self._recent_samples(0.45)
        if len(quad_win) >= 6:
            _, v_signed, acc_signed, _ = self._fit_quadratic_window(quad_win)
            v_pos = clamp(self._spin_sign * v_signed, 0.0, 2.25)
            acc_pos = clamp(self._spin_sign * acc_signed, -2.3, 2.3)
            delta_psi = max(0.0, v_pos * lead_time + 0.5 * acc_pos * lead_time * lead_time)
            return (self._spin_sign * delta_psi, max(0.0, v_pos + acc_pos * lead_time))

        _, slope, _ = self._fit_linear_window(self._recent_samples(0.30))
        spd = clamp(self._spin_sign * slope, 0.0, 2.25)
        return (self._spin_sign * spd * lead_time, spd)

    # ------------------------------------------------------------------
    # 4. 主更新入口：观测 -> 状态更新 -> 弹道前瞻 -> 前馈与火控
    # ------------------------------------------------------------------

    def update(
        self,
        t_img: float,
        t_now: float,
        current_yaw: float,
        current_pitch: float,
        bullet_speed: float,
        pending_pnp_base: Optional[Vec3] = None,
        pending_center_px: Optional[tuple[float, float]] = None,
        active_centers_px: Sequence[tuple[float, float]] = (),
        intr: Optional[CameraIntrinsics] = None,
        allow_fire: bool = True,
        img_yaw: Optional[float] = None,
        img_pitch: Optional[float] = None,
    ) -> AimCommand:
        """处理一帧视觉观测，返回完整的云台控制、前馈与开火决策。"""
        bullet_speed = max(float(bullet_speed), 1.0)
        t_age = clamp(t_now - t_img, 0.0, 0.40)
        yaw_for_ray = current_yaw if img_yaw is None else img_yaw
        pitch_for_ray = current_pitch if img_pitch is None else img_pitch

        # ---- 无待激活靶观测：短时保持上一角度，超时回中心搜索姿态 ----
        if pending_pnp_base is None:
            self._pending_streak = 0
            if self._last_seen_t is not None and (t_now - self._last_seen_t) <= self.cfg.target_lost_hold_time:
                hold_yaw, hold_pitch = self._last_aim_angles
                return AimCommand(
                    mode=1,
                    yaw=hold_yaw,
                    yaw_vel=0.0,
                    yaw_acc=0.0,
                    pitch=hold_pitch,
                    pitch_vel=0.0,
                    pitch_acc=0.0,
                    motion_mode="hold",
                    wheel_center_base=self.wheel_center_base,
                    predicted_target_base=None,
                    flight_time=0.0,
                    total_lead_time=0.0,
                    est_speed_rad_s=0.0,
                    big_a=self._big_params.a if self._big_params else None,
                    big_omega=self._big_params.omega if self._big_params else None,
                    big_phi=self._big_params.phi if self._big_params else None,
                    yaw_err=wrap_pi(hold_yaw - current_yaw),
                    pitch_err=hold_pitch - current_pitch,
                    fire_reason="target_hold",
                )
            return AimCommand(
                mode=1,
                yaw=config.SEARCH_YAW,
                yaw_vel=0.0,
                yaw_acc=0.0,
                pitch=config.SEARCH_PITCH,
                pitch_vel=0.0,
                pitch_acc=0.0,
                motion_mode="searching",
                wheel_center_base=self.wheel_center_base,
                predicted_target_base=None,
                flight_time=0.0,
                total_lead_time=0.0,
                est_speed_rad_s=0.0,
                big_a=self._big_params.a if self._big_params else None,
                big_omega=self._big_params.omega if self._big_params else None,
                big_phi=self._big_params.phi if self._big_params else None,
                yaw_err=wrap_pi(config.SEARCH_YAW - current_yaw),
                pitch_err=config.SEARCH_PITCH - current_pitch,
                fire_reason="searching",
            )

        # ---- 1) 平面深度滤波 & 射线-平面求交精化 3D 位置 ----
        y_plane = self._update_y_plane(pending_pnp_base[1])
        pos_base = pending_pnp_base
        if pending_center_px is not None and intr is not None and len(self._y_samples) >= 2:
            ray_pos = self.intersect_pixel_with_y_plane(
                pending_center_px, intr, yaw_for_ray, pitch_for_ray, y_plane
            )
            if ray_pos is not None and vec_norm((ray_pos[0] - pending_pnp_base[0], 0.0, ray_pos[2] - pending_pnp_base[2])) < 0.12:
                pos_base = ray_pos

        # 一致性自检：若当前有效目标到已锁定圆心的距离显著偏离轮盘半径，说明此前圆心有误，立即失效重拟
        if self._wheel_center_xz is not None:
            r_err = abs(math.hypot(pos_base[0] - self._wheel_center_xz[0], pos_base[2] - self._wheel_center_xz[1]) - self._wheel_radius)
            if r_err > 0.045:
                self._wheel_center_xz = None
                self._wheel_radius = config.TARGET_RADIUS
                self._bucket_sums.clear()
                self._phase_history.clear()
                self._big_params = None
                self._last_pending_alpha = None

        self._add_circle_point(pos_base[0], pos_base[2])
        if intr is not None and len(self._y_samples) >= 2:
            for act_px in active_centers_px:
                act_pos = self.intersect_pixel_with_y_plane(act_px, intr, yaw_for_ray, pitch_for_ray, y_plane)
                if act_pos is not None:
                    self._add_circle_point(act_pos[0], act_pos[2])
        self._update_wheel_center()

        # ---- 2) 判断目标切换 & 更新连续轮盘相位 ----
        target_switched = False
        if self._last_pending_pos is not None:
            jump_m = vec_norm(
                (pos_base[0] - self._last_pending_pos[0], 0.0, pos_base[2] - self._last_pending_pos[2])
            )
            if jump_m > 0.18:
                target_switched = True

        if target_switched or self._last_seen_t is None or (t_img - self._last_seen_t) > 0.25:
            self._pending_streak = 1
            self._prev_pending_pos_vel.clear()
        else:
            self._pending_streak += 1

        self._last_seen_t = t_now
        self._last_pending_pos = pos_base
        self._prev_pending_pos_vel.append((t_img, pos_base))
        if self._track_start_t is None:
            self._track_start_t = t_img

        alpha_curr: Optional[float] = None
        if self._wheel_center_xz is not None:
            cx, cz = self._wheel_center_xz
            alpha_curr = math.atan2(pos_base[2] - cz, pos_base[0] - cx)
            if self._last_pending_alpha is None or self._last_pending_t is None or not self._phase_history:
                self._phase_history.clear()
                self._phase_history.append((t_img, alpha_curr))
            else:
                dt = t_img - self._last_pending_t
                if 0.002 < dt < 0.22:
                    # 扇区 72° 解包裹：即使待激活靶切换，轮盘连续角增量依然精确无跳变
                    d_alpha = wrap_sector(alpha_curr - self._last_pending_alpha, SECTOR_ANGLE)
                    # 物理角速度上限 ~2.1 rad/s，防异常误检尖峰
                    if abs(d_alpha) <= 2.8 * dt + 0.05:
                        next_unwrapped = self._phase_history[-1][1] + d_alpha
                        self._phase_history.append((t_img, next_unwrapped))
                elif dt >= 0.22:
                    # 长时间丢帧，开启新相位段
                    self._phase_history.clear()
                    self._phase_history.append((t_img, alpha_curr))
                    self._big_params = None
            self._last_pending_alpha = alpha_curr
            self._last_pending_t = t_img
            self._update_motion_model(t_img)

        # ---- 3) 预测未来目标位置 & 耦合弹道飞行时间迭代 ----
        def aim_at_lead(extra_dt: float) -> tuple[float, float, Vec3, float, float, float]:
            """求解时刻 (t_now + extra_dt) 发射对应的目标位置与瞄准角。"""
            t_flight = 0.16
            pred_pos = pos_base
            yaw_c = current_yaw
            pitch_c = current_pitch
            est_spd = 0.0
            total_lead = t_age + self.cfg.system_delay + extra_dt + t_flight

            for _ in range(4):
                total_lead = t_age + self.cfg.system_delay + extra_dt + t_flight
                if self._wheel_center_xz is not None and alpha_curr is not None:
                    d_alpha, est_spd = self._predict_delta_alpha(t_img, total_lead)
                    cx, cz = self._wheel_center_xz
                    ang_fut = alpha_curr + d_alpha
                    pred_pos = (
                        cx + self._wheel_radius * math.cos(ang_fut),
                        y_plane,
                        cz + self._wheel_radius * math.sin(ang_fut),
                    )
                else:
                    # 圆心尚未锁定（如冷启动前 0.25 s 或固定靶首靶）：用短窗 3D 线速度外推
                    vx, vz = self._estimate_linear_xz_vel()
                    est_spd = math.hypot(vx, vz) / config.TARGET_RADIUS
                    if est_spd < self.cfg.static_speed_thresh:
                        pred_pos = pos_base
                    else:
                        pred_pos = (
                            pos_base[0] + vx * total_lead,
                            y_plane,
                            pos_base[2] + vz * total_lead,
                        )
                _, _, yaw_c, pitch_c, t_flight_new = solve_aim_angles_in_base(pred_pos, bullet_speed=bullet_speed)
                t_flight = t_flight_new

            return (yaw_c, pitch_c, pred_pos, t_flight, total_lead, est_spd)

        yaw_cmd, pitch_cmd, pred_pos, t_flight, total_lead, est_spd = aim_at_lead(0.0)

        # ---- 4) 解析/中心差分计算云台速度与加速度前馈 ----
        yaw_vel = pitch_vel = yaw_acc = pitch_acc = 0.0
        if self.cfg.enable_feedforward and est_spd >= self.cfg.static_speed_thresh:
            eps = 0.008
            y_m, p_m, _, _, _, _ = aim_at_lead(-eps)
            y_p, p_p, _, _, _, _ = aim_at_lead(+eps)
            dy_p = wrap_pi(y_p - yaw_cmd)
            dy_m = wrap_pi(yaw_cmd - y_m)
            yaw_vel = clamp((dy_p + dy_m) / (2.0 * eps), -self.cfg.feedforward_vel_limit, self.cfg.feedforward_vel_limit)
            pitch_vel = clamp((p_p - p_m) / (2.0 * eps), -self.cfg.feedforward_vel_limit, self.cfg.feedforward_vel_limit)
            yaw_acc = clamp((dy_p - dy_m) / (eps * eps), -self.cfg.feedforward_acc_limit, self.cfg.feedforward_acc_limit)
            pitch_acc = clamp((p_p - 2.0 * pitch_cmd + p_m) / (eps * eps), -self.cfg.feedforward_acc_limit, self.cfg.feedforward_acc_limit)

        # ---- 5) 火控击发门控 ----
        yaw_err = wrap_pi(yaw_cmd - current_yaw)
        pitch_err = pitch_cmd - current_pitch
        self._last_aim_angles = (yaw_cmd, pitch_cmd)

        is_moving = est_spd >= self.cfg.static_speed_thresh
        motion_label = self._motion_mode if self._wheel_center_xz is not None else ("moving_linear" if is_moving else "static")

        should_fire = False
        fire_reason = "fire_disabled"
        if allow_fire:
            if self._pending_streak < self.cfg.min_pending_frames:
                fire_reason = "wait_stable_pending"
            elif (t_now - self._last_fire_t) < self.cfg.fire_cooldown:
                fire_reason = "cooldown"
            elif abs(yaw_err) > self.cfg.fire_yaw_tol or abs(pitch_err) > self.cfg.fire_pitch_tol:
                fire_reason = "gimbal_slewing"
            elif is_moving and self._wheel_center_xz is None:
                fire_reason = "wait_wheel_center"
            elif is_moving and (
                len(self._phase_history) < 8
                or (self._phase_history[-1][0] - self._phase_history[0][0]) < self.cfg.min_moving_track_time
            ):
                fire_reason = "wait_motion_warmup"
            else:
                should_fire = True
                self._last_fire_t = t_now
                fire_reason = "FIRE"

        return AimCommand(
            mode=2 if should_fire else 1,
            yaw=yaw_cmd,
            yaw_vel=yaw_vel,
            yaw_acc=yaw_acc,
            pitch=pitch_cmd,
            pitch_vel=pitch_vel,
            pitch_acc=pitch_acc,
            motion_mode=motion_label,
            wheel_center_base=self.wheel_center_base,
            predicted_target_base=pred_pos,
            flight_time=t_flight,
            total_lead_time=total_lead,
            est_speed_rad_s=est_spd,
            big_a=self._big_params.a if self._big_params else None,
            big_omega=self._big_params.omega if self._big_params else None,
            big_phi=self._big_params.phi if self._big_params else None,
            yaw_err=yaw_err,
            pitch_err=pitch_err,
            fire_reason=fire_reason,
        )

    def _estimate_linear_xz_vel(self) -> tuple[float, float]:
        if len(self._prev_pending_pos_vel) < 4:
            return (0.0, 0.0)
        t0, p0 = self._prev_pending_pos_vel[0]
        t1, p1 = self._prev_pending_pos_vel[-1]
        if (t1 - t0) < 0.06:
            return (0.0, 0.0)
        # 净位移小于 12 mm 时视为测量抖动，不判为运动目标
        if math.hypot(p1[0] - p0[0], p1[2] - p0[2]) < 0.012:
            return (0.0, 0.0)
        xs = [(t, p[0]) for t, p in self._prev_pending_pos_vel]
        zs = [(t, p[2]) for t, p in self._prev_pending_pos_vel]
        _, vx, _ = self._fit_linear_window(xs)
        _, vz, _ = self._fit_linear_window(zs)
        return (clamp(vx, -1.2, 1.2), clamp(vz, -1.2, 1.2))
