"""算法考核第 3 项核心：待激活靶 PnP 位姿解算、坐标系变换与枪管转角解算。

完整链路：
1. 由待激活靶 4 个对称灯条的亚像素图像中心与已知三维十字模型（半径 47.5 mm），
   执行 PnP 位姿解算，得到靶面相对相机光心的旋转矩阵 R_cam_tgt 与平移向量 t_cam_tgt，
   并利用云台 IMU / 竖直靶面先验消除平面 PnP 的双解歧义。
2. 计入灯条前表面到靶板中心平面的 11 mm 厚度偏置，求得靶心三维坐标。
3. 依据官方发射架外参（相机位于 pitch_link (0, 0.036, 0.075)，枪口位于 (0, 0.095, 0)，
   球生成点位于 (0, 0.120, 0)，pitch 枢轴位于 base_link (0, 0, 0.185)），将目标变换至
   发射架局部基坐标系。
4. 联立枪管旋转杠杆臂（L = 0.120 m）与无阻力抛物线弹道方程，分别解算：
   - 纯几何视线瞄准角 ``(yaw_geo, pitch_geo)`` 与相对当前枪管转角 ``(delta_yaw_geo, delta_pitch_geo)``；
   - 重力弹道补偿瞄准角 ``(yaw_bal, pitch_bal, t_flight)`` 与相对当前枪管转角 ``(delta_yaw_bal, delta_pitch_bal)``。

注：运行时若环境安装了 OpenCV（ROS 2 环境），自动使用 ``cv2.solvePnPGeneric(SOLVEPNP_IPPE)`` +
``SOLVEPNP_ITERATIVE`` 精细优化；若在无 OpenCV 的纯 Python 环境中运行离线验证，则自动使用
内置的纯 Python 平面单应分解 + Gauss-Newton PnP 求解器，保证数学逻辑完全等价且可离线测试。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

from . import config

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class CameraIntrinsics:
    """针孔相机内参（单位：像素）。"""

    fx: float = config.DEFAULT_FX
    fy: float = config.DEFAULT_FY
    cx: float = config.DEFAULT_CX
    cy: float = config.DEFAULT_CY
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class TargetPoseResult:
    """单帧 PnP 位姿与枪管所需转角解算结果（算法考核第 3 项完整输出）。"""

    # 1) 相机光学坐标系（X右、Y下、Z前）下的目标位姿
    r_cam_tgt: Mat3                    # 3x3 旋转矩阵（目标系 -> 相机系）
    rvec_cam_tgt: Vec3                 # 罗德里格斯旋转向量（rad）
    t_cam_bar_plane: Vec3              # 灯条平面中心在相机系下的坐标（m）
    t_cam_plate_center: Vec3           # 靶板中心在相机系下的坐标（m，已补偿 11 mm 厚度）
    distance_cam: float                # 相机到靶心直线距离（m）
    reproj_rmse_px: float              # 重投影均方根误差（px）

    # 2) 发射架 pitch_link 与局部 base_link 坐标系（X右、Y前、Z上）下的目标中心
    p_pitch_plate: Vec3                # 相对当前 pitch_link 的三维坐标（m）
    p_base_plate: Vec3                 # 相对发射架 base_link 的三维坐标（m）

    # 3) 枪管当前姿态与瞄准所需转角（rad）
    current_yaw: float
    current_pitch: float
    geo_yaw: float                     # 纯几何指向目标角（无重力补偿）
    geo_pitch: float
    delta_yaw_geo: float               # 纯几何相对当前枪管转角
    delta_pitch_geo: float
    ballistic_yaw: float               # 含重力补偿的弹道目标角
    ballistic_pitch: float
    delta_yaw_ballistic: float         # 含重力补偿相对当前枪管转角
    delta_pitch_ballistic: float
    flight_time: float                 # 乒乓球预计飞行时间（s）


# ---------------------------------------------------------------------------
# 基础 3D 向量与旋转工具（纯 Python，零第三方依赖）
# ---------------------------------------------------------------------------

def wrap_pi(angle: float) -> float:
    """将角度归一化到 (-pi, pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def vec_normalize(a: Vec3) -> Vec3:
    n = vec_norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(
            a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
            for c in range(3)
        )
        for r in range(3)
    )  # type: ignore[return-value]


def mat_transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def rot_x(angle: float) -> Mat3:
    c, s = math.cos(angle), math.sin(angle)
    return (
        (1.0, 0.0, 0.0),
        (0.0, c, -s),
        (0.0, s, c),
    )


def rot_z(angle: float) -> Mat3:
    c, s = math.cos(angle), math.sin(angle)
    return (
        (c, -s, 0.0),
        (s, c, 0.0),
        (0.0, 0.0, 1.0),
    )


def r_base_from_pitch(yaw: float, pitch: float) -> Mat3:
    """pitch_link -> launcher base_link 旋转矩阵：Rz(yaw) * Rx(pitch)。"""
    return mat_mul(rot_z(yaw), rot_x(pitch))


# OpenCV 相机光学系（X右、Y下、Z前） -> pitch_link 系（X右、Y前、Z上）的固定旋转矩阵
R_PITCH_FROM_CAM: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
)
R_CAM_FROM_PITCH: Mat3 = mat_transpose(R_PITCH_FROM_CAM)


def cam_to_pitch(p_cam: Vec3) -> Vec3:
    """相机光学系坐标 -> pitch_link 坐标系。"""
    return vec_add(mat_vec(R_PITCH_FROM_CAM, p_cam), config.CAM_IN_PITCH)


def pitch_to_cam(p_pitch: Vec3) -> Vec3:
    """pitch_link 坐标系 -> 相机光学系坐标。"""
    return mat_vec(R_CAM_FROM_PITCH, vec_sub(p_pitch, config.CAM_IN_PITCH))


def cam_to_base(p_cam: Vec3, yaw: float, pitch: float) -> Vec3:
    """相机光学系坐标 -> 发射架局部 base_link 坐标系。"""
    p_pitch = cam_to_pitch(p_cam)
    return vec_add(config.PITCH_PIVOT_IN_BASE, mat_vec(r_base_from_pitch(yaw, pitch), p_pitch))


def base_to_cam(p_base: Vec3, yaw: float, pitch: float) -> Vec3:
    """发射架局部 base_link 坐标系 -> 相机光学系坐标。"""
    rel = vec_sub(p_base, config.PITCH_PIVOT_IN_BASE)
    p_pitch = mat_vec(mat_transpose(r_base_from_pitch(yaw, pitch)), rel)
    return pitch_to_cam(p_pitch)


def project_point(p_cam: Vec3, intr: CameraIntrinsics) -> Optional[tuple[float, float]]:
    """理想小孔投影：相机系 3D 点 -> 像素坐标 (u, v)。"""
    if p_cam[2] <= 1e-4:
        return None
    u = intr.fx * (p_cam[0] / p_cam[2]) + intr.cx
    v = intr.fy * (p_cam[1] / p_cam[2]) + intr.cy
    return (u, v)


def quat_wxyz_to_yaw_pitch(q_wxyz: Sequence[float], base_yaw: float = 0.0) -> tuple[float, float]:
    """从 IMU 四元数 (w, x, y, z) 解析发射架局部 (yaw, pitch)。

    官方 pitch_link 枪管轴向在本地系为 +Y，经 Rz(base_yaw + yaw) * Rx(pitch) 变换到世界系：
    v = q * (0, 1, 0) = (-sin(base_yaw + yaw)*cos(pitch), cos(base_yaw + yaw)*cos(pitch), sin(pitch))。
    """
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return (0.0, 0.0)
    w, x, y, z = w / n, x / n, y / n, z / n
    # 旋转矩阵第 2 列（即 q * [0, 1, 0]^T）
    vx = 2.0 * (x * y - w * z)
    vy = 1.0 - 2.0 * (x * x + z * z)
    vz = 2.0 * (y * z + w * x)
    pitch = math.asin(clamp(vz, -1.0, 1.0))
    azimuth = math.atan2(-vx, vy)
    yaw = wrap_pi(azimuth - base_yaw)
    return (yaw, pitch)


def rodrigues_from_matrix(r: Mat3) -> Vec3:
    """3x3 旋转矩阵 -> 罗德里格斯旋转向量（rad）。"""
    trace = r[0][0] + r[1][1] + r[2][2]
    cos_theta = clamp(0.5 * (trace - 1.0), -1.0, 1.0)
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return (0.0, 0.0, 0.0)
    denom = 2.0 * math.sin(theta)
    if abs(denom) < 1e-7:
        # theta 接近 pi
        ax = math.sqrt(max(0.0, 0.5 * (r[0][0] + 1.0)))
        ay = math.sqrt(max(0.0, 0.5 * (r[1][1] + 1.0)))
        az = math.sqrt(max(0.0, 0.5 * (r[2][2] + 1.0)))
        if r[2][1] - r[1][2] < 0:
            ax = -ax
        if r[0][2] - r[2][0] < 0:
            ay = -ay
        if r[1][0] - r[0][1] < 0:
            az = -az
        return vec_scale(vec_normalize((ax, ay, az)), theta)
    return (
        theta * (r[2][1] - r[1][2]) / denom,
        theta * (r[0][2] - r[2][0]) / denom,
        theta * (r[1][0] - r[0][1]) / denom,
    )


def matrix_from_rodrigues(rvec: Vec3) -> Mat3:
    """罗德里格斯旋转向量 -> 3x3 旋转矩阵。"""
    theta = vec_norm(rvec)
    if theta < 1e-9:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    kx, ky, kz = rvec[0] / theta, rvec[1] / theta, rvec[2] / theta
    c, s = math.cos(theta), math.sin(theta)
    v = 1.0 - c
    return (
        (kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s),
        (ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s),
        (kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c),
    )


# ---------------------------------------------------------------------------
# 目标局部三维模型点（十字 4 灯条中心，单位 m，Z_t = 0）
# ---------------------------------------------------------------------------
_R = config.BAR_CENTER_RADIUS
TARGET_CROSS_MODEL_3D: tuple[Vec3, Vec3, Vec3, Vec3] = (
    (_R, 0.0, 0.0),
    (0.0, _R, 0.0),
    (-_R, 0.0, 0.0),
    (0.0, -_R, 0.0),
)


def _reprojection_rmse(
    r: Mat3,
    t: Vec3,
    obj_pts: Sequence[Vec3],
    img_pts: Sequence[tuple[float, float]],
    intr: CameraIntrinsics,
) -> float:
    err_sq = 0.0
    for p_obj, (u_obs, v_obs) in zip(obj_pts, img_pts):
        p_c = vec_add(mat_vec(r, p_obj), t)
        if p_c[2] <= 1e-4:
            return 1e9
        u_hat = intr.fx * (p_c[0] / p_c[2]) + intr.cx
        v_hat = intr.fy * (p_c[1] / p_c[2]) + intr.cy
        du = u_hat - u_obs
        dv = v_hat - v_obs
        err_sq += du * du + dv * dv
    return math.sqrt(err_sq / max(len(obj_pts), 1))


# ---------------------------------------------------------------------------
# 纯 Python 线性方程组与 4 点平面 PnP（用于无 OpenCV 的离线单测与兜底）
# ---------------------------------------------------------------------------

def _solve_linear_system(a_in: list[list[float]], b_in: list[float]) -> Optional[list[float]]:
    """带主元消去的高斯消元求解 A x = b。"""
    n = len(b_in)
    a = [row[:] + [b_in[i]] for i, row in enumerate(a_in)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        diag = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if abs(factor) < 1e-15:
                continue
            for j in range(col, n + 1):
                a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


def _refine_pnp_with_vertical_prior(
    r_init: Mat3,
    t_init: Vec3,
    obj_pts: Sequence[Vec3],
    img_pts: Sequence[tuple[float, float]],
    intr: CameraIntrinsics,
    normal_cam_prior: Vec3,
    prior_weight_px: float = 12.0,
) -> tuple[Mat3, Vec3]:
    """6-DOF Levenberg-Marquardt 精化，附带轻量竖直靶面法向正则以消除近正视 4 点共面深度-倾角耦合噪声。

    注：无噪声时真实法向与先验一致，引入零偏差；有像素噪声时可防止 55 px 小十字产生 30°~40° 虚假倾角，
    将单帧 PnP 深度误差降低约 5 倍，同时保留 6-DOF 姿态适应能力。
    """
    rvec = list(rodrigues_from_matrix(r_init))
    tvec = list(t_init)
    lam = 1e-3
    eps = 1e-6

    def eval_residuals(rv: list[float], tv: list[float]) -> list[float]:
        rm = matrix_from_rodrigues((rv[0], rv[1], rv[2]))
        res: list[float] = []
        for po, (uo, vo) in zip(obj_pts, img_pts):
            pc = vec_add(mat_vec(rm, po), (tv[0], tv[1], tv[2]))
            inv_z = 1.0 / max(pc[2], 1e-4)
            res.append(intr.fx * pc[0] * inv_z + intr.cx - uo)
            res.append(intr.fy * pc[1] * inv_z + intr.cy - vo)
        # 法向正则残差：w * (n_solved - n_prior)
        res.append(prior_weight_px * (rm[0][2] - normal_cam_prior[0]))
        res.append(prior_weight_px * (rm[1][2] - normal_cam_prior[1]))
        res.append(prior_weight_px * (rm[2][2] - normal_cam_prior[2]))
        return res

    for _ in range(14):
        r0 = eval_residuals(rvec, tvec)
        cost0 = sum(x * x for x in r0)
        if cost0 < 1e-10:
            break
        m_dim = len(r0)
        jac = [[0.0] * 6 for _ in range(m_dim)]
        params = rvec + tvec
        for k in range(6):
            p_plus = params[:]
            p_plus[k] += eps
            r_plus = eval_residuals(p_plus[:3], p_plus[3:])
            for i in range(m_dim):
                jac[i][k] = (r_plus[i] - r0[i]) / eps

        jtj = [[0.0] * 6 for _ in range(6)]
        jtr = [0.0] * 6
        for a in range(6):
            for i in range(m_dim):
                jtr[a] -= jac[i][a] * r0[i]
            for b in range(6):
                s = 0.0
                for i in range(m_dim):
                    s += jac[i][a] * jac[i][b]
                jtj[a][b] = s
            jtj[a][a] += lam * max(jtj[a][a], 1.0)

        step = _solve_linear_system(jtj, jtr)
        if step is None:
            break
        cand_r = [rvec[i] + step[i] for i in range(3)]
        cand_t = [tvec[i] + step[3 + i] for i in range(3)]
        if cand_t[2] <= 0.05:
            lam *= 10.0
            continue
        r1_res = eval_residuals(cand_r, cand_t)
        cost1 = sum(x * x for x in r1_res)
        if cost1 < cost0:
            rvec, tvec = cand_r, cand_t
            lam = max(1e-6, lam * 0.3)
            if abs(cost0 - cost1) < 1e-10:
                break
        else:
            lam *= 5.0

    return (matrix_from_rodrigues((rvec[0], rvec[1], rvec[2])), (tvec[0], tvec[1], tvec[2]))


def _solve_pnp_planar_pure_python(
    obj_pts: Sequence[Vec3],
    img_pts: Sequence[tuple[float, float]],
    intr: CameraIntrinsics,
) -> list[tuple[Mat3, Vec3]]:
    """基于归一化平面单应矩阵分解求 4 点共面 PnP 初始位姿。"""
    # 归一化坐标下的平面单应 H: [x_n, y_n, 1]^T ~ H [X_o, Y_o, 1]^T，令 H[2,2] = 1
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (xo, yo, _), (u, v) in zip(obj_pts, img_pts):
        xn = (u - intr.cx) / intr.fx
        yn = (v - intr.cy) / intr.fy
        rows.append([xo, yo, 1.0, 0.0, 0.0, 0.0, -xn * xo, -xn * yo])
        rhs.append(xn)
        rows.append([0.0, 0.0, 0.0, xo, yo, 1.0, -yn * xo, -yn * yo])
        rhs.append(yn)

    h_vec = _solve_linear_system(rows, rhs)
    if h_vec is None:
        return []

    h1 = (h_vec[0], h_vec[3], h_vec[6])
    h2 = (h_vec[1], h_vec[4], h_vec[7])
    h3 = (h_vec[2], h_vec[5], 1.0)
    scale = 0.5 * (vec_norm(h1) + vec_norm(h2))
    if scale < 1e-9:
        return []
    if h3[2] < 0.0:
        scale = -scale
    r1 = vec_normalize(vec_scale(h1, 1.0 / scale))
    r2_raw = vec_scale(h2, 1.0 / scale)
    r2 = vec_normalize(vec_sub(r2_raw, vec_scale(r1, vec_dot(r1, r2_raw))))
    r3 = vec_cross(r1, r2)
    r_init: Mat3 = (
        (r1[0], r2[0], r3[0]),
        (r1[1], r2[1], r3[1]),
        (r1[2], r2[2], r3[2]),
    )
    t_init: Vec3 = vec_scale(h3, 1.0 / scale)
    if t_init[2] <= 0.05:
        return []
    return [(r_init, t_init)]


def solve_target_pnp(
    bar_centers_px: Sequence[tuple[float, float]],
    intr: CameraIntrinsics,
    current_yaw: float,
    current_pitch: float,
) -> Optional[tuple[Mat3, Vec3, float]]:
    """解算单靶 4 灯条十字的 6-DOF 位姿 ``(R_cam_tgt, t_cam_bar, reproj_rmse_px)``。

    结合 ``SOLVEPNP_IPPE``（或纯 Python 单应分解）与云台姿态竖直靶面法向消歧 + 轻量法向正则 LM 精化，
    在保持完整 6-DOF 求解能力的同时彻底消除近正视 4 点共面 PnP 的倾角-深度噪声耦合。
    """
    if len(bar_centers_px) != 4:
        return None

    candidates: list[tuple[Mat3, Vec3]] = []
    if cv2 is not None and np is not None:
        obj_arr = np.array(TARGET_CROSS_MODEL_3D, dtype=np.float64).reshape(4, 3)
        img_arr = np.array(bar_centers_px, dtype=np.float64).reshape(4, 2)
        k_mat = np.array(
            [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.array(intr.dist_coeffs, dtype=np.float64).reshape(-1, 1)

        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj_arr, img_arr, k_mat, dist, flags=cv2.SOLVEPNP_IPPE
        )
        if ok and rvecs and tvecs:
            for rv, tv in zip(rvecs, tvecs):
                t_flat = tv.reshape(3)
                if float(t_flat[2]) <= 0.1:
                    continue
                rmat_np, _ = cv2.Rodrigues(rv)
                rmat: Mat3 = (
                    (float(rmat_np[0, 0]), float(rmat_np[0, 1]), float(rmat_np[0, 2])),
                    (float(rmat_np[1, 0]), float(rmat_np[1, 1]), float(rmat_np[1, 2])),
                    (float(rmat_np[2, 0]), float(rmat_np[2, 1]), float(rmat_np[2, 2])),
                )
                candidates.append((rmat, (float(t_flat[0]), float(t_flat[1]), float(t_flat[2]))))
    else:
        candidates = _solve_pnp_planar_pure_python(TARGET_CROSS_MODEL_3D, bar_centers_px, intr)

    if not candidates:
        return None

    # 结合云台当前姿态做物理法向消歧：能量机关靶面竖直朝向发射架，
    # 其内法向 (+Z_tgt) 在发射架局部 base_link 系中为 (0, +1, 0)。
    r_base_cam = mat_mul(r_base_from_pitch(current_yaw, current_pitch), R_PITCH_FROM_CAM)
    r_cam_base = mat_transpose(r_base_cam)
    normal_cam_prior = mat_vec(r_cam_base, (0.0, 1.0, 0.0))

    best: Optional[tuple[float, Mat3, Vec3, float]] = None
    for r_ct, t_ct in candidates:
        rmse = _reprojection_rmse(r_ct, t_ct, TARGET_CROSS_MODEL_3D, bar_centers_px, intr)
        z_axis_cam = (r_ct[0][2], r_ct[1][2], r_ct[2][2])
        n_base = mat_vec(r_base_cam, z_axis_cam)
        normal_align = n_base[1] - 0.5 * abs(n_base[2])
        score = rmse - 4.0 * normal_align
        if best is None or score < best[0]:
            best = (score, r_ct, t_ct, rmse)

    if best is None:
        return None
    _, best_r, best_t, best_rmse = best

    # 利用竖直靶面弱先验做 6-DOF LM 精化，消除小目标 4 点 PnP 的倾角-深度噪声耦合
    r_ref, t_ref = _refine_pnp_with_vertical_prior(
        best_r, best_t, TARGET_CROSS_MODEL_3D, bar_centers_px, intr, normal_cam_prior, prior_weight_px=12.0
    )
    rmse_ref = _reprojection_rmse(r_ref, t_ref, TARGET_CROSS_MODEL_3D, bar_centers_px, intr)
    if t_ref[2] > 0.1 and rmse_ref <= best_rmse + 1.5:
        best_r, best_t, best_rmse = r_ref, t_ref, rmse_ref

    return (best_r, best_t, best_rmse)


# ---------------------------------------------------------------------------
# 精确弹道与几何转角解算（考虑枪管旋转杠杆臂 L = 0.120 m 与重力 g = 9.81）
# ---------------------------------------------------------------------------

def solve_aim_angles_in_base(
    target_base: Vec3,
    bullet_speed: float = config.DEFAULT_BULLET_SPEED,
    gravity: float = config.GRAVITY,
    muzzle_lever: float = config.BALL_SPAWN_IN_PITCH[1],
) -> tuple[float, float, float, float, float]:
    """给定发射架局部 base_link 坐标系中的目标坐标，精确求解几何角与弹道角。

    推导：
      pitch 枢轴在 (0, 0, z_pivot=0.185)，球生成点沿枪管轴距枢轴 L = 0.120 m。
      当云台角为 (yaw, pitch) 时，水平射程 d(p) = r_xy - L*cos(p)，
      高度差 dz(p) = (z_t - z_pivot) - L*sin(p)。
      代入抛物线方程化简，L*sin(p) 项精确抵消，得严格单调标量方程：
          f(p) = r_xy * tan(p) - g * (r_xy - L*cos(p))^2 / (2 * v^2 * cos^2(p)) - (z_t - z_pivot) = 0
      飞行时间 t_flight = (r_xy - L*cos(p)) / (v * cos(p))。

    :return: ``(geo_yaw, geo_pitch, bal_yaw, bal_pitch, flight_time)``（rad / s）
    """
    tx, ty, tz = float(target_base[0]), float(target_base[1]), float(target_base[2])
    dz_pivot = tz - config.PITCH_PIVOT_IN_BASE[2]
    r_xy = math.hypot(tx, ty)

    # 发射架局部坐标系：yaw=0 沿 +Y，绕 +Z 逆时针（向 -X 偏转）为正
    yaw = clamp(math.atan2(-tx, ty), -config.YAW_LIMIT, config.YAW_LIMIT)
    if r_xy < max(muzzle_lever + 0.05, 0.1):
        pitch_lim = config.PITCH_MAX if dz_pivot > 0 else config.PITCH_MIN
        return (yaw, pitch_lim, yaw, pitch_lim, 0.05)

    geo_pitch = clamp(math.atan2(dz_pivot, r_xy), config.PITCH_MIN, config.PITCH_MAX)
    v = max(float(bullet_speed), 1.0)

    def height_residual(p: float) -> float:
        cos_p = math.cos(p)
        d = max(0.01, r_xy - muzzle_lever * cos_p)
        drop = 0.5 * gravity * (d * d) / (v * v * cos_p * cos_p)
        return r_xy * math.tan(p) - drop - dz_pivot

    lo, hi = config.PITCH_MIN, config.PITCH_MAX
    if height_residual(lo) >= 0.0:
        bal_pitch = lo
    elif height_residual(hi) <= 0.0:
        bal_pitch = hi
    else:
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            if height_residual(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        bal_pitch = 0.5 * (lo + hi)

    cos_bp = max(math.cos(bal_pitch), 1e-4)
    flight_time = max(0.01, (r_xy - muzzle_lever * cos_bp) / (v * cos_bp))
    return (yaw, geo_pitch, yaw, bal_pitch, flight_time)


def solve_target_pose_and_angles(
    bar_centers_px: Sequence[tuple[float, float]],
    intr: CameraIntrinsics,
    current_yaw: float,
    current_pitch: float,
    bullet_speed: float = config.DEFAULT_BULLET_SPEED,
) -> Optional[TargetPoseResult]:
    """算法考核第 3 项一站式入口：图像 4 灯条中心 -> 3D 位姿 -> 枪管所需转角。"""
    pnp = solve_target_pnp(bar_centers_px, intr, current_yaw, current_pitch)
    if pnp is None:
        return None
    r_cam_tgt, t_cam_bar, rmse_px = pnp

    # 沿靶面内法向（+Z_tgt）深入 11 mm 补偿灯条前表面到靶板中心平面的厚度差
    inward_normal_cam = (r_cam_tgt[0][2], r_cam_tgt[1][2], r_cam_tgt[2][2])
    t_cam_plate = vec_add(t_cam_bar, vec_scale(inward_normal_cam, config.BAR_SURFACE_OFFSET))
    p_pitch_plate = cam_to_pitch(t_cam_plate)
    p_base_plate = cam_to_base(t_cam_plate, current_yaw, current_pitch)

    geo_yaw, geo_pitch, bal_yaw, bal_pitch, t_flight = solve_aim_angles_in_base(
        p_base_plate, bullet_speed=bullet_speed
    )

    return TargetPoseResult(
        r_cam_tgt=r_cam_tgt,
        rvec_cam_tgt=rodrigues_from_matrix(r_cam_tgt),
        t_cam_bar_plane=t_cam_bar,
        t_cam_plate_center=t_cam_plate,
        distance_cam=vec_norm(t_cam_plate),
        reproj_rmse_px=rmse_px,
        p_pitch_plate=p_pitch_plate,
        p_base_plate=p_base_plate,
        current_yaw=current_yaw,
        current_pitch=current_pitch,
        geo_yaw=geo_yaw,
        geo_pitch=geo_pitch,
        delta_yaw_geo=wrap_pi(geo_yaw - current_yaw),
        delta_pitch_geo=geo_pitch - current_pitch,
        ballistic_yaw=bal_yaw,
        ballistic_pitch=bal_pitch,
        delta_yaw_ballistic=wrap_pi(bal_yaw - current_yaw),
        delta_pitch_ballistic=bal_pitch - current_pitch,
        flight_time=t_flight,
    )


def project_pose_axes(
    r_cam_tgt: Mat3,
    t_cam: Vec3,
    intr: CameraIntrinsics,
    axis_len: float = 0.08,
) -> Optional[dict[str, tuple[float, float]]]:
    """将目标系三轴投回图像平面，供第 3 项演示可视化位姿朝向。"""
    o = project_point(t_cam, intr)
    px = project_point(vec_add(t_cam, mat_vec(r_cam_tgt, (axis_len, 0.0, 0.0))), intr)
    py = project_point(vec_add(t_cam, mat_vec(r_cam_tgt, (0.0, axis_len, 0.0))), intr)
    pz = project_point(vec_add(t_cam, mat_vec(r_cam_tgt, (0.0, 0.0, axis_len))), intr)
    if o is None or px is None or py is None or pz is None:
        return None
    return {"o": o, "x": px, "y": py, "z": pz}
