"""ROBOMINI 2027 机甲杯自瞄系统几何与控制参数配置。

所有物理尺寸均直接核对自组委会官方仿真包 ``robomini_sim``：
- ``assets/models/energy_rune/model.sdf``
- ``assets/models/launcher/model.sdf``
- ``worlds/robomini.sdf``
- ``gz_plugins/src/RobominiSim.cc``
"""

from __future__ import annotations

from dataclasses import dataclass
import math


# ---------------------------------------------------------------------------
# 能量机关几何常量（单位：m / rad）
# ---------------------------------------------------------------------------
TARGET_COUNT: int = 5
TARGET_RADIUS: float = 0.350           # 五靶圆周半径（直径 700 mm）
PLATE_DIAMETER: float = 0.195          # 靶板尺寸（195 mm）
PLATE_THICKNESS: float = 0.022         # 靶板厚度（22 mm）
BALL_RADIUS: float = 0.020             # 乒乓球半径（直径 40 mm）

# 单靶四灯条几何（局部十字结构，见 energy_rune/model.sdf）
# bar_radial_inner / outer 与 bar_tangential_1 / 2 中心距靶心均为 47.5 mm，
# 长边 41 mm 沿径向/切向指向靶心，宽 20 mm，厚 10 mm，中心位于靶板前表面前方 7 mm
# （前表面距靶板中心平面 12 mm，斜视下光学质心约在前方 11 mm 处）。
BAR_CENTER_RADIUS: float = 0.0475      # 灯条中心到单靶中心的距离（m）
BAR_LENGTH: float = 0.041              # 单灯条长边（m）
BAR_WIDTH: float = 0.020               # 单灯条短边（m）
BAR_THICKNESS: float = 0.010           # 单灯条厚度（m）
BAR_SURFACE_OFFSET: float = 0.011      # 灯条成像平面相对靶板中心平面沿法向的前移量（m）

# 旋转规律常量（赛规 5.5 / RobominiSim.cc）
SMALL_RUNE_SPEED: float = math.pi / 3.0       # 小能量机关角速度 π/3 rad/s
BIG_SPEED_SUM: float = 2.090                  # 大能量机关 a + b = 2.090 rad/s
BIG_A_RANGE: tuple[float, float] = (0.780, 1.045)
BIG_OMEGA_RANGE: tuple[float, float] = (1.884, 2.000)


# ---------------------------------------------------------------------------
# 发射架 / 云台 / 相机外参常量（launcher 局部坐标系：X 右、Y 沿枪管前、Z 上）
# ---------------------------------------------------------------------------
# base_link -> yaw_joint(0,0,0.040) -> pitch_joint(0,0,0.145) => pitch 枢轴在 base 系 (0,0,0.185)
PITCH_PIVOT_IN_BASE: tuple[float, float, float] = (0.0, 0.0, 0.185)

# pitch_link 坐标系内：
# - 枪管轴向 = +Y
# - 相机光心位于 (0, 0.036, 0.075)，且光轴与枪管同向（+Z_cv = +Y_pitch, +X_cv = +X_pitch, +Y_cv = -Z_pitch）
# - 枪口 muzzle_link 位于 (0, 0.095, 0)，乒乓球实际在枪口前方 muzzle_offset=0.025 m 处生成
CAM_IN_PITCH: tuple[float, float, float] = (0.0, 0.036, 0.075)
MUZZLE_IN_PITCH: tuple[float, float, float] = (0.0, 0.095, 0.0)
BALL_SPAWN_OFFSET: float = 0.025
BALL_SPAWN_IN_PITCH: tuple[float, float, float] = (
    MUZZLE_IN_PITCH[0],
    MUZZLE_IN_PITCH[1] + BALL_SPAWN_OFFSET,
    MUZZLE_IN_PITCH[2],
)

DEFAULT_BULLET_SPEED: float = 12.0     # m/s
GRAVITY: float = 9.81                  # m/s^2

YAW_LIMIT: float = math.pi / 2.0       # ±90 deg
PITCH_MIN: float = math.radians(-10.0)
PITCH_MAX: float = math.radians(45.0)

# 默认相机内参（1280x720, hfov=1.047198 rad；运行时优先采用 /camera/camera_info）
DEFAULT_IMAGE_WIDTH: int = 1280
DEFAULT_IMAGE_HEIGHT: int = 720
DEFAULT_HFOV: float = 1.047198
DEFAULT_FX: float = (DEFAULT_IMAGE_WIDTH * 0.5) / math.tan(DEFAULT_HFOV * 0.5)
DEFAULT_FY: float = DEFAULT_FX
DEFAULT_CX: float = DEFAULT_IMAGE_WIDTH * 0.5
DEFAULT_CY: float = DEFAULT_IMAGE_HEIGHT * 0.5

# 搜索/巡视时的默认云台朝向：抬高 11° 使整个五靶机关完整处于 36° 垂直视场中央
SEARCH_YAW: float = 0.0
SEARCH_PITCH: float = math.radians(11.0)


@dataclass
class DetectorConfig:
    """灯条分割与靶标几何分组参数。"""

    team: str = "blue"                 # "blue" 或 "red"
    # HSV 粗阈值 + 通道差过滤（适配 Gazebo 发光灯条并抑制场地背景干扰）
    blue_h_min: int = 95
    blue_h_max: int = 135
    blue_s_min: int = 110
    blue_v_min: int = 120
    blue_diff_min: int = 60            # B - R 最小差值

    red_h1_max: int = 14
    red_h2_min: int = 166
    red_s_min: int = 110
    red_v_min: int = 120
    red_diff_min: int = 60             # R - B 最小差值

    # 单灯条几何约束（1280x720 在 1.9 m 处单灯条约 24x12 px，面积约 260 px）
    bar_min_area: float = 45.0
    bar_max_area: float = 2500.0
    bar_min_length: float = 8.0
    bar_max_length: float = 90.0
    bar_min_aspect: float = 1.15       # 长短边比下限（理论 41/20 = 2.05）
    bar_max_aspect: float = 4.5
    bar_min_fill_ratio: float = 0.45   # 轮廓面积 / 旋转外接矩形面积

    # 同靶四灯条（待激活）与双灯条（已激活）配对几何约束
    # 理论 opposite_dist / bar_length = 95 / 41 ≈ 2.32
    pair_min_dist_px: float = 22.0
    pair_max_dist_px: float = 130.0
    pair_len_ratio_max: float = 1.65
    pair_collinear_max_deg: float = 24.0   # 两灯条长轴方向与连心线最大夹角
    pair_axis_align_max_deg: float = 24.0  # 两灯条长轴彼此最大夹角
    cross_center_max_ratio: float = 0.28   # 两组正交对的中点偏差 / 对间距
    cross_ortho_tol_deg: float = 22.0      # 两组对的垂直偏差容限
    cross_span_ratio_max: float = 1.35     # 两组对间距之比上限


@dataclass
class AimConfig:
    """预测与火控参数。"""

    system_delay: float = 0.018        # 额外控制/发射管线延迟估计（s）
    fire_yaw_tol: float = math.radians(1.6)    # 允许开火的 yaw 误差（rad）
    fire_pitch_tol: float = math.radians(1.6)  # 允许开火的 pitch 误差（rad）
    fire_cooldown: float = 0.36        # 连发冷却时间（s，略大于飞行时间 ~0.16s + 判定反馈，节省弹药）
    min_pending_frames: int = 2        # 连续观测到同一待激活靶的最小帧数
    min_moving_track_time: float = 0.22  # 运动模式下开始击发前的最短观测时长（s）
    big_fit_min_duration: float = 0.85 # 启用大符正弦拟合的最短连续历史时长（s）
    static_speed_thresh: float = 0.12  # 低于该角速度（rad/s）视为静止模式
    target_lost_hold_time: float = 0.12  # 丢目标后短时保持上一目标角（s），超时回中心搜索位
    enable_feedforward: bool = True    # 是否向云台发送 yaw_vel/pitch_vel/acc 前馈
    feedforward_vel_limit: float = 3.0 # 前馈角速度限幅（rad/s）
    feedforward_acc_limit: float = 25.0  # 前馈角加速度限幅（rad/s^2）
