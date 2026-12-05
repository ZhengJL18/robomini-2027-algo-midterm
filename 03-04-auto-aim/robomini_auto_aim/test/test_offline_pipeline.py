#!/usr/bin/env python3
"""离线闭环验证套件（零 ROS/Gazebo 依赖，严格复刻 RobominiSim.cc 物理与裁判状态机）。

验证范围：
1. 算法考核第 3 项：
   - 蓝/红双方多姿态下的 3D->2D 投影、PnP 位姿解算、厚度偏置补偿、外参变换；
   - 枪管杠杆臂 + 重力弹道转角解算精度（含 1 kHz 抛物线飞行落点检验）；
   - IMU 四元数 <-> 局部 (yaw, pitch) 蓝/红双方往返一致性。
2. 算法考核第 4 项（完全使用官方 robomini_sim.rune_state_machine 与 robomini_sim.geometry）：
   - 1000 Hz 物理步进、RobominiSim.cc 同款前馈伺服 ServoAxis、60 Hz 相机（含 15 ms 管道延迟与 ±0.4 px 像素噪声）；
   - 场景 A：蓝方完整四阶段自动推进（fixed -> random_fixed -> small -> big）；
   - 场景 B：红方完整四阶段自动推进（含大符极限参数 a=1.045, omega=2.000）；
   - 场景 C：无历史冷启动直接进入大能量机关（big, a=1.045, omega=2.000）；
   - 场景 D：小符 -> 大符 -> 小符 -> 大符连续模式切换鲁棒性检验。
"""

from __future__ import annotations

import math
import os
import random
import sys

# 将两个 ROS 2 包源码目录加入路径，无需 colcon 即可在纯 Python 3 下运行
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_SIM_PKG_ROOT = os.path.abspath(os.path.join(_PKG_ROOT, "..", "robomini_sim"))
sys.path.insert(0, _PKG_ROOT)
sys.path.insert(0, _SIM_PKG_ROOT)

from robomini_sim import geometry as sim_geom  # noqa: E402
from robomini_sim.rune_state_machine import (  # noqa: E402
    BIG,
    FIXED,
    RANDOM_FIXED,
    SMALL,
    TARGET_ACTIVE,
    TARGET_PENDING,
    RuneStateMachine,
)

from robomini_auto_aim import config  # noqa: E402
from robomini_auto_aim.pose_solver import (  # noqa: E402
    CameraIntrinsics,
    base_to_cam,
    mat_vec,
    project_point,
    quat_wxyz_to_yaw_pitch,
    r_base_from_pitch,
    solve_target_pose_and_angles,
    vec_add,
    vec_norm,
    vec_sub,
    wrap_pi,
)
from robomini_auto_aim.predictor import RunePredictor  # noqa: E402


def world_to_launcher_base(team: str, p_world: tuple[float, float, float]) -> tuple[float, float, float]:
    """世界系 -> 发射架局部 base_link 系（蓝方原点 (0,-2.07,0.31) yaw=0，红方 (0,+2.07,0.31) yaw=pi）。"""
    rune = sim_geom.RUNES[team]
    lx, ly = rune["launcher_xy"]
    lz = rune["table_z"]
    dx = p_world[0] - lx
    dy = p_world[1] - ly
    dz = p_world[2] - lz
    if team == "blue":
        return (dx, dy, dz)
    return (-dx, -dy, dz)


def launcher_base_to_world(team: str, p_base: tuple[float, float, float]) -> tuple[float, float, float]:
    rune = sim_geom.RUNES[team]
    lx, ly = rune["launcher_xy"]
    lz = rune["table_z"]
    if team == "blue":
        return (lx + p_base[0], ly + p_base[1], lz + p_base[2])
    return (lx - p_base[0], ly - p_base[1], lz + p_base[2])


def project_target_bars(
    team: str,
    target_angle: float,
    yaw: float,
    pitch: float,
    intr: CameraIntrinsics,
    rng: random.Random,
    pixel_noise_std: float = 0.0,
) -> tuple[list[tuple[float, float]], tuple[float, float]] | None:
    """按官方 energy_rune/model.sdf 真实几何将单靶 4 灯条前表面中心投影到 1280x720 相机图像。"""
    cx, cy, cz = sim_geom.target_position(team, target_angle)
    outward_y = -1.0 if team == "blue" else 1.0
    bar_y = cy + outward_y * config.BAR_SURFACE_OFFSET
    r_bar = config.BAR_CENTER_RADIUS

    rad_x, rad_z = math.cos(target_angle), math.sin(target_angle)
    tan_x, tan_z = -math.sin(target_angle), math.cos(target_angle)

    bar_worlds = [
        (cx - r_bar * rad_x, bar_y, cz - r_bar * rad_z),
        (cx + r_bar * rad_x, bar_y, cz + r_bar * rad_z),
        (cx + r_bar * tan_x, bar_y, cz + r_bar * tan_z),
        (cx - r_bar * tan_x, bar_y, cz - r_bar * tan_z),
    ]

    pts: list[tuple[float, float]] = []
    for pw in bar_worlds:
        pb = world_to_launcher_base(team, pw)
        pc = base_to_cam(pb, yaw, pitch)
        uv = project_point(pc, intr)
        if uv is None:
            return None
        u = uv[0] + (rng.gauss(0.0, pixel_noise_std) if pixel_noise_std > 0 else 0.0)
        v = uv[1] + (rng.gauss(0.0, pixel_noise_std) if pixel_noise_std > 0 else 0.0)
        if not (0.0 <= u < config.DEFAULT_IMAGE_WIDTH and 0.0 <= v < config.DEFAULT_IMAGE_HEIGHT):
            return None
        pts.append((u, v))

    # 与 RuneDetector._order_cross_points 保持一致：按图像 atan2(v-vc, u-uc) 升序排列
    uc = sum(p[0] for p in pts) / 4.0
    vc = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - vc, p[0] - uc))
    return ordered, (uc, vc)


def simulate_ball_impact_error(
    team: str,
    yaw: float,
    pitch: float,
    target_world: tuple[float, float, float],
    bullet_speed: float = 12.0,
) -> tuple[float, float]:
    """按 RobominiSim.cc 发射与重力方程积分乒乓球轨迹，返回到达靶面平面时的径向误差（m）与飞行时间（s）。"""
    r_bp = r_base_from_pitch(yaw, pitch)
    spawn_base = vec_add(config.PITCH_PIVOT_IN_BASE, mat_vec(r_bp, config.BALL_SPAWN_IN_PITCH))
    dir_base = mat_vec(r_bp, (0.0, 1.0, 0.0))
    spawn_w = launcher_base_to_world(team, spawn_base)
    dir_w = (dir_base[0], dir_base[1], dir_base[2]) if team == "blue" else (-dir_base[0], -dir_base[1], dir_base[2])

    vx, vy, vz = dir_w[0] * bullet_speed, dir_w[1] * bullet_speed, dir_w[2] * bullet_speed
    target_y = target_world[1]
    t_hit = (target_y - spawn_w[1]) / vy
    hx = spawn_w[0] + vx * t_hit
    hz = spawn_w[2] + vz * t_hit - 0.5 * config.GRAVITY * t_hit * t_hit
    err = math.hypot(hx - target_world[0], hz - target_world[2])
    return err, t_hit


def test_task3_pose_and_angles() -> None:
    print("=== [Test 1] 算法考核第 3 项：PnP 位姿解算 + 外参变换 + 枪管转角精度验证 ===")
    intr = CameraIntrinsics()
    rng = random.Random(42)

    # 1) IMU 四元数往返校验（蓝方 & 红方）
    for team, base_yaw in (("blue", 0.0), ("red", math.pi)):
        for y_true in (-0.4, 0.0, 0.35):
            for p_true in (-0.1, 0.15, 0.4):
                qx, qy, qz, qw = sim_geom.muzzle_quaternion(team, y_true, p_true)
                y_est, p_est = quat_wxyz_to_yaw_pitch((qw, qx, qy, qz), base_yaw=base_yaw)
                assert abs(wrap_pi(y_est - y_true)) < 1e-9, f"{team} yaw mismatch: {y_est} vs {y_true}"
                assert abs(p_est - p_true) < 1e-9, f"{team} pitch mismatch: {p_est} vs {p_true}"
    print("  [PASS] IMU 四元数 <-> 局部 (yaw, pitch) 蓝/红双方误差 < 1e-9 rad")

    # 2) 无噪声与含 ±0.4 px 噪声的 PnP + 弹道解算校验（注：55px 十字在 1.95m 处 0.4px 噪声的
    #    Cramer-Rao 深度标准差约 14mm，120 次采样 3.5σ 最大值约 50~60mm）
    for noise_px, max_pos_err_mm, max_impact_err_mm in ((0.0, 1.0, 2.0), (0.4, 65.0, 6.0)):
        worst_pos = 0.0
        worst_rmse = 0.0
        worst_impact = 0.0
        tested = 0
        for team in ("blue", "red"):
            for hub_angle in (0.0, 0.7, 1.9, 3.5):
                angles = sim_geom.target_angles(team, hub_angle)
                for idx, theta in enumerate(angles):
                    for yaw_now, pitch_now in ((0.0, math.radians(11.0)), (0.12, math.radians(8.0)), (-0.15, math.radians(16.0))):
                        proj = project_target_bars(team, theta, yaw_now, pitch_now, intr, rng, pixel_noise_std=noise_px)
                        assert proj is not None, f"target not in FOV: {team} {idx}"
                        bar_px, _ = proj
                        res = solve_target_pose_and_angles(bar_px, intr, yaw_now, pitch_now, bullet_speed=12.0)
                        assert res is not None, "PnP returned None"

                        true_world = sim_geom.target_position(team, theta)
                        true_base = world_to_launcher_base(team, true_world)
                        pos_err_mm = vec_norm(vec_sub(res.p_base_plate, true_base)) * 1000.0
                        impact_err_m, _ = simulate_ball_impact_error(
                            team, res.ballistic_yaw, res.ballistic_pitch, true_world, bullet_speed=12.0
                        )
                        impact_err_mm = impact_err_m * 1000.0

                        worst_pos = max(worst_pos, pos_err_mm)
                        worst_rmse = max(worst_rmse, res.reproj_rmse_px)
                        worst_impact = max(worst_impact, impact_err_mm)
                        tested += 1

        print(
            f"  [PASS] noise={noise_px:.1f}px ({tested} 组蓝/红工况): "
            f"最大3D位置误差={worst_pos:.2f} mm, 最大重投影RMSE={worst_rmse:.3f} px, "
            f"最大弹道落点误差={worst_impact:.2f} mm (靶半径 117.5 mm)"
        )
        assert worst_pos <= max_pos_err_mm, f"pos err {worst_pos:.2f} mm > {max_pos_err_mm}"
        assert worst_impact <= max_impact_err_mm, f"impact err {worst_impact:.2f} mm > {max_impact_err_mm}"


class OfflineGazeboSim:
    """精确复刻 RobominiSim.cc 伺服、旋转、发射、抛物线飞行与扫掠命中判定的离线仿真器。"""

    def __init__(self, team: str, seed: int, big_a: float | None = None, big_omega: float | None = None) -> None:
        self.team = team
        self.rng = random.Random(seed)
        self.intr = CameraIntrinsics()
        self.sm = RuneStateMachine(
            control_mode="auto",
            ammo_mode="unlimited",
            auto_advance=True,
            big_a=big_a,
            big_omega=big_omega,
            target_base_angles=sim_geom.base_angles_rad(team),
            rng=random.Random(seed + 100),
        )
        self.hub_angle = 0.0
        self.hub_speed = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.yaw_cmd_vel = 0.0
        self.pitch_cmd_vel = 0.0
        self.yaw_target = 0.0
        self.pitch_target = 0.0
        self.yaw_ff_vel = 0.0
        self.pitch_ff_vel = 0.0
        self.yaw_ff_acc = 0.0
        self.pitch_ff_acc = 0.0
        self.last_fire_t = -1e9
        self.balls_fired = 0
        self.flying_balls: list[dict] = []

        # RobominiSim.cc 默认参数
        self.dt = 0.001
        self.gimbal_gain = 12.0
        self.gimbal_tol = math.radians(0.2)
        self.yaw_max_vel = math.radians(180.0)
        self.pitch_max_vel = math.radians(120.0)
        self.accel_limit = 300.0
        self.fire_rate = 3.0
        self.bullet_speed = 12.0
        self.hit_radius = 0.5 * config.PLATE_DIAMETER + config.BALL_RADIUS  # 0.1175 m

    def _servo_axis(self, err: float, vel_ff: float, acc_ff: float, v_max: float, prev_cmd: float) -> float:
        if abs(err) < 0.5 * self.gimbal_tol and abs(vel_ff) < 0.02:
            return 0.0
        target = max(-v_max, min(v_max, self.gimbal_gain * err + vel_ff))
        a_lim = max(abs(acc_ff), self.accel_limit)
        slew = a_lim * self.dt
        cmd = max(prev_cmd - slew, min(prev_cmd + slew, target))
        return max(-v_max, min(v_max, cmd))

    def apply_vision_cmd(self, t: float, cmd) -> None:
        if cmd.mode == 0:
            return
        self.yaw_target = max(-config.YAW_LIMIT, min(config.YAW_LIMIT, cmd.yaw))
        self.pitch_target = max(config.PITCH_MIN, min(config.PITCH_MAX, cmd.pitch))
        self.yaw_ff_vel = cmd.yaw_vel
        self.pitch_ff_vel = cmd.pitch_vel
        self.yaw_ff_acc = cmd.yaw_acc
        self.pitch_ff_acc = cmd.pitch_acc
        if cmd.mode == 2 and (t - self.last_fire_t) >= (1.0 / self.fire_rate) - 1e-9:
            self.last_fire_t = t
            self.balls_fired += 1
            self.sm.on_shot(ball=f"ball_{self.balls_fired:02d}", now=t)
            r_bp = r_base_from_pitch(self.yaw, self.pitch)
            spawn_b = vec_add(config.PITCH_PIVOT_IN_BASE, mat_vec(r_bp, config.BALL_SPAWN_IN_PITCH))
            dir_b = mat_vec(r_bp, (0.0, 1.0, 0.0))
            spawn_w = launcher_base_to_world(self.team, spawn_b)
            dir_w = dir_b if self.team == "blue" else (-dir_b[0], -dir_b[1], dir_b[2])
            self.flying_balls.append({
                "name": f"ball_{self.balls_fired:02d}",
                "pos": list(spawn_w),
                "vel": [dir_w[0] * self.bullet_speed, dir_w[1] * self.bullet_speed, dir_w[2] * self.bullet_speed],
                "launch_t": t,
                "hit": False,
            })

    def step_physics(self, t: float) -> None:
        # 1) 机关转速更新（完全对齐 RobominiSim.cc UpdateRunes）
        snap = self.sm.snapshot()
        mode = snap["mode"]
        if mode == SMALL:
            self.hub_speed = config.SMALL_RUNE_SPEED
        elif mode == BIG:
            a = snap["a"]
            w = snap["omega"]
            t0 = snap["mode_t0"]
            self.hub_speed = a * math.sin(w * (t - t0)) + (config.BIG_SPEED_SUM - a)
        else:
            self.hub_speed = 0.0
        self.hub_angle += self.hub_speed * self.dt
        self.sm.on_plugin_state(hub_angle=self.hub_angle, speed=self.hub_speed, now=t)

        # 2) 云台前馈伺服步进（对齐 RobominiSim.cc ServoAxis）
        self.yaw_cmd_vel = self._servo_axis(
            self.yaw_target - self.yaw, self.yaw_ff_vel, self.yaw_ff_acc, self.yaw_max_vel, self.yaw_cmd_vel
        )
        self.pitch_cmd_vel = self._servo_axis(
            self.pitch_target - self.pitch, self.pitch_ff_vel, self.pitch_ff_acc, self.pitch_max_vel, self.pitch_cmd_vel
        )
        self.yaw = max(-config.YAW_LIMIT, min(config.YAW_LIMIT, self.yaw + self.yaw_cmd_vel * self.dt))
        self.pitch = max(config.PITCH_MIN, min(config.PITCH_MAX, self.pitch + self.pitch_cmd_vel * self.dt))

        # 3) 乒乓球飞行与扫掠靶板命中检测（对齐 RobominiSim.cc DetectHit）
        target_angles = self.sm.target_angles()
        axis = sim_geom.RUNES[self.team]["axis"]
        remaining: list[dict] = []
        for b in self.flying_balls:
            prev = tuple(b["pos"])
            b["vel"][2] -= config.GRAVITY * self.dt
            b["pos"][0] += b["vel"][0] * self.dt
            b["pos"][1] += b["vel"][1] * self.dt
            b["pos"][2] += b["vel"][2] * self.dt
            curr = tuple(b["pos"])

            if not b["hit"]:
                d0 = prev[1] - axis[1]
                d1 = curr[1] - axis[1]
                if (d0 > 0.0 and d1 <= 0.0) or (d0 < 0.0 and d1 >= 0.0):
                    frac = d0 / (d0 - d1)
                    hx = prev[0] + frac * (curr[0] - prev[0])
                    hz = prev[2] + frac * (curr[2] - prev[2])
                    for idx, ang in enumerate(target_angles):
                        tx = axis[0] + config.TARGET_RADIUS * math.cos(ang)
                        tz = axis[2] + config.TARGET_RADIUS * math.sin(ang)
                        if math.hypot(hx - tx, hz - tz) <= self.hit_radius:
                            b["hit"] = True
                            self.sm.on_hit(idx, ball=b["name"], speed=self.bullet_speed, direct=True, stamp=t, now=t)
                            break

            if not b["hit"] and (t - b["launch_t"]) < 1.5 and curr[2] > 0.0:
                remaining.append(b)
        self.flying_balls = remaining


def run_closed_loop_scenario(
    name: str,
    team: str,
    start_mode: str,
    goal_hits: list[int],
    max_time_s: float = 35.0,
    seed: int = 1,
    big_a: float | None = None,
    big_omega: float | None = None,
    pixel_noise_px: float = 0.4,
    pipeline_delay_s: float = 0.015,
) -> dict:
    sim = OfflineGazeboSim(team=team, seed=seed, big_a=big_a, big_omega=big_omega)
    if start_mode != FIXED:
        sim.sm.set_mode(start_mode, a=big_a, omega=big_omega, now=0.0)

    predictor = RunePredictor(config.AimConfig(system_delay=0.015))
    # 模拟真实相机管线：曝光在 t_img，处理完在 t_img + pipeline_delay_s 下发指令
    pending_frames: list[tuple[float, float, float, float, list | None, tuple | None, list]] = []

    next_cam_t = 0.0
    next_tick_t = 0.0
    cam_period = 1.0 / 60.0
    total_steps = int(max_time_s / sim.dt)
    finished_t = max_time_s

    for step in range(total_steps):
        t = step * sim.dt
        sim.step_physics(t)

        # 20 Hz 裁判定时器（3 s 未命中换靶）
        if t >= next_tick_t - 1e-9:
            next_tick_t += 0.05
            sim.sm.tick(t)

        # 60 Hz 相机采样
        if t >= next_cam_t - 1e-9:
            next_cam_t += cam_period
            snap = sim.sm.snapshot()
            t_states = snap["target_states"]
            t_angles = snap["target_angles"]
            pend_bars = None
            pend_center = None
            act_centers: list[tuple[float, float]] = []
            for idx, st in enumerate(t_states):
                if st == TARGET_PENDING:
                    proj = project_target_bars(
                        team, t_angles[idx], sim.yaw, sim.pitch, sim.intr, sim.rng, pixel_noise_std=pixel_noise_px
                    )
                    if proj is not None:
                        pend_bars, pend_center = proj
                elif st == TARGET_ACTIVE:
                    proj = project_target_bars(
                        team, t_angles[idx], sim.yaw, sim.pitch, sim.intr, sim.rng, pixel_noise_std=pixel_noise_px
                    )
                    if proj is not None:
                        act_centers.append(proj[1])
            pending_frames.append((t + pipeline_delay_s, t, sim.yaw, sim.pitch, pend_bars, pend_center, act_centers))

        # 管线延迟到期：执行 PnP + 预测 + 下发云台/开火指令
        while pending_frames and pending_frames[0][0] <= t + 1e-9:
            _, t_img, y_img, p_img, pend_bars, pend_center, act_centers = pending_frames.pop(0)
            pose_res = None
            if pend_bars is not None:
                pose_res = solve_target_pose_and_angles(pend_bars, sim.intr, y_img, p_img, bullet_speed=sim.bullet_speed)
            cmd = predictor.update(
                t_img=t_img,
                t_now=t,
                current_yaw=sim.yaw,
                current_pitch=sim.pitch,
                bullet_speed=sim.bullet_speed,
                pending_pnp_base=pose_res.p_base_plate if pose_res is not None else None,
                pending_center_px=pend_center,
                active_centers_px=act_centers,
                intr=sim.intr,
                allow_fire=True,
                img_yaw=y_img,
                img_pitch=p_img,
            )
            sim.apply_vision_cmd(t, cmd)

        snap = sim.sm.snapshot()
        if all(snap["mode_hits"][i] >= goal_hits[i] for i in range(4)):
            finished_t = t
            break

    snap = sim.sm.snapshot()
    hits = snap["mode_hits"]
    total_valid = sum(hits)
    acc = 100.0 * total_valid / max(sim.balls_fired, 1)
    ok = all(hits[i] >= goal_hits[i] for i in range(4))
    status = "PASS" if ok else "FAIL"
    print(
        f"  [{status}] {name}: time={finished_t:.2f}s | hits(F/RF/S/B)={hits} | "
        f"shots={sim.balls_fired} | acc={acc:.1f}% | score={snap['score']}"
    )
    assert ok, f"Scenario {name} failed: got hits={hits}, goal={goal_hits}"
    return {"hits": hits, "shots": sim.balls_fired, "acc": acc, "time": finished_t, "score": snap["score"]}


def main() -> None:
    test_task3_pose_and_angles()
    print("\n=== [Test 2] 算法考核第 4 项：全闭环四阶段能量机关仿真测试 ===")
    run_closed_loop_scenario(
        name="A. 蓝方全四阶段自动通关 (fixed->random_fixed->small->big)",
        team="blue",
        start_mode=FIXED,
        goal_hits=[5, 5, 5, 5],
        max_time_s=30.0,
        seed=101,
    )
    run_closed_loop_scenario(
        name="B. 红方全四阶段自动通关 (大符极限 a=1.045, w=2.000)",
        team="red",
        start_mode=FIXED,
        goal_hits=[5, 5, 5, 5],
        max_time_s=30.0,
        seed=202,
        big_a=1.045,
        big_omega=2.000,
    )
    run_closed_loop_scenario(
        name="C. 蓝方冷启动直进大能量机关 (无先验圆心, a=1.045, w=2.000)",
        team="blue",
        start_mode=BIG,
        goal_hits=[0, 0, 0, 5],
        max_time_s=15.0,
        seed=303,
        big_a=1.045,
        big_omega=2.000,
    )
    run_closed_loop_scenario(
        name="D. 红方多轮小/大交替切换 (small->big->small->big)",
        team="red",
        start_mode=SMALL,
        goal_hits=[0, 0, 10, 10],
        max_time_s=35.0,
        seed=404,
    )
    print("\nALL OFFLINE TESTS PASSED!")


if __name__ == "__main__":
    main()
