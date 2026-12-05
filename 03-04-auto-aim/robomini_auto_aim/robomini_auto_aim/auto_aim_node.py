#!/usr/bin/env python3
"""ROBOMINI 2027 机甲杯自瞄 ROS 2 节点（统一覆盖算法考核第 3 项与第 4 项）。

订阅（仅使用真实机器人与仿真协议允许的传感器/下位机接口，绝不读取 /rune/state 真值）：
- ``/camera/image_raw`` (``sensor_msgs/Image``)
- ``/camera/camera_info`` (``sensor_msgs/CameraInfo``)
- ``/gimbal_to_vision`` (``robomini_interfaces/GimbalToVision``)

发布：
- ``/vision_to_gimbal`` (``robomini_interfaces/VisionToGimbal``)：云台控制/前馈/开火指令
- ``/auto_aim/target_pose`` (``std_msgs/String`` JSON)：第 3 项位姿与转角完整解算数据
- ``/auto_aim/debug_image`` (``sensor_msgs/Image``)：实时标注画面（灯效框、位姿三轴、瞄准点与 HUD）

运行模式参数 ``aim_mode``：
- ``pose_only`` ：第 3 项专项演示模式（实时识别 + PnP 位姿解算 + 计算相对当前枪管转角，下发 mode=0 不动云台）
- ``track_only``：跟踪调试模式（云台闭环跟踪目标，mode=1 不开火）
- ``auto_fire`` ：第 4 项全自动击打模式（全闭环四阶段击打，mode=1/2）
"""

from __future__ import annotations

from collections import deque
import json
import math
import threading
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from robomini_interfaces.msg import GimbalToVision, VisionToGimbal

from . import config
from .detector import RuneDetector
from .pose_solver import (
    CameraIntrinsics,
    base_to_cam,
    project_point,
    project_pose_axes,
    quat_wxyz_to_yaw_pitch,
    solve_target_pose_and_angles,
    wrap_pi,
)
from .predictor import RunePredictor


def _ros_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
    """无需 cv_bridge，直接将常见 ROS Image 编码转换为 OpenCV BGR 图像。"""
    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        row_bytes = int(msg.step)
        arr = buf.reshape((h, row_bytes))[:, : w * 3].reshape((h, w, 3))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == "rgb8" else arr.copy()
    if enc in ("rgba8", "bgra8"):
        row_bytes = int(msg.step)
        arr = buf.reshape((h, row_bytes))[:, : w * 4].reshape((h, w, 4))
        code = cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(arr, code)
    if enc == "mono8":
        row_bytes = int(msg.step)
        arr = buf.reshape((h, row_bytes))[:, :w]
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return None


def _bgr_to_ros_image(bgr: np.ndarray, header) -> Image:
    msg = Image()
    msg.header = header
    msg.height = int(bgr.shape[0])
    msg.width = int(bgr.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(bgr.shape[1] * 3)
    msg.data = bgr.tobytes()
    return msg


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class AutoAimNode(Node):
    """能量机关视觉识别、位姿解算与四阶段全自动自瞄节点。"""

    def __init__(self) -> None:
        super().__init__("robomini_auto_aim")

        self.declare_parameter("side", "blue")
        self.declare_parameter("aim_mode", "auto_fire")   # pose_only / track_only / auto_fire
        self.declare_parameter("show_window", False)
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("system_delay", 0.018)
        self.declare_parameter("fire_cooldown", 0.36)
        self.declare_parameter("fire_tol_deg", 1.6)
        self.declare_parameter("enable_feedforward", True)
        self.declare_parameter("log_pose_period", 0.5)

        self.side = str(self.get_parameter("side").value).strip().lower()
        if self.side not in ("blue", "red"):
            raise RuntimeError(f"side 必须为 'blue' 或 'red'，收到 {self.side!r}")
        self.base_yaw = 0.0 if self.side == "blue" else math.pi

        self.aim_mode = str(self.get_parameter("aim_mode").value).strip().lower()
        if self.aim_mode not in ("pose_only", "track_only", "auto_fire"):
            raise RuntimeError(f"aim_mode 必须为 pose_only/track_only/auto_fire，收到 {self.aim_mode!r}")

        self.show_window = bool(self.get_parameter("show_window").value)
        self.publish_debug_image = bool(self.get_parameter("publish_debug_image").value)
        self.log_pose_period = max(0.05, float(self.get_parameter("log_pose_period").value))

        det_cfg = config.DetectorConfig(team=self.side)
        aim_cfg = config.AimConfig(
            system_delay=float(self.get_parameter("system_delay").value),
            fire_cooldown=float(self.get_parameter("fire_cooldown").value),
            fire_yaw_tol=math.radians(float(self.get_parameter("fire_tol_deg").value)),
            fire_pitch_tol=math.radians(float(self.get_parameter("fire_tol_deg").value)),
            enable_feedforward=bool(self.get_parameter("enable_feedforward").value),
        )
        self.detector = RuneDetector(det_cfg)
        self.predictor = RunePredictor(aim_cfg)

        self.intr = CameraIntrinsics()
        self._has_camera_info = False

        # 云台姿态时间队列：(t_sec, yaw, pitch, bullet_speed)，用于向图像曝光时间戳精确插值
        self._gimbal_buf: deque[tuple[float, float, float, float]] = deque(maxlen=250)
        self._latest_yaw = 0.0
        self._latest_pitch = 0.0
        self._latest_bullet_speed = config.DEFAULT_BULLET_SPEED
        self._last_pose_log_t = -1e9
        self._last_img_t = -1e9
        self._frame_count = 0

        # 订阅与发布：图像订阅严格使用 KEEP_LAST depth=1，绝不积压陈旧帧导致大符滞后
        img_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(CameraInfo, "/camera/camera_info", self._on_camera_info, 10)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self._on_gimbal, 50)
        self.create_subscription(Image, "/camera/image_raw", self._on_image, img_qos)

        self.pub_gimbal = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)
        self.pub_pose_json = self.create_publisher(String, "/auto_aim/target_pose", 10)
        self.pub_debug_img = self.create_publisher(Image, "/auto_aim/debug_image", 1)

        # 主线程异步可视化槽位：当 show_window:=true 时，ROS 回调在子线程以 <3ms 极速跑完控制闭环，
        # Qt5/OpenCV 绘图与 cv2.imshow 在主线程以 ~25 Hz 运行（兼顾 Qt 线程安全与零阻塞自瞄）。
        self._vis_lock = threading.Lock()
        self._vis_payload = None

        self.get_logger().info(
            f"robomini_auto_aim 启动: side={self.side} aim_mode={self.aim_mode} "
            f"show_window={self.show_window} feedforward={aim_cfg.enable_feedforward}"
        )

    def _now_sec(self) -> float:
        return float(self.get_clock().now().nanoseconds) * 1e-9

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if len(msg.k) >= 9 and msg.k[0] > 1.0 and msg.k[4] > 1.0:
            dist = tuple(float(v) for v in msg.d[:5]) if len(msg.d) >= 5 else (0.0, 0.0, 0.0, 0.0, 0.0)
            self.intr = CameraIntrinsics(
                fx=float(msg.k[0]),
                fy=float(msg.k[4]),
                cx=float(msg.k[2]),
                cy=float(msg.k[5]),
                dist_coeffs=dist,
            )
            if not self._has_camera_info:
                self._has_camera_info = True
                self.get_logger().info(
                    f"已接收相机内参: fx={self.intr.fx:.2f}, fy={self.intr.fy:.2f}, "
                    f"cx={self.intr.cx:.1f}, cy={self.intr.cy:.1f}"
                )

    def _on_gimbal(self, msg: GimbalToVision) -> None:
        now = self._now_sec()
        # 优先使用 200 Hz IMU 四元数以消除 20 Hz 关节回传的阶梯滞后；
        # 同时通过与 msg.yaw 比对自动兼容 IMU 预热前 launcher_node 不含 base_yaw 的兜底四元数。
        yaw_joint = float(msg.yaw)
        pitch_joint = float(msg.pitch)
        yaw = yaw_joint
        pitch = pitch_joint
        if len(msg.q) == 4:
            y_world, p_world = quat_wxyz_to_yaw_pitch(msg.q, base_yaw=self.base_yaw)
            y_local, p_local = quat_wxyz_to_yaw_pitch(msg.q, base_yaw=0.0)
            err_world = abs(wrap_pi(y_world - yaw_joint)) + abs(p_world - pitch_joint)
            err_local = abs(wrap_pi(y_local - yaw_joint)) + abs(p_local - pitch_joint)
            if err_world <= err_local and err_world < 0.20:
                yaw, pitch = y_world, p_world
            elif err_local < 0.20:
                yaw, pitch = y_local, p_local

        speed = float(msg.bullet_speed) if msg.bullet_speed > 1.0 else config.DEFAULT_BULLET_SPEED
        self._latest_yaw = yaw
        self._latest_pitch = pitch
        self._latest_bullet_speed = speed
        if self._gimbal_buf and now < self._gimbal_buf[-1][0] - 0.5:
            # 仿真复位导致时钟回退
            self._gimbal_buf.clear()
            self.predictor.reset()
        self._gimbal_buf.append((now, yaw, pitch, speed))

    def _lookup_gimbal_at(self, t_query: float) -> tuple[float, float, float]:
        """在云台姿态时间队列中线性插值出 t_query 时刻的 (yaw, pitch, bullet_speed)。"""
        if not self._gimbal_buf:
            return (self._latest_yaw, self._latest_pitch, self._latest_bullet_speed)
        if t_query <= self._gimbal_buf[0][0]:
            _, y, p, v = self._gimbal_buf[0]
            return (y, p, v)
        if t_query >= self._gimbal_buf[-1][0]:
            _, y, p, v = self._gimbal_buf[-1]
            return (y, p, v)
        # 二分/反向线性搜索（通常就在队列末尾 2~5 帧内）
        buf = self._gimbal_buf
        for i in range(len(buf) - 1, 0, -1):
            t1, y1, p1, v1 = buf[i]
            t0, y0, p0, v0 = buf[i - 1]
            if t0 <= t_query <= t1:
                dt = t1 - t0
                if dt < 1e-6:
                    return (y1, p1, v1)
                alpha = (t_query - t0) / dt
                yaw = wrap_pi(y0 + alpha * wrap_pi(y1 - y0))
                pitch = p0 + alpha * (p1 - p0)
                return (yaw, pitch, v1)
        return (self._latest_yaw, self._latest_pitch, self._latest_bullet_speed)

    def _on_image(self, msg: Image) -> None:
        t_now = self._now_sec()
        t_img = _stamp_to_sec(msg.header.stamp)
        if t_img <= 0.0 or abs(t_now - t_img) > 5.0:
            t_img = t_now

        # 仿真复位时清空预测器历史
        if self._last_img_t > 0.0 and t_img < self._last_img_t - 0.5:
            self.get_logger().info("检测到仿真时间回退，已重置预测器状态")
            self.predictor.reset()
        self._last_img_t = t_img
        self._frame_count += 1

        bgr = _ros_image_to_bgr(msg)
        if bgr is None:
            return

        # 插值出图像曝光时刻的云台姿态（消除高速跟踪时图像与云台时间差导致的位姿抖动）
        yaw_at_img, pitch_at_img, bullet_speed = self._lookup_gimbal_at(t_img)

        # 1) 视觉检测与灯效分类（待激活 / 已激活）
        detections, _ = self.detector.detect(bgr)
        pending_det = next((d for d in detections if d.state == "pending"), None)
        active_dets = [d for d in detections if d.state == "active"]

        # 2) 算法考核第 3 项：PnP 位姿解算 + 枪管转角解算
        pose_res = None
        if pending_det is not None:
            pose_res = solve_target_pose_and_angles(
                bar_centers_px=pending_det.bar_centers_px,
                intr=self.intr,
                current_yaw=yaw_at_img,
                current_pitch=pitch_at_img,
                bullet_speed=bullet_speed,
            )

        # 3) 算法考核第 4 项：多阶段预测、前馈与火控
        aim_cmd = self.predictor.update(
            t_img=t_img,
            t_now=t_now,
            current_yaw=self._latest_yaw,
            current_pitch=self._latest_pitch,
            bullet_speed=bullet_speed,
            pending_pnp_base=pose_res.p_base_plate if pose_res is not None else None,
            pending_center_px=pending_det.center_px if pending_det is not None else None,
            active_centers_px=[d.center_px for d in active_dets],
            intr=self.intr,
            allow_fire=(self.aim_mode == "auto_fire"),
            img_yaw=yaw_at_img,
            img_pitch=pitch_at_img,
        )

        # 4) 发布 /vision_to_gimbal
        out_msg = VisionToGimbal()
        if self.aim_mode == "pose_only":
            out_msg.mode = 0
        elif self.aim_mode == "track_only":
            out_msg.mode = 1 if aim_cmd.mode > 0 else 0
        else:
            out_msg.mode = int(aim_cmd.mode)
        out_msg.yaw = float(aim_cmd.yaw)
        out_msg.yaw_vel = float(aim_cmd.yaw_vel)
        out_msg.yaw_acc = float(aim_cmd.yaw_acc)
        out_msg.pitch = float(aim_cmd.pitch)
        out_msg.pitch_vel = float(aim_cmd.pitch_vel)
        out_msg.pitch_acc = float(aim_cmd.pitch_acc)
        self.pub_gimbal.publish(out_msg)

        # 5) 发布第 3 项结构化 JSON 遥测
        if pose_res is not None:
            payload = {
                "stamp": round(t_img, 4),
                "team": self.side,
                "aim_mode": self.aim_mode,
                "t_cam_m": [round(v, 4) for v in pose_res.t_cam_plate_center],
                "rvec_cam_rad": [round(v, 4) for v in pose_res.rvec_cam_tgt],
                "distance_m": round(pose_res.distance_cam, 4),
                "reproj_rmse_px": round(pose_res.reproj_rmse_px, 3),
                "p_base_m": [round(v, 4) for v in pose_res.p_base_plate],
                "current_deg": [round(math.degrees(pose_res.current_yaw), 2), round(math.degrees(pose_res.current_pitch), 2)],
                "geo_target_deg": [round(math.degrees(pose_res.geo_yaw), 2), round(math.degrees(pose_res.geo_pitch), 2)],
                "delta_geo_deg": [round(math.degrees(pose_res.delta_yaw_geo), 2), round(math.degrees(pose_res.delta_pitch_geo), 2)],
                "ballistic_target_deg": [round(math.degrees(pose_res.ballistic_yaw), 2), round(math.degrees(pose_res.ballistic_pitch), 2)],
                "delta_ballistic_deg": [round(math.degrees(pose_res.delta_yaw_ballistic), 2), round(math.degrees(pose_res.delta_pitch_ballistic), 2)],
                "flight_time_ms": round(pose_res.flight_time * 1000.0, 1),
                "motion_mode": aim_cmd.motion_mode,
                "est_speed_rad_s": round(aim_cmd.est_speed_rad_s, 3),
                "fire_reason": aim_cmd.fire_reason,
            }
            self.pub_pose_json.publish(String(data=json.dumps(payload, ensure_ascii=False)))

            if t_now - self._last_pose_log_t >= self.log_pose_period:
                self._last_pose_log_t = t_now
                self.get_logger().info(
                    f"[Task3/4] t_cam=({pose_res.t_cam_plate_center[0]:+.3f},{pose_res.t_cam_plate_center[1]:+.3f},{pose_res.t_cam_plate_center[2]:.3f})m "
                    f"rmse={pose_res.reproj_rmse_px:.2f}px | "
                    f"dYaw_geo={math.degrees(pose_res.delta_yaw_geo):+.2f}° dPitch_geo={math.degrees(pose_res.delta_pitch_geo):+.2f}° | "
                    f"dYaw_bal={math.degrees(pose_res.delta_yaw_ballistic):+.2f}° dPitch_bal={math.degrees(pose_res.delta_pitch_ballistic):+.2f}° | "
                    f"mode={aim_cmd.motion_mode} spd={aim_cmd.est_speed_rad_s:.2f}rad/s cmd={aim_cmd.fire_reason}"
                )

        # 6) 可视化标注：仅在有订阅者时才序列化发布 debug_image；本地窗口交给后台线程异步渲染，不阻塞控制链路
        need_pub = self.publish_debug_image and self.pub_debug_img.get_subscription_count() > 0
        if need_pub or self.show_window:
            pose_vis = None
            if pose_res is not None:
                axes = project_pose_axes(pose_res.r_cam_tgt, pose_res.t_cam_bar_plane, self.intr)
                if axes is not None:
                    pose_vis = {"axes_2d": axes}

            pred_px = None
            if aim_cmd.predicted_target_base is not None:
                p_cam_pred = base_to_cam(aim_cmd.predicted_target_base, yaw_at_img, pitch_at_img)
                pred_px = project_point(p_cam_pred, self.intr)

            hub_px = None
            if aim_cmd.wheel_center_base is not None:
                hub_cam = base_to_cam(aim_cmd.wheel_center_base, yaw_at_img, pitch_at_img)
                hub_px = project_point(hub_cam, self.intr)

            hud_lines = [
                f"ROBOMINI AutoAim [{self.side.upper()}] mode={self.aim_mode} | motion={aim_cmd.motion_mode} ({aim_cmd.fire_reason})",
                f"Gimbal Now: yaw={math.degrees(self._latest_yaw):+6.2f} deg  pitch={math.degrees(self._latest_pitch):+6.2f} deg  v={bullet_speed:.1f} m/s",
            ]
            if pose_res is not None:
                tc = pose_res.t_cam_plate_center
                hud_lines.append(
                    f"[Task3 Pose] cam=({tc[0]:+.3f}, {tc[1]:+.3f}, {tc[2]:.3f}) m  dist={pose_res.distance_cam:.3f} m  rmse={pose_res.reproj_rmse_px:.2f} px"
                )
                hud_lines.append(
                    f"[Task3 Delta Geo] dYaw={math.degrees(pose_res.delta_yaw_geo):+6.2f} deg  dPitch={math.degrees(pose_res.delta_pitch_geo):+6.2f} deg"
                )
                hud_lines.append(
                    f"[Task3 Delta Bal] dYaw={math.degrees(pose_res.delta_yaw_ballistic):+6.2f} deg  dPitch={math.degrees(pose_res.delta_pitch_ballistic):+6.2f} deg  tof={pose_res.flight_time*1000:.0f} ms"
                )
            else:
                hud_lines.append(f"[Task3 Pose] No PENDING target detected (active={len(active_dets)})")

            if aim_cmd.big_a is not None and aim_cmd.big_omega is not None:
                hud_lines.append(
                    f"[Task4 Pred] spd={aim_cmd.est_speed_rad_s:.2f} rad/s  lead={aim_cmd.total_lead_time*1000:.0f} ms  "
                    f"big(a={aim_cmd.big_a:.3f}, w={aim_cmd.big_omega:.3f})"
                )
            else:
                hud_lines.append(
                    f"[Task4 Pred] spd={aim_cmd.est_speed_rad_s:.2f} rad/s  lead={aim_cmd.total_lead_time*1000:.0f} ms  "
                    f"err=({math.degrees(aim_cmd.yaw_err):+.2f}, {math.degrees(aim_cmd.pitch_err):+.2f}) deg"
                )

            if need_pub:
                vis = self.detector.draw_annotations(
                    bgr,
                    detections=detections,
                    pose_info=pose_vis,
                    predicted_px=pred_px,
                    wheel_center_px=hub_px,
                    hud_lines=hud_lines,
                )
                self.pub_debug_img.publish(_bgr_to_ros_image(vis, msg.header))
                if self.show_window:
                    with self._vis_lock:
                        self._vis_payload = ("ready", vis)
            elif self.show_window:
                with self._vis_lock:
                    self._vis_payload = ("raw", bgr, detections, pose_vis, pred_px, hub_px, hud_lines)

    def render_latest_frame_once(self) -> bool:
        """在主线程渲染最新一帧到 OpenCV Qt5 窗口（返回是否实际刷新了新帧）。"""
        payload = None
        with self._vis_lock:
            if self._vis_payload is not None:
                payload = self._vis_payload
                self._vis_payload = None
        if payload is None:
            cv2.waitKey(15)
            return False
        if payload[0] == "ready":
            vis = payload[1]
        else:
            _, bgr, detections, pose_vis, pred_px, hub_px, hud_lines = payload
            vis = self.detector.draw_annotations(
                bgr,
                detections=detections,
                pose_info=pose_vis,
                predicted_px=pred_px,
                wheel_center_px=hub_px,
                hud_lines=hud_lines,
            )
        cv2.imshow("ROBOMINI AutoAim (Task 3 & Task 4)", vis)
        cv2.waitKey(1)
        return True


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    spin_thread: Optional[threading.Thread] = None
    try:
        node = AutoAimNode()
        if node.show_window:
            # ROS 回调在后台线程运行，主线程专职 Qt5/OpenCV 显示（彻底避免阻塞 /clock 与 /gimbal_to_vision）
            spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
            spin_thread.start()
            while rclpy.ok() and spin_thread.is_alive():
                node.render_latest_frame_once()
                time.sleep(0.03)
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        if spin_thread is not None and spin_thread.is_alive():
            spin_thread.join(timeout=1.5)
        if node is not None:
            if node.show_window:
                cv2.destroyAllWindows()
            node.destroy_node()


if __name__ == "__main__":
    main()
