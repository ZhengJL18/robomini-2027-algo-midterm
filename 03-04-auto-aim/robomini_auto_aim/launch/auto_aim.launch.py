"""一键启动 ROBOMINI 官方仿真 + 自瞄算法节点（支持第 3 项演示与第 4 项四阶段全自动击打）。

用法示例：
  # 1) 第 4 项：无头模式一键跑通四阶段自动击打并输出验收统计
  ros2 launch robomini_auto_aim auto_aim.launch.py

  # 2) 第 4 项：打开 Gazebo GUI 与 OpenCV 实时标注窗（适合录屏提交中期考核视频）
  ros2 launch robomini_auto_aim auto_aim.launch.py gui:=true show_window:=true

  # 3) 第 3 项：仅识别 + PnP 位姿解算 + 枪管所需转角计算（云台保持当前朝向不乱动）
  ros2 launch robomini_auto_aim auto_aim.launch.py aim_mode:=pose_only show_window:=true

  # 4) 切换红方测试
  ros2 launch robomini_auto_aim auto_aim.launch.py side:=red
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim_share = get_package_share_directory("robomini_sim")
    sim_launch = os.path.join(sim_share, "launch", "sim.launch.py")

    args = [
        DeclareLaunchArgument("gui", default_value="false", description="是否打开 Gazebo GUI"),
        DeclareLaunchArgument("render_backend", default_value="auto", description="渲染后端：auto/gpu/cpu"),
        DeclareLaunchArgument("side", default_value="blue", description="控制阵营：blue/red"),
        DeclareLaunchArgument("aim_mode", default_value="auto_fire", description="算法模式：pose_only/track_only/auto_fire"),
        DeclareLaunchArgument("show_window", default_value="false", description="是否弹出 OpenCV 实时标注窗口"),
        DeclareLaunchArgument("auto_advance", default_value="true", description="打完5靶是否自动推进下一阶段"),
        DeclareLaunchArgument("ammo_mode", default_value="unlimited", description="unlimited 或 counting"),
        DeclareLaunchArgument("ammo_quota", default_value="24", description="counting 模式允许发弹量"),
        DeclareLaunchArgument("partition", default_value="robomini", description="GZ_PARTITION 分区名"),
        DeclareLaunchArgument("run_evaluator", default_value="true", description="是否启动四阶段验收监视节点"),
        DeclareLaunchArgument("exit_when_all_passed", default_value="false", description="四阶段全部通关后自动退出监视节点"),
    ]

    sim_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(sim_launch),
        launch_arguments={
            "gui": LaunchConfiguration("gui"),
            "render_backend": LaunchConfiguration("render_backend"),
            "side": LaunchConfiguration("side"),
            "auto_advance": LaunchConfiguration("auto_advance"),
            "ammo_mode": LaunchConfiguration("ammo_mode"),
            "ammo_quota": LaunchConfiguration("ammo_quota"),
            "partition": LaunchConfiguration("partition"),
        }.items(),
    )

    auto_aim_node = Node(
        package="robomini_auto_aim",
        executable="auto_aim_node",
        name="robomini_auto_aim",
        output="screen",
        parameters=[{
            "use_sim_time": True,
            "side": LaunchConfiguration("side"),
            "aim_mode": LaunchConfiguration("aim_mode"),
            "show_window": LaunchConfiguration("show_window"),
        }],
    )

    evaluator_node = Node(
        package="robomini_auto_aim",
        executable="stage_evaluator",
        name="stage_evaluator",
        output="screen",
        condition=IfCondition(LaunchConfiguration("run_evaluator")),
        parameters=[{
            "use_sim_time": True,
            "exit_when_all_passed": LaunchConfiguration("exit_when_all_passed"),
        }],
    )

    return LaunchDescription(args + [sim_include, auto_aim_node, evaluator_node])
