# 2027 年机甲杯机器人对抗赛 · 算法组中期考核仓库

本仓库汇总了算法方向四项中期考核的全部源代码、测试验证套件、容器化复现脚本与技术文档（按组委会要求独立管理算法/视觉方向代码，与电控方向分仓）。

- **GitHub 公开仓库**：https://github.com/ZhengJL18/robomini-2027-algo-midterm
- **官方仿真基线**：https://github.com/tianze-dev/robomini_sim

## 一、四项考核对应清单（满分 70 分）

| 考核项 | 官方题目 | 分值 | 代码目录 | 展示视频 |
|---|---|---:|---|---|
| **第一项** | 识别能量机关“待激活”与“已激活”两种灯效并标注 | 10 | `01-lights/`（C++ `single_target.cpp` + 同构 Python `detect_lights.py`，蓝红双色/旋转不变/兼容仿真画面）+ `detector.py`（ROS 2 节点检测器） | `展示视频/01_第一项_能量机关灯效识别.mp4` |
| **第二项** | 调用相机并实时显示相机画面 | 10 | `02-camera/`（C++17 `main.cpp` + `CMakeLists.txt`） | `展示视频/02_第二项_调用相机实时显示.mp4` |
| **第三项** | 解算待激活靶位姿，计算枪管由当前朝向瞄准目标所需转角 | 10 | `03-04-auto-aim/robomini_auto_aim/robomini_auto_aim/pose_solver.py` | `展示视频/03_第三项_目标位姿与枪管转角解算.mp4` |
| **第四项** | 部署至官方仿真 `robomini_sim`，实现四阶段能量机关击打 | 40 | `03-04-auto-aim/robomini_auto_aim/`（含 `predictor.py`、`auto_aim_node.py`） | `展示视频/04_第四项_仿真环境能量机关四阶段全通过.mp4` |

> **严格遵守算法边界**：第 3、4 项主节点 `auto_aim_node` 仅订阅真实传感器/云台协议话题 `/camera/image_raw`、`/camera/camera_info`、`/gimbal_to_vision`，绝不读取 `/rune/state`、`/rune/hit`、`/score` 等裁判真值。

## 二、快速复现

### 1. 第一项：能量机关灯效识别（C++17 / Python + OpenCV）

支持原图纵横比保持、蓝/红双阵营自动或指定识别（`--team=auto|blue|red`）、360° 任意旋转不变及仿真多靶画面背景抑制：

```bash
cd 01-lights

# 方式 A：CMake 编译 C++17 版（Linux / Windows 通用）
cmake -B build && cmake --build build
./build/single_target target_waiting.png result_waiting.png
./build/single_target target_activated.png result_activated.png
./build/single_target ../03-04-auto-aim/live_screenshots/task3_raw.png result_sim_gazebo.png --team=blue

# 方式 B：Python 同构版（免编译，适合快速验证）
python3 detect_lights.py target_waiting.png result_waiting.png
python3 detect_lights.py target_activated.png result_activated.png
python3 detect_lights.py ../03-04-auto-aim/live_screenshots/task3_raw.png result_sim_gazebo.png
```

### 2. 第二项：实机相机实时采集显示（C++17 / OpenCV）

```bash
cd 02-camera
cmake -B build && cmake --build build
./build/robomini_camera 0
```

### 3. 第三、四项：官方仿真 `robomini_sim` 部署与四阶段击打（ROS 2 Jazzy + Gazebo Harmonic）

将 `03-04-auto-aim/robomini_auto_aim` 放入官方仿真仓库 `robomini_sim/ros2_ws/src/`：

```bash
# Ubuntu 24.04 原生环境（ROS 2 Jazzy + Gazebo Harmonic）
git clone https://github.com/tianze-dev/robomini_sim.git
cp -r 03-04-auto-aim/robomini_auto_aim robomini_sim/ros2_ws/src/
cd robomini_sim
source /opt/ros/jazzy/setup.bash
./scripts/build.sh
source ros2_ws/install/setup.bash

# 运行第 3 项（实时 PnP 位姿与枪管转角解算）
ros2 launch robomini_auto_aim auto_aim.launch.py aim_mode:=pose_only gui:=true show_window:=true run_evaluator:=false

# 运行第 4 项（四阶段自动击打，支持 side:=blue 或 side:=red）
ros2 launch robomini_auto_aim auto_aim.launch.py aim_mode:=auto_fire gui:=true show_window:=true
```

> 若宿主机为 Ubuntu 26.04 等非 24.04 系统，可将 `03-04-auto-aim/docker/` 复制到 `robomini_sim/` 根目录，使用 `./docker/run_sim.sh build`、`./docker/run_sim.sh task3 --gui`、`./docker/run_sim.sh task4 --gui` 一键运行。

### 4. 零依赖离线闭环验证

```bash
# 在任意安装 Python 3 + NumPy + OpenCV 的环境验证第 3 项 PnP/弹道精度及第 4 项四阶段闭环（需与 robomini_sim 同级目录）
python3 ros2_ws/src/robomini_auto_aim/test/test_offline_pipeline.py
```

## 三、技术文档

完整技术原理、数学推导、实测数据与验收截图见 `docs/2027机甲杯_算法中期考核技术文档.md`（提交包 `技术文档/` 目录同步提供精排版 PDF 版本）。
