# 2027 年机甲杯机器人对抗赛 · 算法组中期考核仓库

本仓库汇总了算法方向四项中期考核的全部源代码、测试验证套件、容器化复现脚本与技术文档。

- **GitHub 公开仓库**：https://github.com/sujiawei044-create/robomini-2027-midterm
- **官方仿真基线**：https://github.com/tianze-dev/robomini_sim

## 一、四项考核对应清单（满分 70 分）

| 考核项 | 官方题目 | 分值 | 代码目录 | 展示视频 |
|---|---|---:|---|---|
| **第一项** | 识别能量机关“待激活”与“已激活”两种灯效并标注 | 10 | `01-lights/`（单图原型）+ `03-04-auto-aim/robomini_auto_aim/.../detector.py`（旋转/多靶进阶版） | `展示视频/01_第一项_能量机关灯效识别.mp4` |
| **第二项** | 调用相机并实时显示相机画面 | 10 | `02-camera/` | `展示视频/02_第二项_调用相机实时显示.mp4` |
| **第三项** | 解算待激活靶位姿，计算枪管由当前朝向瞄准目标所需转角 | 10 | `03-04-auto-aim/robomini_auto_aim/robomini_auto_aim/pose_solver.py` | `展示视频/03_第三项_目标位姿与枪管转角解算.mp4` |
| **第四项** | 部署至官方仿真 `robomini_sim`，实现四阶段能量机关击打 | 40 | `03-04-auto-aim/robomini_auto_aim/`（含 `predictor.py`、`auto_aim_node.py`） | `展示视频/04_第四项_仿真环境能量机关四阶段全通过.mp4` |

> **严格遵守算法边界**：第 3、4 项主节点 `auto_aim_node` 仅订阅真实传感器/云台协议话题 `/camera/image_raw`、`/camera/camera_info`、`/gimbal_to_vision`，绝不读取 `/rune/state`、`/rune/hit` 等裁判真值。

## 二、快速复现

### 1. 第一项：能量机关灯效识别（C++ / OpenCV）

```bash
cd 01-lights
# 方式 A：CMake（Linux / Windows 通用）
cmake -B build && cmake --build build
./build/single_target target_waiting.png
./build/single_target target_activated.png

# 方式 B：MSYS2 UCRT64（OpenCV 5）
g++ -std=c++17 single_target.cpp -I/ucrt64/include/opencv5 -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o single_target.exe
./single_target.exe target_waiting.png
./single_target.exe target_activated.png
```

### 2. 第二项：相机实时采集显示（C++ / OpenCV）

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
# 在任意安装 Python 3 的环境验证第 3 项 PnP/弹道精度及第 4 项四阶段闭环（需与 robomini_sim 同级目录）
python3 ros2_ws/src/robomini_auto_aim/test/test_offline_pipeline.py
```

## 三、技术文档

完整技术原理、数学推导、实测数据与验收截图见 `docs/2027机甲杯_算法中期考核技术文档.md`（提交包 `技术文档/` 目录同步提供 PDF 精排版版本）。
