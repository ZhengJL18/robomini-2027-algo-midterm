#!/usr/bin/env bash
# ROBOMINI 2027 仿真 + 自瞄一键容器运行脚本（自动适配 docker / podman）
#
# 用法：
#   ./docker/run_sim.sh build            # 构建镜像并编译 gz_plugins + ROS 2 工作区
#   ./docker/run_sim.sh task3            # 运行第 3 项（位姿解算 + 所需转角展示，默认无头）
#   ./docker/run_sim.sh task3 --gui      # 运行第 3 项并弹出 Gazebo GUI 与 OpenCV 实时标注窗
#   ./docker/run_sim.sh task4            # 运行第 4 项（四阶段全自动击打 + 验收监视）
#   ./docker/run_sim.sh task4 --gui      # 运行第 4 项并弹出 Gazebo GUI 与 OpenCV 实时标注窗
#   ./docker/run_sim.sh shell            # 进入容器交互式 ROS 2 Jazzy 终端
#
# 环境变量可选：
#   SIDE=red ./docker/run_sim.sh task4   # 切换红方（默认 blue）
set -euo pipefail

SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${ROBOMINI_IMAGE:-robomini-sim-jazzy:latest}"
SIDE="${SIDE:-blue}"

if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    ENGINE=(docker)
  else
    echo "[提示] 当前终端尚未生效 docker 用户组（注销重登后可免 sudo），自动切换 sudo docker..."
    ENGINE=(sudo docker)
  fi
elif command -v podman >/dev/null 2>&1; then
  ENGINE=(podman)
else
  echo "[错误] 未检测到 docker 或 podman。"
  echo "当前宿主机若为 Ubuntu 26.04，请先安装 Docker（二选一）："
  echo "  sudo apt update && sudo apt install -y docker.io && sudo usermod -aG docker \$USER"
  echo "或安装 Podman（免守护进程）："
  echo "  sudo apt update && sudo apt install -y podman"
  exit 1
fi

CMD="${1:-help}"
shift || true

USE_GUI="false"
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--gui" ]]; then
    USE_GUI="true"
  else
    EXTRA_ARGS+=("$arg")
  fi
done

run_in_container() {
  local inner_cmd="$1"
  local flags=(
    --rm -it
    --net=host
    --ipc=host
    -v "${SIM_ROOT}:/workspace/robomini_sim"
    -w /workspace/robomini_sim
  )
  if [[ -d /dev/dri ]]; then
    flags+=(--device /dev/dri)
  fi
  if [[ "$USE_GUI" == "true" ]]; then
    if command -v xhost >/dev/null 2>&1; then
      xhost +local: >/dev/null 2>&1 || true
    fi
    flags+=(
      -e "DISPLAY=${DISPLAY:-:0}"
      -e "QT_QPA_PLATFORM=xcb"
      -e "QT_X11_NO_MITSHM=1"
      -v /tmp/.X11-unix:/tmp/.X11-unix:rw
    )
    if [[ -n "${XAUTHORITY:-}" && -f "${XAUTHORITY}" ]]; then
      flags+=(
        -e "XAUTHORITY=/tmp/.docker.xauth"
        -v "${XAUTHORITY}:/tmp/.docker.xauth:ro"
      )
    fi
  fi
  "${ENGINE[@]}" run "${flags[@]}" "$IMAGE_NAME" bash -lc "$inner_cmd"
}

case "$CMD" in
  build)
    echo "[1/2] 构建 Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic 镜像: $IMAGE_NAME"
    BUILD_ARGS=(--network=host)
    [[ -n "${http_proxy:-}" ]] && BUILD_ARGS+=(--build-arg "http_proxy=${http_proxy}")
    [[ -n "${https_proxy:-}" ]] && BUILD_ARGS+=(--build-arg "https_proxy=${https_proxy}")
    [[ -n "${HTTP_PROXY:-}" ]] && BUILD_ARGS+=(--build-arg "HTTP_PROXY=${HTTP_PROXY}")
    [[ -n "${HTTPS_PROXY:-}" ]] && BUILD_ARGS+=(--build-arg "HTTPS_PROXY=${HTTPS_PROXY}")
    "${ENGINE[@]}" build "${BUILD_ARGS[@]}" -t "$IMAGE_NAME" -f "$SIM_ROOT/docker/Dockerfile" "$SIM_ROOT"
    echo "[2/2] 在容器内编译 gz_plugins 与 ROS 2 工作区（含 robomini_auto_aim）"
    run_in_container "source /opt/ros/jazzy/setup.bash && ./scripts/build.sh"
    echo "[完成] 构建成功！可运行 ./docker/run_sim.sh task3 或 task4"
    ;;
  task3)
    run_in_container "source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && \
      ros2 launch robomini_auto_aim auto_aim.launch.py side:=${SIDE} aim_mode:=pose_only \
      gui:=${USE_GUI} show_window:=${USE_GUI} run_evaluator:=false ${EXTRA_ARGS[*]:-}"
    ;;
  task4)
    run_in_container "source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && \
      ros2 launch robomini_auto_aim auto_aim.launch.py side:=${SIDE} aim_mode:=auto_fire \
      gui:=${USE_GUI} show_window:=${USE_GUI} run_evaluator:=true ${EXTRA_ARGS[*]:-}"
    ;;
  shell)
    run_in_container "source /opt/ros/jazzy/setup.bash && [ -f ros2_ws/install/setup.bash ] && source ros2_ws/install/setup.bash; exec bash"
    ;;
  *)
    echo "用法: $0 {build|task3|task4|shell} [--gui] [额外 ros2 launch 参数...]"
    exit 1
    ;;
esac
