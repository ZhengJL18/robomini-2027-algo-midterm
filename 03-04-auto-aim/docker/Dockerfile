# ROBOMINI 2027 官方仿真与自瞄运行镜像（Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic）
# 基于轻量 ros:jazzy-ros-base，Ubuntu 与 ROS 2 分流至阿里云 + 中科大镜像源并行加速下载。
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# 1) 配置阿里云（Ubuntu）与中科大（ROS 2）双源并关闭 deb-src，单独缓存索引层
RUN sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' /etc/apt/sources.list.d/ubuntu.sources && \
    sed -i 's|Types: deb deb-src|Types: deb|g; s|http://packages.ros.org/ros2/ubuntu|http://mirrors.ustc.edu.cn/ros2/ubuntu|g; s|https://packages.ros.org/ros2/ubuntu|http://mirrors.ustc.edu.cn/ros2/ubuntu|g' /etc/apt/sources.list.d/ros2.sources && \
    apt-get update

# 2) 安装编译工具、OpenCV、Mesa/EGL 与 Gazebo Harmonic 精简套件
RUN apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      git \
      mesa-utils \
      libgl1 \
      libegl1 \
      libgles2 \
      libglx-mesa0 \
      libopengl0 \
      python3-colcon-common-extensions \
      python3-numpy \
      python3-opencv \
      ros-jazzy-ros-gz-bridge \
      ros-jazzy-gz-sim-vendor \
      ros-jazzy-gz-tools-vendor \
      ros-jazzy-gz-transport-vendor \
      ros-jazzy-gz-msgs-vendor \
      ros-jazzy-gz-math-vendor \
      ros-jazzy-gz-common-vendor \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/robomini_sim

RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc \
    && echo "[ -f /workspace/robomini_sim/ros2_ws/install/setup.bash ] && source /workspace/robomini_sim/ros2_ws/install/setup.bash" >> /root/.bashrc

CMD ["bash"]
