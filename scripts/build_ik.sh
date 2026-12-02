#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
piper_ros_prefix="${PIPER_ROS_PREFIX:-/opt/ros/humble}"
piper_ros_workspace="${PIPER_ROS_WORKSPACE:-$HOME/piper_ws}"
source "$piper_ros_prefix/setup.bash"
if [[ -f "$piper_ros_workspace/install/local_setup.bash" ]]; then
  source "$piper_ros_workspace/install/local_setup.bash"
fi
cmake -S piper_pi05/native -B .build/ik -DCMAKE_BUILD_TYPE=Release
cmake --build .build/ik -j2
