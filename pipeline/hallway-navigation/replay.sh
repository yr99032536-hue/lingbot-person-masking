#!/usr/bin/env bash
set -eo pipefail

mode=${1:-full}
case "$mode" in
    full) runner=replay_nav.py ;;
    probe) runner=verify_nav.py ;;
    *) echo "Usage: replay.sh [full|probe]" >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=${LINGBOT_REPLAY_DOMAIN:-97}
export ROS_LOCALHOST_ONLY=1

replay_pids=()
stop_replay() {
    for pid in "${replay_pids[@]}"; do
        kill -INT "$pid" 2>/dev/null || true
    done
    for pid in "${replay_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}
trap stop_replay EXIT

/opt/ros/humble/lib/nav2_costmap_2d/nav2_costmap_2d \
    --ros-args --params-file nav2-local-replay.yaml > nav2-node.log 2>&1 &
replay_pids+=("$!")
/usr/bin/python3 -u depth_obstacles.py --ros-args \
    -p depth_topic:=/lingbot/replay/depth \
    -p camera_info_topic:=/lingbot/replay/camera_info \
    -p points_topic:=/lingbot/replay/obstacles \
    -p sample_stride:=3 > depth-node.log 2>&1 &
replay_pids+=("$!")
/usr/bin/python3 -u "$runner"
