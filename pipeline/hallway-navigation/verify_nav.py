"""Exercise the real Humble costmap on saved hallway frames and a ray-clear probe."""

import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from tf2_ros import TransformBroadcaster

from depth_geometry import project_depth
from hallway_frames import HallwayFrames, SOURCE

OPTICAL = "lingbot_replay_optical"
MAP = "lingbot_replay_map"
BASE = "lingbot_replay_base"


class CostmapVerifier(Node):
    def __init__(self):
        super().__init__("lingbot_hallway_costmap_probe")
        self.depth = self.create_publisher(
            Image, "/lingbot/replay/depth", qos_profile_sensor_data
        )
        self.info = self.create_publisher(
            CameraInfo, "/lingbot/replay/camera_info", qos_profile_sensor_data
        )
        self.grid_sub = self.create_subscription(
            OccupancyGrid, "/costmap/costmap", self.grid_received, 10
        )
        self.cloud_sub = self.create_subscription(
            PointCloud2,
            "/lingbot/replay/obstacles",
            self.cloud_received,
            qos_profile_sensor_data,
        )
        self.transforms = TransformBroadcaster(self)
        self.lifecycle = self.create_client(
            ChangeState, "/costmap/costmap/change_state"
        )
        self.state = self.create_client(GetState, "/costmap/costmap/get_state")
        self.clear = self.create_client(
            ClearEntireCostmap, "/costmap/clear_entirely_costmap"
        )
        self.latest_grid = None
        self.latest_cloud = None
        self.sample = None
        self.timer = self.create_timer(0.05, self.send_sample)

    def grid_received(self, grid):
        self.latest_grid = grid

    def cloud_received(self, cloud):
        self.latest_cloud = cloud

    def send_sample(self):
        if self.sample is None:
            return
        depth, K, pose = self.sample
        timestamp = self.get_clock().now().to_msg()
        optical = TransformStamped()
        optical.header.frame_id, optical.child_frame_id = MAP, OPTICAL
        optical.header.stamp = timestamp
        (
            optical.transform.translation.x,
            optical.transform.translation.y,
            optical.transform.translation.z,
        ) = pose[:3, 3].tolist()
        q = Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()
        (
            optical.transform.rotation.x,
            optical.transform.rotation.y,
            optical.transform.rotation.z,
            optical.transform.rotation.w,
        ) = q
        base = TransformStamped()
        base.header = optical.header
        base.child_frame_id = BASE
        base.transform.translation.x, base.transform.translation.y = pose[
            :2, 3
        ].tolist()
        base.transform.rotation.w = 1.0
        self.transforms.sendTransform([optical, base])

        height, width = depth.shape
        image = Image()
        info = CameraInfo()
        image.header.stamp, image.header.frame_id = timestamp, OPTICAL
        image.height, image.width, image.encoding, image.step = (
            height,
            width,
            "32FC1",
            width * 4,
        )
        image.data = depth.astype("<f4", copy=False).tobytes()
        info.header = image.header
        info.height, info.width = height, width
        info.k = K.astype(float).ravel().tolist()
        info.p = np.column_stack((K, np.zeros(3))).astype(float).ravel().tolist()
        self.info.publish(info)
        self.depth.publish(image)

    def spin_for(self, seconds):
        end = monotonic() + seconds
        while monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.025)

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"Missing ROS service {client.srv_name}")
        future = client.call_async(request)
        deadline = monotonic() + 8
        while not future.done() and monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.025)
        if not future.done():
            raise TimeoutError(client.srv_name)
        return future.result()

    def transition(self, transition):
        response = self.call(
            self.lifecycle, ChangeState.Request(transition=Transition(id=transition))
        )
        if not response.success:
            raise RuntimeError(f"Costmap rejected transition {transition}")

    def grid(self):
        if self.latest_grid is None:
            raise RuntimeError("No OccupancyGrid published by Nav2")
        info = self.latest_grid.info
        return np.asarray(self.latest_grid.data).reshape(
            info.height, info.width
        ).copy(), info


def body_cell_indices(world, info):
    col = np.floor((world[:, 0] - info.origin.position.x) / info.resolution).astype(int)
    row = np.floor((world[:, 1] - info.origin.position.y) / info.resolution).astype(int)
    inside = (col >= 0) & (row >= 0) & (col < info.width) & (row < info.height)
    return np.unique(np.column_stack((row[inside], col[inside])), axis=0)


def cost_at_cells(grid, rows_cols):
    return grid[rows_cols[:, 0], rows_cols[:, 1]]


def main():
    rclpy.init()
    node = CostmapVerifier()
    clip = HallwayFrames()
    static = SOURCE / "masked-corridor.nvblx"
    fingerprint = hashlib.sha256(static.read_bytes()).hexdigest()
    summary = {
        "ros_distro": "humble",
        "nav2_plugin": "nav2_costmap_2d::ObstacleLayer",
        "samples": {},
    }
    try:
        depth = clip.depth(250)
        pose = clip.poses[250]
        calib = clip.intrinsics[250]
        node.sample = np.zeros_like(depth), calib, pose
        state = node.call(node.state, GetState.Request()).current_state.id
        if state == State.PRIMARY_STATE_UNCONFIGURED:
            node.transition(Transition.TRANSITION_CONFIGURE)
            state = State.PRIMARY_STATE_INACTIVE
        if state == State.PRIMARY_STATE_INACTIVE:
            node.transition(Transition.TRANSITION_ACTIVATE)
        node.spin_for(1.0)
        xyz, rr, cc = project_depth(
            depth, calib[0, 0], calib[1, 1], calib[0, 2], calib[1, 2], stride=3
        )
        select = clip.person[250, rr, cc]
        person_world = xyz[select] @ pose[:3, :3].T + pose[:3, 3]
        person_world = person_world[
            (person_world[:, 2] >= -0.65) & (person_world[:, 2] <= 1.50)
        ]

        node.sample = np.where(clip.padded[250], 0, depth), calib, pose
        node.spin_for(0.35)
        node.call(node.clear, ClearEntireCostmap.Request())
        node.spin_for(0.8)
        masked_grid, info = node.grid()
        cells = body_cell_indices(person_world, info)
        masked_marked = cost_at_cells(masked_grid, cells) >= 99
        control_cloud_count = len(
            read_points_numpy(node.latest_cloud, field_names=("x", "y", "z"))
        )

        node.sample = depth, calib, pose
        node.spin_for(0.85)
        live_grid, chosen_info = node.grid()
        full_marked = cost_at_cells(live_grid, cells) >= 99
        marked_new = full_marked & ~masked_marked
        live_cloud_count = len(
            read_points_numpy(node.latest_cloud, field_names=("x", "y", "z"))
        )
        assert live_cloud_count == len(xyz) and live_cloud_count > control_cloud_count
        assert len(cells) >= 10 and np.count_nonzero(marked_new) >= 10
        live_cells = cells[marked_new]
        summary["samples"]["frame_250"] = dict(
            time_sec=50.0,
            projected_person_points_in_height_band=len(person_world),
            expected_person_grid_cells=len(cells),
            marked_masked_control=int(masked_marked.sum()),
            marked_live=int(full_marked.sum()),
            newly_marked=int(marked_new.sum()),
            live_cloud_points=live_cloud_count,
            masked_control_cloud_points=control_cloud_count,
        )

        # Prove ray clearing with the same camera and background newly visible.
        # First discard the real sample's obstacles in this isolated test instance.
        synthetic_pose = np.eye(4, dtype=np.float32)
        synthetic_pose[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        synthetic_pose[1:3, 3] = [0.023, 0.40]
        synthetic_K = np.array([[90, 0, 30], [0, 90, 30], [0, 0, 1]], dtype=np.float64)
        blank = np.zeros((60, 60), dtype=np.float32)
        node.sample = blank, synthetic_K, synthetic_pose
        node.spin_for(0.3)
        node.call(node.clear, ClearEntireCostmap.Request())
        near = blank.copy()
        near[30, 30] = 1.02
        node.sample = near, synthetic_K, synthetic_pose
        node.spin_for(0.6)
        before_clear, synthetic_info = node.grid()
        spot = body_cell_indices(np.array([[1.02, 0.023, 0.40]]), synthetic_info)
        assert len(spot) == 1 and cost_at_cells(before_clear, spot)[0] == 100
        far = blank.copy()
        far[30, 30] = 2.6
        node.sample = far, synthetic_K, synthetic_pose
        node.spin_for(0.7)
        after_clear, _ = node.grid()
        assert cost_at_cells(after_clear, spot)[0] == 0
        summary["samples"]["controlled_ray_clear"] = dict(
            old_obstacle_cost_before=100,
            old_obstacle_cost_after=0,
            depth_before=1.02,
            depth_after=2.6,
            units="preview model units",
        )
        assert hashlib.sha256(static.read_bytes()).hexdigest() == fingerprint
        summary["static_map_sha256_unchanged"] = fingerprint
        here = Path(__file__).resolve().parent
        np.savez_compressed(
            here / "nav2-grid-proof.npz",
            full=live_grid,
            control=masked_grid,
            person_added=live_cells,
            origin=[chosen_info.origin.position.x, chosen_info.origin.position.y],
            resolution=chosen_info.resolution,
        )
        (here / "ros-verification.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2), flush=True)
        node.transition(Transition.TRANSITION_DEACTIVATE)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
