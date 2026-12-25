"""Publish all valid rectified depth returns for Nav2's local obstacle layer."""

import numpy as np
import message_filters
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


from depth_geometry import project_depth


def decode_depth(image):
    byte_order = ">" if image.is_bigendian else "<"
    if image.encoding == "16UC1":
        dtype, scale = np.dtype(byte_order + "u2"), 0.001
    elif image.encoding == "32FC1":
        dtype, scale = np.dtype(byte_order + "f4"), 1.0
    else:
        raise ValueError(f"지원하지 않는 깊이 인코딩: {image.encoding}")
    if (
        image.width < 1
        or image.height < 1
        or image.step < image.width * dtype.itemsize
        or len(image.data) != image.step * image.height
    ):
        raise ValueError("깊이 이미지 버퍼 크기와 메타데이터가 일치하지 않습니다")
    depth = np.ndarray(
        (image.height, image.width),
        dtype,
        buffer=image.data,
        strides=(image.step, dtype.itemsize),
    )
    return depth.astype(np.float32) * scale


class DepthObstacles(Node):
    def __init__(self):
        super().__init__("lingbot_depth_obstacles")
        self.declare_parameter(
            "depth_topic", "/camera/aligned_depth_to_color/image_raw"
        )
        self.declare_parameter(
            "camera_info_topic", "/camera/aligned_depth_to_color/camera_info"
        )
        self.declare_parameter("points_topic", "/lingbot/live/obstacles")
        self.declare_parameter("sample_stride", 1)
        self.declare_parameter("min_depth", 0.15)
        self.declare_parameter("max_depth", 4.0)
        self.stride = int(self.get_parameter("sample_stride").value)
        self.min_depth = float(self.get_parameter("min_depth").value)
        self.max_depth = float(self.get_parameter("max_depth").value)
        if (
            self.stride < 1
            or not 0 < self.min_depth < self.max_depth
            or not np.isfinite(self.max_depth)
        ):
            raise ValueError("깊이 범위 또는 샘플링 설정이 올바르지 않습니다")
        self.clouds = self.create_publisher(
            PointCloud2,
            self.get_parameter("points_topic").value,
            qos_profile_sensor_data,
        )
        self.depth = message_filters.Subscriber(
            self,
            Image,
            self.get_parameter("depth_topic").value,
            qos_profile=qos_profile_sensor_data,
        )
        self.info = message_filters.Subscriber(
            self,
            CameraInfo,
            self.get_parameter("camera_info_topic").value,
            qos_profile=qos_profile_sensor_data,
        )
        self.sync = message_filters.TimeSynchronizer(
            [self.depth, self.info], queue_size=10
        )
        self.sync.registerCallback(self.publish_obstacles)

    def publish_obstacles(self, image, info):
        try:
            if (
                image.width != info.width
                or image.height != info.height
                or not image.header.frame_id
                or image.header.frame_id != info.header.frame_id
            ):
                raise ValueError(
                    "깊이 영상과 CameraInfo 좌표계 또는 해상도가 일치하지 않습니다"
                )
            projection = np.asarray(info.p).reshape(3, 4)
            fx, fy, cx, cy = (
                projection[0, 0],
                projection[1, 1],
                projection[0, 2],
                projection[1, 2],
            )
            if (
                not np.isfinite(projection).all()
                or min(fx, fy) <= 0
                or np.any(projection[:2, 3])
            ):
                raise ValueError(
                    "카메라 자체 광학 좌표계에 정렬된 정류 깊이와 올바른 P가 필요합니다"
                )
            depth = decode_depth(image)
            points, _, _ = project_depth(
                depth, fx, fy, cx, cy, self.stride, self.min_depth, self.max_depth
            )
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return

        # NumPy serializes contiguous xyz32 directly instead of iterating pixel tuples.
        cloud = PointCloud2()
        cloud.header = image.header
        cloud.height = 1
        cloud.width = len(points)
        cloud.fields = [
            PointField(
                name=axis, offset=4 * index, datatype=PointField.FLOAT32, count=1
            )
            for index, axis in enumerate("xyz")
        ]
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = cloud.width * 12
        cloud.is_dense = True
        cloud.data = points.astype("<f4", copy=False).tobytes()
        self.clouds.publish(cloud)


def main():
    rclpy.init()
    node = DepthObstacles()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
