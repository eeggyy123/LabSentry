from __future__ import annotations

import json
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from car_vision.junction_roi import ActivationConfig, ROISet, load_roi_yaml
from car_vision.vision_common import ProcessingConfig, analyze_mask, draw_mask_centerline, draw_overlay


class PathPerceptionNode(Node):
    """订阅道路分割 mask，提取中心线并发布 perception_result。

    这是和 robot.py 直接对接的节点：
    - 输入：mono8 道路分割图
    - 输出：std_msgs/String(JSON)

    当前 path_type 优先复用 junction_roi.py 的真值表：
    - straight
    - cross
    - t_bottom / t_right / t_left
    - l_left / l_right
    - blocked / unknown

    如果未提供 roi_yaml，则会回退到 vision_common.py 里的几何规则版 classify_path_type()。
    """

    def __init__(self) -> None:
        super().__init__("path_perception_node")
        self.bridge = CvBridge()

        self.declare_parameter("mask_topic", "/road_mask")
        self.declare_parameter("perception_topic", "perception_result")
        self.declare_parameter("debug_topic", "/car_vision/perception_overlay")
        self.declare_parameter("publish_debug", True)
        self.declare_parameter("roi_yaml", "")
        self.declare_parameter("enter_ratio", 0.6)
        self.declare_parameter("exit_ratio", 0.4)
        self.declare_parameter("threshold_value", 127)

        self.declare_parameter("threshold", 127)
        self.declare_parameter("close_kernel", 5)
        self.declare_parameter("open_kernel", 3)
        self.declare_parameter("min_component_area", 500)
        self.declare_parameter("keep_only_bottom_component", True)
        self.declare_parameter("bottom_touch_margin", 4)
        self.declare_parameter("roi_top_ratio", 0.25)
        self.declare_parameter("row_step", 3)
        self.declare_parameter("max_dx_per_step", 120)
        self.declare_parameter("smooth_penalty", 0.06)
        self.declare_parameter("smooth_window", 11)
        self.declare_parameter("min_points", 12)
        self.declare_parameter("lookahead_ratio", 0.65)
        self.declare_parameter("min_bottom_width_px", 20)
        self.declare_parameter("junction_band_top_ratio", 0.35)
        self.declare_parameter("junction_band_bottom_ratio", 0.60)
        self.declare_parameter("min_branch_width_px", 25)
        self.declare_parameter("min_junction_rows", 4)
        self.declare_parameter("low_confidence_points", 16)

        self.cfg = ProcessingConfig(
            threshold=self.get_parameter("threshold").value, # type: ignore
            close_kernel=self.get_parameter("close_kernel").value, # type: ignore
            open_kernel=self.get_parameter("open_kernel").value, # type: ignore
            min_component_area=self.get_parameter("min_component_area").value, # type: ignore
            keep_only_bottom_component=self.get_parameter("keep_only_bottom_component").value, # type: ignore
            bottom_touch_margin=self.get_parameter("bottom_touch_margin").value, # type: ignore
            roi_top_ratio=self.get_parameter("roi_top_ratio").value, # type: ignore # type: ignore
            row_step=self.get_parameter("row_step").value, # type: ignore
            max_dx_per_step=self.get_parameter("max_dx_per_step").value, # type: ignore
            smooth_penalty=self.get_parameter("smooth_penalty").value, # type: ignore
            smooth_window=self.get_parameter("smooth_window").value, # type: ignore
            min_points=self.get_parameter("min_points").value, # type: ignore
            lookahead_ratio=self.get_parameter("lookahead_ratio").value, # type: ignore
            min_bottom_width_px=self.get_parameter("min_bottom_width_px").value, # type: ignore
            junction_band_top_ratio=self.get_parameter("junction_band_top_ratio").value, # type: ignore
            junction_band_bottom_ratio=self.get_parameter("junction_band_bottom_ratio").value, # type: ignore
            min_branch_width_px=self.get_parameter("min_branch_width_px").value, # type: ignore
            min_junction_rows=self.get_parameter("min_junction_rows").value, # type: ignore
            low_confidence_points=self.get_parameter("low_confidence_points").value, # type: ignore
        )

        # 订阅掩码图
        mask_topic = self.get_parameter("mask_topic").value
        # 发布感知数据
        perception_topic = self.get_parameter("perception_topic").value

        debug_topic = self.get_parameter("debug_topic").value
        self.publish_debug = bool(self.get_parameter("publish_debug").value)

        roi_yaml = str(self.get_parameter("roi_yaml").value)
        self.roi_set: Optional[ROISet] = None
        if roi_yaml:
            self.roi_set = load_roi_yaml(roi_yaml)
            self.get_logger().info(f"Loaded junction ROI yaml: {roi_yaml}")
        else:
            self.get_logger().warning("roi_yaml 未提供，path_type 将回退到旧的几何 junction 规则")

        self.junction_cfg = ActivationConfig(
            enter_ratio=float(self.get_parameter("enter_ratio").value),
            exit_ratio=float(self.get_parameter("exit_ratio").value),
            threshold_value=int(self.get_parameter("threshold_value").value),
        )
        self.prev_active: Optional[dict[str, bool]] = None

        # 实例化 sub/pub
        self.subscription = self.create_subscription(Image, mask_topic, self.mask_callback, 10)
        self.publisher_ = self.create_publisher(String, perception_topic, 10)

        self.debug_publisher = self.create_publisher(Image, debug_topic, 10) if self.publish_debug else None

        self.get_logger().info(
            f"PathPerceptionNode started: mask_topic={mask_topic}, perception_topic={perception_topic}, publish_debug={self.publish_debug}"
        )

    def mask_callback(self, msg: Image) -> None:
        try:
            mask_gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        except Exception as err:
            self.get_logger().warning(f"Failed to convert mask image: {err}")
            return

        stamp = self.get_clock().now().nanoseconds / 1e9

        # 调用核心的分析函数, 包装成 AnalysisArtifacts 然后把分析结果转化为 (dict->)JSON 发布出去
        artifacts = analyze_mask(
            mask_gray,
            self.cfg,
            stamp,
            roi_set=self.roi_set,
            junction_cfg=self.junction_cfg,
            prev_active=self.prev_active,
        )
        if artifacts.junction_result is not None:
            self.prev_active = dict(artifacts.junction_result.active)

        out = String()
        out.data = json.dumps(artifacts.result.__dict__) # 这里只传递知结果，不穿图片等
        self.publisher_.publish(out)

        if self.debug_publisher is not None:
            self.publish_debug_image(mask_gray, artifacts.binary, artifacts.centerline, artifacts.target_point, artifacts.result.path_type, msg.header)

    def publish_debug_image(
        self,
        raw_mask: np.ndarray,
        binary: np.ndarray,
        centerline: np.ndarray,
        target_point: Optional[tuple[int, int]],
        path_type: str,
        header,
    ) -> None:
        mask_vis = draw_mask_centerline(binary, centerline, target_point) # 在掩码图上叠加道路区域、中心线和目标点
        overlay = draw_overlay(raw_mask, binary, centerline, target_point, path_type) # 在原图上叠加道路区域、中心线和目标点
        debug = np.hstack([mask_vis, overlay])
        debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding="bgr8")
        debug_msg.header = header
        self.debug_publisher.publish(debug_msg)


def main() -> None:
    rclpy.init()
    node = PathPerceptionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
