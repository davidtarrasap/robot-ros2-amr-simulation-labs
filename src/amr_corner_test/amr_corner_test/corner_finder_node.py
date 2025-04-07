import rclpy
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSReliabilityPolicy,
)


from sensor_msgs.msg import LaserScan
from amr_corner_test.corner_finder import CornerFinder
import numpy as np

import traceback


# LiDAR QOS profile
QOS_SENSOR = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
)


class CornerFinderNode(LifecycleNode):
    def __init__(self):
        """Corner finder node initializer."""
        super().__init__("corner_finder")

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Handles a configuring transition.

        Args:
            state: Current lifecycle state.

        """
        self.get_logger().info(
            f"Transitioning from '{state.label}' to 'inactive' state."
        )

        try:
            # Subscribers
            # Synchronize _compute_corners_callback with /odometry and /scan.
            self.create_subscription(
                LaserScan, "scan", self._compute_corners_callback, QOS_SENSOR
            )
            self.corner_finder = CornerFinder(plot=True)

            # TODO: 4.12. Add /pose to the synced subscriptions only if localization is enabled.

        except Exception:
            self.get_logger().error(f"{traceback.format_exc()}")
            return TransitionCallbackReturn.ERROR

        return super().on_configure(state)

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Handles an activating transition.

        Args:
            state: Current lifecycle state.

        """
        self.get_logger().info(f"Transitioning from '{state.label}' to 'active' state.")

        return super().on_activate(state)

    def _compute_corners_callback(
        self,
        scan_msg: LaserScan,
    ):
        """Subscriber callback.

        Args:

            scan_msg: Message containing LiDAR readings.


        """
        ranges = scan_msg.ranges
        ranges = [r if not np.isnan(r) else 0.15 for r in ranges]
        cart_ranges = self._ranges_to_cartesian(ranges)
        self.corner_finder.find_corners_hough(cart_ranges)

    def _ranges_to_cartesian(self, ranges):
        """Convert polar coordinates to cartesian coordinates.

        Args:
            ranges: LiDAR ranges.

        Returns:
            x: x coordinates.
            y: y coordinates.

        """
        angles = np.linspace(0, 2 * np.pi, len(ranges), endpoint=False)
        x = ranges * np.cos(angles + np.pi / 2)
        y = ranges * np.sin(angles + np.pi / 2)
        cart_ranges = np.array([x, y]).T
        return cart_ranges


def main(args=None):
    rclpy.init(args=args)
    corner_finder_node = CornerFinderNode()

    try:
        rclpy.spin(corner_finder_node)
    except KeyboardInterrupt:
        pass

    corner_finder_node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
