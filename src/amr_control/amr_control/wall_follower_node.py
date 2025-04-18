import rclpy
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
from nav_msgs.msg import Path

from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSReliabilityPolicy,
)

import message_filters
from amr_msgs.msg import PoseStamped
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

import traceback

from amr_control.wall_follower import WallFollower

# LiDAR QOS profile
QOS_SENSOR = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
)


class WallFollowerNode(LifecycleNode):
    def __init__(self):
        """Wall follower node initializer."""
        super().__init__("wall_follower")

        # Parameters
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("enable_localization", False)
        self._has_path = False

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Handles a configuring transition.

        Args:
            state: Current lifecycle state.

        """
        self.get_logger().info(
            f"Transitioning from '{state.label}' to 'inactive' state."
        )

        try:
            # Parameters
            dt = self.get_parameter("dt").get_parameter_value().double_value
            enable_localization = (
                self.get_parameter("enable_localization")
                .get_parameter_value()
                .bool_value
            )

            # Subscribers
            # Synchronize _compute_commands_callback with /odometry and /scan.
            self._subscribers: list[message_filters.Subscriber] = []
            # Append as many topics as needed
            self._subscribers.append(
                message_filters.Subscriber(self, Odometry, "odometry", qos_profile=10)
            )
            self._subscribers.append(
                message_filters.Subscriber(
                    self, LaserScan, "scan", qos_profile=QOS_SENSOR
                )
            )
            if enable_localization:
                self._subscribers.append(
                    message_filters.Subscriber(
                        self, PoseStamped, "pose", qos_profile=10
                    )
                )
            self._path_sub = self.create_subscription(Path, "path", self._path_callback, 10)
            ts = message_filters.ApproximateTimeSynchronizer(
                self._subscribers, queue_size=10, slop=9
            )
            ts.registerCallback(self._compute_commands_callback)
            # TODO: 4.12. Add /pose to the synced subscriptions only if localization is enabled.

            # Publishers
            # Create the /cmd_vel velocity commands publisher (TwistStamped message).
            self._velocity_message = self.create_publisher(
                msg_type=TwistStamped, topic="cmd_vel", qos_profile=10
            )

            # Attribute and object initializations
            self._wall_follower = WallFollower(dt)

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

    def _compute_commands_callback(
        self,
        odom_msg: Odometry,
        scan_msg: LaserScan,
        pose_msg: PoseStamped = PoseStamped(),
    ):
        """Subscriber callback. Executes a wall-following controller and publishes v and w commands.

        Ceases to operate once the robot is localized.

        Args:
            odom_msg: Message containing odometry measurements.
            scan_msg: Message containing LiDAR readings.
            pose_msg: Message containing the estimated robot pose.

        """
        # Logic to stop the wall follower when a path is received and to stop the wall follower when the robot is localized.
        #self.get_logger().warn(f"[WF] localized={pose_msg.localized}, has_path={self._has_path}")
        if pose_msg.localized and not self._has_path:
            self.get_logger().info("WallFollower: localizado, esperando ruta...")
            self._publish_velocity_commands(0.0, 0.0)
            return

        # If a path is received, stop the wall follower.
        if self._has_path:
            #self.get_logger().warn("[WF] Ruta recibida — STOP definitivo")
            self._publish_velocity_commands(0.0, 0.0)
            return
        # If the robot is not localized, compute the wall-following commands.
        if not pose_msg.localized:
            z_v = odom_msg.twist.twist.linear.x
            z_w = odom_msg.twist.twist.angular.z
            v, w = self._wall_follower.compute_commands(scan_msg, z_v, z_w)
            self.get_logger().info(f"WF Commands: v = {v:.3f}, w = {w:+.3f}")
            self._publish_velocity_commands(v, w)
        else:
            self._publish_velocity_commands(0.0, 0.0)
        
    def _path_callback(self, path_msg: Path):

        if path_msg.poses:
            self.get_logger().info("Path received: deteniendo wall_follower.")
            self._has_path = True
            self._publish_velocity_commands(0.0, 0.0)

    def _publish_velocity_commands(self, v: float, w: float) -> None:
        """Publishes velocity commands in a geometry_msgs.msg.TwistStamped message.

        Args:
            v: Linear velocity command [m/s].
            w: Angular velocity command [rad/s].

        """
        msg = TwistStamped()
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        msg.header.stamp = self.get_clock().now().to_msg()
        self._velocity_message.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    wall_follower_node = WallFollowerNode()

    try:
        rclpy.spin(wall_follower_node)
    except KeyboardInterrupt:
        pass

    wall_follower_node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
