import rclpy
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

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
    """
    ROS2 Lifecycle Node implementing a Wall Following controller.

    This node subscribes to laser scan and odometry data, computes appropriate
    velocity commands for wall following behavior, and publishes them.
    Once the robot is localized, wall following behavior stops.
    """

    def __init__(self) -> None:
        """
        Initialize the Wall Follower node with ROS parameters.
        """
        super().__init__("wall_follower")

        # Parameters
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("enable_localization", False)
        # self._has_path = False
        self._stopped: bool = False

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Configure the node when transitioning from unconfigured to inactive state.

        Sets up subscribers, publishers, and initializes the wall follower controller
        with parameters from the parameter server.

        Args:
            state: Current lifecycle state of the node

        Returns:
            TransitionCallbackReturn: SUCCESS if configuration completes successfully,
                                     ERROR otherwise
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
            # self._path_sub = self.create_subscription(Path, "path", self._path_callback, 10)
            ts = message_filters.ApproximateTimeSynchronizer(
                self._subscribers, queue_size=10, slop=9
            )
            ts.registerCallback(self._compute_commands_callback)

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
        """
        Handle node activation when transitioning from inactive to active state.

        Args:
            state: Current lifecycle state of the node

        Returns:
            TransitionCallbackReturn: Result of the activation transition
        """
        self.get_logger().info(f"Transitioning from '{state.label}' to 'active' state.")

        return super().on_activate(state)

    def _compute_commands_callback(
        self,
        odom_msg: Odometry,
        scan_msg: LaserScan,
        pose_msg: PoseStamped = PoseStamped(),
    ) -> None:
        """
        Process incoming sensor data and compute control commands for wall following.

        This callback combines odometry, LiDAR scans, and optionally pose data to
        determine appropriate velocity commands for wall following behavior.
        The wall follower stops operating once the robot is localized.

        Args:
            odom_msg: Message containing odometry measurements
            scan_msg: Message containing LiDAR readings
            pose_msg: Optional message containing the estimated robot pose and localization status
        """
        # Logic to stop the wall follower when a path is received and to stop the wall follower when the robot is localized.
        if pose_msg.localized:
            return

        if not self._stopped:
            self.get_logger().warn("WallFollower: robot localizado → STOP permanente")
            self._publish_velocity_commands(0.0, 0.0)
            self._stopped = True
            return

        z_v = odom_msg.twist.twist.linear.x
        z_w = odom_msg.twist.twist.angular.z
        v, w = self._wall_follower.compute_commands(scan_msg, z_v, z_w)
        self._publish_velocity_commands(v, w)

    def _publish_velocity_commands(self, v: float, w: float) -> None:
        """
        Publish velocity commands to control the robot.

        Creates and publishes a TwistStamped message with linear and angular
        velocity components.

        Args:
            v: Linear velocity command in meters per second
            w: Angular velocity command in radians per second
        """
        msg = TwistStamped()
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        msg.header.stamp = self.get_clock().now().to_msg()
        self._velocity_message.publish(msg)


def main(args=None) -> None:
    """
    Entry point for the wall follower node.

    Initializes the ROS client library, creates and spins the node,
    and handles shutdown.

    Args:
        args: Command line arguments passed to the ROS client library
    """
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
