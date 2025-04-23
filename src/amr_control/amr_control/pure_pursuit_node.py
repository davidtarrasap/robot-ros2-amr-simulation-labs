import rclpy
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

from amr_msgs.msg import PoseStamped
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Path

import math
import traceback
from transforms3d.euler import quat2euler

from amr_control.pure_pursuit import PurePursuit


class PurePursuitNode(LifecycleNode):
    """
    ROS2 Lifecycle Node implementing a Pure Pursuit path tracking controller.

    This node subscribes to robot pose and path messages, computes appropriate
    velocity commands using the pure pursuit algorithm, and publishes them.
    """

    def __init__(self) -> None:
        """
        Initialize the Pure Pursuit node with ROS parameters.
        """
        super().__init__("pure_pursuit")

        # Parameters
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("lookahead_distance", 0.2)

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Configure the node when transitioning from unconfigured to inactive state.

        Sets up subscribers, publishers, and initializes the pure pursuit controller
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
            lookahead_distance = (
                self.get_parameter("lookahead_distance")
                .get_parameter_value()
                .double_value
            )

            # Subscribers
            self._subscriber_pose = self.create_subscription(
                PoseStamped, "pose", self._compute_commands_callback, 10
            )
            self._subscriber_path = self.create_subscription(
                Path, "path", self._path_callback, 10
            )

            # Publishers
            self._publisher = self.create_publisher(TwistStamped, "cmd_vel", 10)

            # Attribute and object initializations
            self._pure_pursuit = PurePursuit(dt, lookahead_distance)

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

    def _compute_commands_callback(self, pose_msg: PoseStamped) -> None:
        """
        Process incoming pose messages and compute control commands.

        This callback extracts the robot pose from the message, computes appropriate
        velocity commands using the pure pursuit algorithm, and publishes them.
        Operation starts only when the robot is properly localized.

        Args:
            pose_msg: Message containing the estimated robot pose and localization status
        """
        if pose_msg.localized:
            # Parse pose
            x = pose_msg.pose.position.x
            y = pose_msg.pose.position.y
            quat_w = pose_msg.pose.orientation.w
            quat_x = pose_msg.pose.orientation.x
            quat_y = pose_msg.pose.orientation.y
            quat_z = pose_msg.pose.orientation.z
            _, _, theta = quat2euler((quat_w, quat_x, quat_y, quat_z))
            theta %= 2 * math.pi

            # Execute pure pursuit
            v, w = self._pure_pursuit.compute_commands(x, y, theta)
            self.get_logger().info(f"Commands: v = {v:.3f} m/s, w = {w:+.3f} rad/s")

            # Publish
            self._publish_velocity_commands(v, w)

    def _path_callback(self, path_msg: Path) -> None:
        """
        Process incoming path messages for the pure pursuit controller.

        Extracts position data from the path message and updates the
        controller's internal path representation.

        Args:
            path_msg: Message containing waypoints that form the path to follow
        """
        path = [(pose.pose.position.x, pose.pose.position.y) for pose in path_msg.poses]
        self._pure_pursuit._path = path
        self._pure_pursuit._prepared = False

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
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        self._publisher.publish(msg)


def main(args=None) -> None:
    """
    Entry point for the pure pursuit node.

    Initializes the ROS client library, creates and spins the node,
    and handles shutdown.

    Args:
        args: Command line arguments passed to the ROS client library
    """
    rclpy.init(args=args)
    pure_pursuit_node = PurePursuitNode()

    try:
        rclpy.spin(pure_pursuit_node)
    except KeyboardInterrupt:
        pass

    pure_pursuit_node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
