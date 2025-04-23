import rclpy
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
import rclpy.logging
from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSReliabilityPolicy,
)

import message_filters
from amr_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

import math
import os
import time
import traceback
from transforms3d.euler import euler2quat

from amr_localization.particle_filter import ParticleFilter
from amr_localization.extended_kalman_filter import EKF


class LocalizationNode(LifecycleNode):
    """
    ROS2 Lifecycle Node that implements robot localization using particle filter and EKF.

    This node subscribes to odometry and laser scan data, processes them using either
    a Particle Filter (for global localization) or an EKF (for pose tracking when localized),
    and publishes the estimated robot pose.
    """

    def __init__(self) -> None:
        """
        Initialize the localization node with default parameters.

        Declares all the ROS parameters needed for the localization algorithms.
        """
        super().__init__("particle_filter")

        # Parameters
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("enable_plot", False)
        self.declare_parameter("global_localization", True)
        self.declare_parameter("initial_pose", (0.0, 0.0, math.radians(0)))
        self.declare_parameter("initial_pose_sigma", (0.05, 0.05, math.radians(5)))
        self.declare_parameter("particles_uniform", 1000)
        self.declare_parameter("particles_estimate", 1000)
        self.declare_parameter("sigma_v", 0.1)
        self.declare_parameter("sigma_w", 0.1)
        self.declare_parameter("sigma_z", 0.1)
        self.declare_parameter("steps_btw_sense_updates", 10)
        self.declare_parameter("world", "lab03")

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Configure the node when transitioning from unconfigured to inactive state.

        Retrieves parameters, initializes localization modules (Particle Filter and EKF),
        and sets up publishers and subscribers.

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
            self._enable_plot = (
                self.get_parameter("enable_plot").get_parameter_value().bool_value
            )
            global_localization = (
                self.get_parameter("global_localization")
                .get_parameter_value()
                .bool_value
            )
            initial_pose = tuple(
                self.get_parameter("initial_pose")
                .get_parameter_value()
                .double_array_value.tolist()
            )
            initial_pose_sigma = tuple(
                self.get_parameter("initial_pose_sigma")
                .get_parameter_value()
                .double_array_value.tolist()
            )
            particles_uniform = (
                self.get_parameter("particles_uniform")
                .get_parameter_value()
                .integer_value
            )
            particles_estimate = (
                self.get_parameter("particles_estimate")
                .get_parameter_value()
                .integer_value
            )
            sigma_v = self.get_parameter("sigma_v").get_parameter_value().double_value
            sigma_w = self.get_parameter("sigma_w").get_parameter_value().double_value
            sigma_z = self.get_parameter("sigma_z").get_parameter_value().double_value
            self._steps_btw_sense_updates = (
                self.get_parameter("steps_btw_sense_updates")
                .get_parameter_value()
                .integer_value
            )
            world = self.get_parameter("world").get_parameter_value().string_value

            # Attribute and object initializations
            self._localized = False
            self._steps = 0
            map_path = os.path.realpath(
                os.path.join(os.path.dirname(__file__), "..", "maps", world + ".json")
            )
            self._particle_filter = ParticleFilter(
                dt,
                map_path,
                particle_count_uniform=particles_uniform,
                particle_count_estimate=particles_estimate,
                sigma_v=sigma_v,
                sigma_w=sigma_w,
                sigma_z=sigma_z,
                global_localization=global_localization,
                initial_pose=initial_pose,
                initial_pose_sigma=initial_pose_sigma,
            )
            self._ekf = EKF(
                dt,
                map_path,
                sigma_v=sigma_v,
                sigma_w=sigma_w,
                sigma_z=sigma_z,
                initial_pose=initial_pose,
                initial_pose_sigma=initial_pose_sigma,
            )
            self._active_localization_module = self._particle_filter

            if self._enable_plot:
                self._particle_filter.show("Initialization", save_figure=True)

            # Publishers
            self._pose_publisher = self.create_publisher(PoseStamped, "pose", 10)

            # Subscribers
            scan_qos_profile = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
            )

            self._subscribers: list[message_filters.Subscriber] = []
            self._subscribers.append(
                message_filters.Subscriber(self, Odometry, "odometry")
            )
            self._subscribers.append(
                message_filters.Subscriber(
                    self, LaserScan, "scan", qos_profile=scan_qos_profile
                )
            )

            ts = message_filters.ApproximateTimeSynchronizer(
                self._subscribers, queue_size=10, slop=9
            )
            ts.registerCallback(self._compute_pose_callback)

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

    def _compute_pose_callback(self, odom_msg: Odometry, scan_msg: LaserScan) -> None:
        """
        Process synchronized odometry and laser scan messages to estimate robot pose.

        This callback extracts measurements from incoming messages, executes motion and
        measurement update steps of the active localization module, and publishes the
        resulting pose estimate.

        Args:
            odom_msg: Message containing odometry measurements
            scan_msg: Message containing LiDAR sensor readings
        """
        # Parse measurements
        z_v: float = odom_msg.twist.twist.linear.x
        z_w: float = odom_msg.twist.twist.angular.z
        z_scan: list[float] = scan_msg.ranges

        # Execute particle filter
        self._execute_motion_step(z_v, z_w)
        x_h, y_h, theta_h = self._execute_measurement_step(z_scan)
        self._steps += 1

        # Publish
        self._publish_pose_estimate(x_h, y_h, theta_h)

    def _execute_measurement_step(
        self, z_us: list[float]
    ) -> tuple[float, float, float]:
        """
        Execute and monitor the measurement update (correction) step of the localization module.

        This method performs the correction step at a lower frequency than the motion update to
        save computational resources. It also manages the transition between the Particle Filter
        and EKF based on localization status.

        Args:
            z_us: LiDAR measurements as list of distances in meters

        Returns:
            tuple containing pose estimate (x, y, theta) in [m, m, rad];
            contains infinity values if a valid pose cannot be computed
        """
        pose = (float("inf"), float("inf"), float("inf"))

        if self._localized or not self._steps % self._steps_btw_sense_updates:
            start_time = time.perf_counter()
            self._localized, pose = self._active_localization_module.correct(z_us)
            sense_time = time.perf_counter() - start_time

            self.get_logger().info(f"Sense step time: {sense_time:6.3f} s")

            if self._enable_plot:
                self._active_localization_module.show("Sense", save_figure=True)

            if (
                self._localized
                and self._active_localization_module == self._particle_filter
            ):
                self._active_localization_module = self._ekf
                self._active_localization_module.set_initial_pose(pose)
                self.get_logger().info("Switching to EKF localization module.")
            elif not self._localized and self._active_localization_module == self._ekf:
                self._active_localization_module = self._particle_filter
                self.get_logger().info(
                    "Switching to Particle Filter localization module."
                )

        return pose

    def _execute_motion_step(self, z_v: float, z_w: float) -> None:
        """
        Execute and monitor the motion update (prediction) step of the localization module.

        Updates the robot state estimate using the motion model and control inputs.
        Optionally displays and logs performance metrics.

        Args:
            z_v: Measured linear velocity in meters per second
            z_w: Measured angular velocity in radians per second
        """
        start_time = time.perf_counter()
        self._active_localization_module.move(z_v, z_w)
        move_time = time.perf_counter() - start_time

        self.get_logger().info(f"Move step time: {move_time:7.3f} s")

        if self._enable_plot:
            self._active_localization_module.show("Move", save_figure=True)

    def _publish_pose_estimate(self, x_h: float, y_h: float, theta_h: float) -> None:
        """
        Publish the robot's pose estimate as a PoseStamped message.

        Creates and publishes a message containing the estimated pose and localization status.
        If the robot is not localized, only sets the status flag without valid pose data.

        Args:
            x_h: Estimated x-coordinate in meters
            y_h: Estimated y-coordinate in meters
            theta_h: Estimated heading in radians
        """
        msg = PoseStamped()
        msg.localized = self._localized

        if self._localized:
            msg.pose.position.x = x_h
            msg.pose.position.y = y_h
            w, x, y, z = euler2quat(0.0, 0.0, theta_h)
            msg.pose.orientation.w = w
            msg.pose.orientation.x = x
            msg.pose.orientation.y = y
            msg.pose.orientation.z = z
        msg.header.stamp = self.get_clock().now().to_msg()

        self._pose_publisher.publish(msg)


def main(args=None) -> None:
    """
    Entry point for the localization node.

    Initializes the ROS client library, creates and spins the node,
    and handles shutdown.

    Args:
        args: Command line arguments passed to the ROS client library
    """
    rclpy.init(args=args)
    localization_node = LocalizationNode()

    try:
        rclpy.spin(localization_node)
    except KeyboardInterrupt:
        pass

    localization_node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
