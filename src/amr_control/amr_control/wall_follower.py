from enum import Enum
import numpy as np
from sensor_msgs.msg import LaserScan


class States(Enum):
    """
    Enumeration of states for the wall follower algorithm.

    FORWARD: Moving forward alongside a wall
    TURNING: Executing a turn to avoid obstacles
    """

    FORWARD = 1
    TURNING = 2


class WallFollower:
    """
    Implements a wall following algorithm for safe environment exploration when pose is unknown.

    The controller uses LiDAR data to detect walls and obstacles, and generates
    appropriate velocity commands to navigate safely through the environment
    without colliding with obstacles.
    """

    def __init__(self, dt: float) -> None:
        """
        Initialize the wall following controller.

        Args:
            dt: Sampling period in seconds
        """
        self._dt: float = dt

        # -- General parameters --
        self._reference_distance: float = None
        self._front_stop_distance: float = 0.1
        self._tol = 0.01
        self._lidar_to_chassis_distance: float = 0.03
        self._angle_turned: float = 0.0
        self._turn_angle_threshold: float = np.pi / 2
        self._extra_margin_multiplier = (
            4.3  # Multiplier for safe front distance after turning
        )

        # -- Parameters to compute w --
        self._w_max: float = 1.0
        self._w_kp: float = 2.0  # 1.5 2.0
        self._w_kd: float = 1.0  # 0.0 1.0
        self._w_ki: float = 0.0
        self._diference_distance_integrated: float = 0.0
        self._earlier_right_distance: float = 0.0
        self._earlier_diference_distance: float = 0.0
        self._w_turn_step: float = 0.75
        self._w_turn_sign: int = 1

        self._parallel_tol_dist: float = 0.008
        self._parallel_tol_area: float = 0.008

        # -- Parameters to compute v --
        self._v_max: float = 0.2
        self._v_kp: float = 0.2
        self._v_kd: float = 0.0
        self._v_ki: float = 0.0
        self._front_distance_integrated: float = 0.0
        self._earlier_front_distance: float = 0.0

        self._state: int = States.FORWARD

    def compute_commands(
        self, scan: LaserScan, z_v: float, z_w: float
    ) -> tuple[float, float]:
        """
        Calculate velocity commands for wall following behavior.

        This method processes LiDAR scan data and determines appropriate linear and
        angular velocities for the robot based on the current state (FORWARD or TURNING).

        Args:
            scan: LaserScan message containing range data and angle information
            z_v: Current linear velocity from odometry in m/s
            z_w: Current angular velocity from odometry in rad/s

        Returns:
            tuple containing:
                v: Linear velocity command in m/s
                w: Angular velocity command in rad/s
        """
        z_scan = scan.ranges
        angle_min = scan.angle_min
        angle_inc = scan.angle_increment
        n = len(z_scan)

        # front, right and left indices
        front_i = 0
        right_i = 3 * n // 4
        left_i = n // 4

        front_distance = z_scan[front_i]
        right_distance = z_scan[right_i]
        left_distance = z_scan[left_i]

        # FORWARD State
        if self._state == States.FORWARD:
            if self._reference_distance is None:
                self._reference_distance = (left_distance + right_distance) / 2

            diference_distance = (
                left_distance - self._reference_distance
                if left_distance < right_distance
                else self._reference_distance - right_distance
            )

            # if collision detected, switch to TURNING
            if (
                front_distance
                < self._reference_distance + self._lidar_to_chassis_distance
            ):
                self._front_stop_distance = front_distance
                self._state = States.TURNING
                self._angle_turned = 0.0
                self._diference_distance_integrated = 0.0
                self._front_distance_integrated = 0.0
                self._earlier_diference_distance = 0.0
                self._earlier_front_distance = 0.0
                self._w_turn_sign = 1 if left_distance > right_distance else -1

        # TURNING State
        if self._state == States.TURNING:
            v = 0.0

            # function to convert a ray index to point (x,y)
            def ray_point(idx):
                i = idx % n
                d = z_scan[i]
                theta = angle_min + i * angle_inc
                return (d * np.cos(theta), d * np.sin(theta))

            p1 = ray_point(front_i - 2)
            p2 = ray_point(front_i)
            p3 = ray_point(front_i + 2)

            w_cand = self._w_turn_sign * self._w_turn_step
            self._angle_turned += abs(w_cand) * self._dt

            # exit if we recover margin+parallelism or turn ≥ threshold
            if (
                front_distance
                > self._extra_margin_multiplier * self._front_stop_distance
                and self.points_paralel_to_axis(p1, p2, p3)
            ) or self._angle_turned >= self._turn_angle_threshold:
                w = 0.0
                self._state = States.FORWARD
                self._reference_distance = None
                self._angle_turned = 0.0
            else:
                w = w_cand

            return v, w

        # -- Calculate w in FORWARD --
        w = max(
            min(
                self._w_kp * diference_distance
                + self._w_kd
                * (diference_distance - self._earlier_diference_distance)
                / self._dt
                + self._w_ki * self._diference_distance_integrated,
                self._w_max,
            ),
            -self._w_max,
        )
        self._diference_distance_integrated += diference_distance * self._dt
        self._earlier_diference_distance = diference_distance
        self._earlier_right_distance = right_distance

        # -- Calculate v in FORWARD --
        v = max(
            min(
                self._v_kp / ((w) ** 2 + 1)
                + self._v_ki * self._front_distance_integrated
                + self._v_kd
                * (self._earlier_front_distance - front_distance)
                / self._dt,
                self._v_max,
            ),
            -self._v_max,
        )
        self._front_distance_integrated += front_distance * self._dt
        self._earlier_front_distance = front_distance

        return v, w

    @staticmethod
    def area(
        a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
    ) -> float:
        """
        Calculate the area of a triangle formed by three points.

        Uses the shoelace formula to calculate the area of the triangle.

        Args:
            a: First point as (x,y) coordinate tuple
            b: Second point as (x,y) coordinate tuple
            c: Third point as (x,y) coordinate tuple

        Returns:
            Area of the triangle in square meters
        """
        return 0.5 * abs(
            a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])
        )

    @staticmethod
    def norm(a: tuple[float, float]) -> float:
        """
        Calculate the Euclidean norm (magnitude) of a 2D vector.

        Args:
            a: Vector as (x,y) coordinate tuple

        Returns:
            The magnitude of the vector
        """
        return (a[0] ** 2 + a[1] ** 2) ** 0.5

    def points_paralel_to_axis(
        self, a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
    ) -> bool:
        """
        Determine if three points are approximately parallel to an axis.

        This method checks two conditions:
        1. The difference in norm between the first and third point is within tolerance
        2. The area of the triangle formed by the three points is within tolerance

        Args:
            a: First point as (x,y) coordinate tuple
            b: Second point as (x,y) coordinate tuple
            c: Third point as (x,y) coordinate tuple

        Returns:
            True if points are approximately parallel to an axis, False otherwise
        """
        if self.norm(a) - self.norm(c) > self._parallel_tol_dist:
            return False
        if self.area(a, b, c) > self._parallel_tol_area:
            return False
        return True
