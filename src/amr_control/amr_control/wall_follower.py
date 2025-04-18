from enum import Enum
import numpy as np
import rclpy
import rclpy.logging
from sensor_msgs.msg import LaserScan

class States(Enum):
    FORWARD = 1
    TURNING = 2


class WallFollower:
    """Class to safely explore an environment (without crashing) when the pose is unknown."""

    def __init__(self, dt: float) -> None:
        """Wall following class initializer.

        Args:
            dt: Sampling period [s].

        """
        self._dt: float = dt

        # -- General parameters --
        self._reference_distance: float = None
        self._front_stop_distance: float = 0.1
        self._tol = 0.01
        self._lidar_to_chassis_distance: float = 0.03
        self._lidar_center_offset = 0.0075
        self._angle_turned: float = 0.0
        self._turn_angle_threshold: float = np.pi / 2
        self._extra_margin_multiplier = 4.15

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


    def compute_commands(self, scan: LaserScan, z_v: float, z_w: float) -> tuple[float, float]:
        """Wall following exploration algorithm.

        Args:
            scan: Mensaje LaserScan con rangos y ángulos.
            z_v: Estimación odométrica de velocidad lineal [m/s].
            z_w: Estimación odométrica de velocidad angular [rad/s].

        Returns:
            v: Velocidad lineal [m/s].
            w: Velocidad angular [rad/s].
        """
        z_scan = scan.ranges
        angle_min = scan.angle_min
        angle_inc = scan.angle_increment
        n = len(z_scan)

        # índices frente, derecha e izquierda
        front_i = 0
        right_i = 3*n//4
        left_i  = n//4

        front_distance = z_scan[front_i]
        right_distance = z_scan[right_i]
        left_distance  = z_scan[left_i]

        # Estado FORWARD
        if self._state == States.FORWARD:
            if self._reference_distance is None:
                self._reference_distance = (left_distance + right_distance)/2

            diference_distance = (
                left_distance - self._reference_distance
                if left_distance < right_distance
                else self._reference_distance - right_distance
            )

            # si choca, pasamos a TURNING
            if front_distance < self._reference_distance + self._lidar_to_chassis_distance:
                self._front_stop_distance = front_distance
                self._state = States.TURNING
                self._angle_turned = 0.0
                self._diference_distance_integrated = 0.0
                self._front_distance_integrated   = 0.0
                self._earlier_diference_distance = 0.0
                self._earlier_front_distance     = 0.0
                self._w_turn_sign = (1 if left_distance>right_distance else -1)

        # Estado TURNING
        if self._state == States.TURNING:
            v = 0.0

            # función para convertir un índice de rayo a punto (x,y)
            def ray_point(idx):
                i = idx % n
                d = z_scan[i]
                theta = angle_min + i*angle_inc
                return (d*np.cos(theta), d*np.sin(theta))

            p1 = ray_point(front_i-2)
            p2 = ray_point(front_i)
            p3 = ray_point(front_i+2)

            w_cand = self._w_turn_sign * self._w_turn_step
            self._angle_turned += abs(w_cand)*self._dt

            # salimos si recuperamos margen+paralelismo o giramos ≥ umbral
            if (
                front_distance > self._extra_margin_multiplier*self._front_stop_distance
                and self.points_paralel_to_axis(p1, p2, p3)
            ) or self._angle_turned >= self._turn_angle_threshold:
                w = 0.0
                self._state = States.FORWARD
                self._reference_distance = None
                self._angle_turned = 0.0
            else:
                w = w_cand

            return v, w

        # -- Cálculo de w en FORWARD --
        w = max(
            min(
                self._w_kp * diference_distance
                + self._w_kd * (diference_distance - self._earlier_diference_distance) / self._dt
                + self._w_ki * self._diference_distance_integrated,
                self._w_max,
            ),
            -self._w_max,
        )
        self._diference_distance_integrated += diference_distance * self._dt
        self._earlier_diference_distance = diference_distance
        self._earlier_right_distance = right_distance

        # -- Cálculo de v en FORWARD --
        v = max(
            min(
                self._v_kp / ((w) ** 2 + 1)
                + self._v_ki * self._front_distance_integrated
                + self._v_kd * (self._earlier_front_distance - front_distance) / self._dt,
                self._v_max,
            ),
            -self._v_max,
        )
        self._front_distance_integrated += front_distance * self._dt
        self._earlier_front_distance = front_distance

        return v, w
    # def compute_commands(self, z_scan: list[float], z_v: float, z_w: float) -> tuple[float, float]:
    #     """Wall following exploration algorithm.

    #     Args:
    #         z_scan: Distance from every LiDAR ray to the closest obstacle [m].
    #         z_v: Odometric estimate of the linear velocity of the robot center [m/s].
    #         z_w: Odometric estimate of the angular velocity of the robot center [rad/s].

    #     Returns:
    #         v: Linear velocity [m/s].
    #         w: Angular velocity [rad/s].

    #     """
    #     front_index = 0
    #     right_index = 3 * len(z_scan) // 4
    #     left_index = len(z_scan) // 4
    #     # Get distances
    #     front_distance = z_scan[front_index]
    #     right_distance = z_scan[right_index]
    #     left_distance = z_scan[left_index]

    #     # -- Forward State Logic --
    #     if self._state == States.FORWARD:
    #         # Get diference of side distances

    #         if self._reference_distance is None:
    #             # The reference distance is the average of the left and right distances in the
    #             # first iteration
    #             self._reference_distance = (left_distance + right_distance) / 2

    #         if left_distance < right_distance:
    #             diference_distance = left_distance - self._reference_distance
    #         else:
    #             diference_distance = self._reference_distance - right_distance

    #         # if front_distance < self._reference_distance + self._lidar_to_chassis_distance:
    #         if front_distance < self._front_stop_distance:
    #             # self._front_stop_distance = front_distance
    #             rclpy.logging.get_logger("Wall follower").warn(
    #                 "Change state from FORWARD to TURNING"
    #             )
    #             self._state = States.TURNING

    #             v = 0.0
    #             w = 0.0
    #             self._front_distance_integrated = 0.0
    #             self._diference_distance_integrated = 0.0
    #             self._earlier_front_distance = 0.0
    #             self._earlier_diference_distance = 0.0
    #             self._w_turn_sign = (
    #                 1 if left_distance > right_distance else -1
    #             )  # this will be used in the turning state

    #     # -- Turning State Logic --
    #     if self._state == States.TURNING:
    #         # --- 90 degree turn ---
    #         # v = 0.0
    #         # stop_direction_distance = (
    #         #     right_distance - self._lidar_center_offset
    #         #     if self._w_turn_sign > 0
    #         #     else left_distance
    #         # )
    #         # self._angle_turned += abs(z_w) * self._dt
    #         # if (
    #         #     abs(
    #         #         self._lidar_to_chassis_distance
    #         #         + stop_direction_distance
    #         #         - self._front_stop_distance
    #         #     )
    #         #     < self._tol
    #         # ) and abs(self._angle_turned) > np.pi / 4:

    #         #     w = 0.0
    #         #     self._angle_turned = 0.0
    #         #     self._state = States.FORWARD

    #         # else:
    #         #     w = self._w_turn_sign * self._w_turn_step

    #         # # --- Turn until enough margin in front
    #         # v = 0.0
    #         # # stop_direction_distance = right_distance if self._w_turn_sign > 0 else left_distance
    #         # if front_distance > self._extra_margin_multiplier * self._front_stop_distance:
    #         #     w = 0.0
    #         #     self._state = States.FORWARD
    #         # else:
    #         #     w = self._w_turn_sign * self._w_turn_step

    #         # --- Turn until enough margin in front and pararel front to the robot axis
    #         v = 0.0
    #         # stop_direction_distance = right_distance if self._w_turn_sign > 0 else left_distance
    #         if (
    #             front_distance > self._extra_margin_multiplier * self._front_stop_distance
    #             and self.points_paralel_to_axis(
    #                 z_scan[(front_index - 2) % len(z_scan)],
    #                 z_scan[front_index],
    #                 z_scan[(front_index + 2) % len(z_scan)],
    #             )
    #         ):
    #             rclpy.logging.get_logger("Wall follower").warn(
    #                 "Change state from TURNING to FORWARD"
    #             )
    #             w = 0.0
    #             self._state = States.FORWARD
    #         else:
    #             w = self._w_turn_sign * self._w_turn_step

    #         return v, w

    #     # -- Compute w --
    #     w = max(
    #         min(
    #             self._w_kp * diference_distance
    #             + self._w_kd * (diference_distance - self._earlier_diference_distance) / self._dt
    #             + self._w_ki * self._diference_distance_integrated,
    #             self._w_max,
    #         ),
    #         -self._w_max,
    #     )

    #     self._diference_distance_integrated += diference_distance * self._dt
    #     self._earlier_diference_distance = diference_distance
    #     self._earlier_right_distance = right_distance

    #     # -- Compute v --
    #     v = max(
    #         min(
    #             self._v_kp / ((w) ** 2 + 1)
    #             +
    #             # self._v_kp*front_distance +
    #             self._v_ki * self._front_distance_integrated
    #             + self._v_kd * (self._earlier_front_distance - front_distance) / self._dt,
    #             self._v_max,
    #         ),
    #         -self._v_max,
    #     )
    #     self._front_distance_integrated += front_distance * self._dt
    #     self._earlier_front_distance = front_distance
    #     return v, w

    @staticmethod
    def area(a, b, c):
        return 0.5 * abs(a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))

    @staticmethod
    def norm(a):
        return (a[0] ** 2 + a[1] ** 2) ** 0.5

    def points_paralel_to_axis(self, a, b, c):
        if self.norm(a) - self.norm(c) > self._parallel_tol_dist:
            return False
        if self.area(a, b, c) > self._parallel_tol_area:
            return False
        return True
