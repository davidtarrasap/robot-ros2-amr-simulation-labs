import numpy as np
import rclpy
import rclpy.logging
import matplotlib.pyplot as plt


class PurePursuit:
    """Class to follow a path using a simple pure pursuit controller."""

    def __init__(self, dt: float, lookahead_distance: float = 0.5):
        """Pure pursuit class initializer.

        Args:
            dt: Sampling period [s].
            lookahead_distance: Distance to the next target point [m].

        """
        self._dt: float = dt
        self._lookahead_distance: float = lookahead_distance
        self._path: list[tuple[float, float]] = []
        self._prepared: bool = False

    def compute_commands(self, x: float, y: float, theta: float) -> tuple[float, float]:
        """Pure pursuit controller implementation.

        Args:
            x: Estimated robot x coordinate [m].
            y: Estimated robot y coordinate [m].
            theta: Estimated robot heading [rad].

        Returns:
            v: Linear velocity [m/s].
            w: Angular velocity [rad/s].

        """
        # TODO: 4.11. Complete the function body with your code (i.e., compute v and w).
        if not self._path:
            v = 0.0
            w = 0.0
        elif not self._prepared:
            target_idx = min(
                2, len(self._path) - 1
            )  # Use point #2 or last point if path is short
            target_point = self._path[target_idx]

            # Calculate angle to target
            beta = np.arctan2(target_point[1] - y, target_point[0] - x)

            # Calculate heading error (normalize between -π and π)
            alpha = (beta - theta) % (2 * np.pi)
            if alpha > np.pi:
                alpha -= 2 * np.pi

            # Alignment threshold
            alignment_threshold = np.radians(5)  # 5 degrees

            if abs(alpha) < alignment_threshold:
                # Robot is aligned with target, start normal path following
                self._prepared = True
                # Continue to path following calculation below
                v = 0.1  # Start with lower speed
                w = 0.0
            else:
                # Robot is not aligned yet, rotate to align
                v = 0.0
                w = 0.5 * alpha  # Proportional control for alignment
                return v, w

        else:
            (x_c, y_c), origin_idx = self._find_closest_point(x, y)

            valid_targets = []
            for px, py in self._path[origin_idx:]:
                beta = np.arctan2(py - y, px - x)
                alpha = (beta - theta + np.pi) % (2*np.pi) - np.pi
                if abs(alpha) <= np.pi/2:
                    valid_targets.append((px, py))
            candidates = valid_targets or self._path[origin_idx:]

            x_l, y_l = min(
                candidates,
                key=lambda p: abs(np.hypot(p[0]-x, p[1]-y) - self._lookahead_distance)
            )



            beta = np.arctan2(y_l - y, x_l - x)
            # plt.clf()
            # plt.plot(x_l, y_l, "ro")
            # plt.plot(x, y, "bo")
            # plt.axis("equal")
            # plt.plot(x_c, y_c, "go")
            # path_x, path_y = zip(*self._path)
            # plt.plot(path_x, path_y, "k-")
            # plt.pause(0.001)

            alpha = (beta - theta) % (2 * np.pi)
            alpha = alpha - (2 * np.pi) if alpha > np.pi else alpha
            l = np.sqrt((x_l - x) ** 2 + (y_l - y) ** 2)
            r = l / (2 * np.sin(alpha))
            if abs(alpha) > np.pi/2:
                v = 0.05               
                w = 0.5 * np.sign(alpha)  # giro más suave
                return v, w
            else:
                v = 0.15
                w = v / r

        return v, w

    @property
    def path(self) -> list[tuple[float, float]]:
        """Path getter."""
        return self._path

    @path.setter
    def path(self, value: list[tuple[float, float]]) -> None:
        """Path setter."""
        self._path = value

    def _find_closest_point(
        self, x: float, y: float
    ) -> tuple[tuple[float, float], int]:
        """Find the closest path point to the current robot pose.

        Args:
            x: Estimated robot x coordinate [m].
            y: Estimated robot y coordinate [m].

        Returns:
            tuple[float, float]: (x, y) coordinates of the closest path point [m].
            int: Index of the path point found.

        """
        # TODO: 4.9. Complete the function body (i.e., find closest_xy and closest_idx).
        closest_xy = min(self._path, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
        closest_idx = self._path.index(closest_xy)

        return closest_xy, closest_idx

    def _find_target_point(
        self, origin_xy: tuple[float, float], origin_idx: int
    ) -> tuple[float, float]:
        """Find the destination path point based on the lookahead distance.

        Args:
            origin_xy: Current location of the robot (x, y) [m].
            origin_idx: Index of the current path point.

        Returns:
            tuple[float, float]: (x, y) coordinates of the target point [m].

        """
        # TODO: 4.10. Complete the function body with your code (i.e., determine target_xy).
        target_xy = min(
            self._path[origin_idx:],
            key=lambda p: abs(
                np.sqrt((p[0] - origin_xy[0]) ** 2 + (p[1] - origin_xy[1]) ** 2)
                - self._lookahead_distance
            ),
        )

        return target_xy
