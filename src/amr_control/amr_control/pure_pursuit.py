import numpy as np
import rclpy
import rclpy.logging
import matplotlib.pyplot as plt


class PurePursuit:
    """
    Pure Pursuit path following algorithm implementation.
    
    This controller takes a path as a sequence of (x,y) waypoints and computes
    velocity commands to steer a robot along the path. The algorithm:
    1. Finds the closest point on the path to the robot's current position
    2. Looks ahead on the path by a specified distance to find a target point
    3. Calculates steering commands to guide the robot toward that target point
    """

    def __init__(self, dt: float, lookahead_distance: float = 0.5) -> None:
        """
        Initialize the Pure Pursuit controller.
        
        Args:
            dt: Control loop time step in seconds
            lookahead_distance: Distance to look ahead on the path for the target point in meters
        """
        self._dt: float = dt
        self._lookahead_distance: float = lookahead_distance
        self._path: list[tuple[float, float]] = []
        self._prepared: bool = False

    def compute_commands(self, x: float, y: float, theta: float) -> tuple[float, float]:
        """
        Calculate velocity commands to follow the path.
        
        This method handles both the initial alignment phase and normal path following:
        - If no path exists, returns zero velocities
        - In the preparation phase, aligns the robot with the path before moving
        - Once aligned, follows the path using the pure pursuit algorithm
        
        Args:
            x: Robot's current x-coordinate in meters
            y: Robot's current y-coordinate in meters
            theta: Robot's current heading angle in radians
            
        Returns:
            tuple containing:
                v: Linear velocity command in m/s
                w: Angular velocity command in rad/s
        """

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
            alpha = (beta - theta + np.pi) % (2 * np.pi) - np.pi
            if alpha > np.pi:
                alpha -= 2 * np.pi

            # Alignment threshold
            alignment_threshold = np.radians(15)  # 5 degrees

            if abs(alpha) < alignment_threshold:
                # Robot is aligned with target, start normal path following
                self._prepared = True
                # Continue to path following calculation below
                v = 0.1  # Start with lower speed
                w = 0.0
            else:
                # Robot is not aligned yet, rotate to align
                v = 0.0
                w = np.clip(3 * alpha, -0.4, 0.4)  # Proportional control for alignment
                return v, w

        else:
            (x_c, y_c), origin_idx = self._find_closest_point(x, y)
            x_l, y_l = self._find_target_point((x_c, y_c), origin_idx)
            beta = np.arctan2(y_l - y, x_l - x)

            alpha = (beta - theta) % (2 * np.pi)
            alpha = alpha - (2 * np.pi) if alpha > np.pi else alpha
            l = np.sqrt((x_l - x) ** 2 + (y_l - y) ** 2)
            r = l / (2 * np.sin(alpha))

            # For the robot to not stay stuck turning in place
            if abs(alpha) > np.pi / 2:
                v = 0.05
                w = 0.5 * np.sign(alpha)
                return v, w

            if abs(r) > 0.15 and abs(alpha) > np.pi / 2:
                v = 0.0
                w = np.sign(alpha)
            else:
                v = 0.15
                w = v / r

        return v, w

    @property
    def path(self) -> list[tuple[float, float]]:
        """
        Get the current path waypoints.
        
        Returns:
            List of (x,y) coordinate tuples representing the path
        """
        return self._path

    @path.setter
    def path(self, value: list[tuple[float, float]]) -> None:
        """
        Set a new path for the controller to follow.
        
        Args:
            value: List of (x,y) coordinate tuples representing the new path
        """
        self._path = value

    def _find_closest_point(
        self, x: float, y: float
    ) -> tuple[tuple[float, float], int]:
        """
        Find the closest point on the path to the robot's current position.
        
        Args:
            x: Robot's current x-coordinate in meters
            y: Robot's current y-coordinate in meters
            
        Returns:
            tuple containing:
                tuple[float, float]: (x,y) coordinates of the closest path point
                int: Index of this point in the path list
        """
        closest_xy = min(self._path, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
        closest_idx = self._path.index(closest_xy)

        return closest_xy, closest_idx

    def _find_target_point(
        self, origin_xy: tuple[float, float], origin_idx: int
    ) -> tuple[float, float]:
        """
        Find the lookahead target point on the path.
        
        Starting from the closest point on the path, searches forward until finding
        a point that is at least lookahead_distance away. Returns the last point in
        the path if no point satisfies the lookahead distance requirement.
        
        Args:
            origin_xy: (x,y) coordinates of the reference point on the path
            origin_idx: Index of the reference point in the path list
            
        Returns:
            tuple[float, float]: (x,y) coordinates of the target lookahead point
        """
        target_xy = self._path[-1]
        for i in self.path[origin_idx:]:
            if (
                np.sqrt((i[0] - origin_xy[0]) ** 2 + (i[1] - origin_xy[1]) ** 2)
                >= self._lookahead_distance
            ):
                target_xy = i
                break

        return target_xy