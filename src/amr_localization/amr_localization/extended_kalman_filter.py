from amr_localization.localization_module import LocalizationModule
import numpy as np
from amr_localization.maps import Map
import matplotlib.pyplot as plt
import os
import datetime
import pytz
from matplotlib.patches import Ellipse


class EKF(LocalizationModule):
    """
    Extended Kalman Filter implementation for robot localization.
    
    This class implements the EKF algorithm for robot localization using LiDAR sensor data.
    It maintains and updates the robot's position estimate and uncertainty represented
    as a covariance matrix.
    """

    def __init__(
        self,
        dt: float,
        map_path: str,
        sigma_v: float = 0.05,
        sigma_w: float = 0.1,
        sigma_z: float = 0.2,
        sensor_range_max: float = 8.0,
        sensor_range_min: float = 0.16,
        initial_pose: tuple[float, float, float] = (
            float("nan"),
            float("nan"),
            float("nan"),
        ),
        initial_pose_sigma: tuple[float, float, float] = (
            float("nan"),
            float("nan"),
            float("nan"),
        ),
    ):
        """
        Initialize the Extended Kalman Filter.
        
        Args:
            dt: Time step in seconds
            map_path: Path to the map file
            sigma_v: Standard deviation of linear velocity noise
            sigma_w: Standard deviation of angular velocity noise
            sigma_z: Standard deviation of sensor measurement noise
            sensor_range_max: Maximum sensing range in meters
            sensor_range_min: Minimum sensing range in meters
            initial_pose: Initial robot pose as (x, y, theta) in [m, m, rad]
            initial_pose_sigma: Initial pose uncertainty as (σx, σy, σθ) in [m, m, rad]
        """
        super().__init__()
        self._pose = initial_pose
        self.dt = dt
        self.sigma_v = sigma_v
        self.sigma_w = sigma_w
        self.sigma_z = sigma_z
        self._sensor_range_max = sensor_range_max
        self._sensor_range_min = sensor_range_min
        self.initial_pose_sigma = initial_pose_sigma
        self._pose_sigma = np.array(
            [
                [sigma_v**2, 0, 0],
                [0, sigma_v**2, 0],
                [0, 0, sigma_w**2],
            ]
        )
        self._earlier_timestamp = None
        self._map = Map.get_instance(
            map_path,
            self._sensor_range_max,
            self._sensor_range_min,
            compiled_intersect=True,
            use_regions=False,
            safety_distance=0.08,
        )

        self._figure, self._axes = plt.subplots(1, 1, figsize=(7, 7))
        self._timestamp = datetime.datetime.now(
            pytz.timezone("Europe/Madrid")
        ).strftime("%Y-%m-%d_%H-%M-%S")
        self._npoints = 24
        self._window = 3
        self._iteration = 0

    def set_initial_pose(self, initial_pose: tuple[float, float, float]) -> None:
        """
        Set the initial pose of the robot.
        
        Args:
            initial_pose: Initial robot pose as (x, y, theta) in [m, m, rad]
        """
        self._pose = initial_pose

    def move(self, z_v: float, z_w: float) -> None:
        """
        Execute the prediction step of the EKF.
        
        Updates the robot's state estimate based on motion model and control inputs,
        and increases the state uncertainty according to the process noise model.
        
        Args:
            z_v: Measured linear velocity in m/s
            z_w: Measured angular velocity in rad/s
        """
        self._iteration += 1

        if any(np.isnan(p) for p in self._pose):
            return

        # Extract current state
        x, y, theta = self._pose

        # Step 1: Predict new state
        angular_scale = 1  # Tune this value based on observation (0.8-0.9 range)
        theta_new = self.wrap2pi(theta + z_w * self.dt * angular_scale)
        # if abs(z_w) < 0.01:
        if abs(z_w) < 0.01 or abs(z_v) < 0.01:  # Almost straight or stopped
            x_new = x + z_v * self.dt * np.cos(theta)
            y_new = y + z_v * self.dt * np.sin(theta)
            G = np.array(
                [
                    [1, 0, -z_v * self.dt * np.sin(theta)],
                    [0, 1, z_v * self.dt * np.cos(theta)],
                    [0, 0, 1],
                ]
            )
        else:  # Arc motion
            x_new = x + (z_v / z_w) * (np.sin(theta_new) - np.sin(theta))
            y_new = y + (z_v / z_w) * (-np.cos(theta_new) + np.cos(theta))
            G = np.array(
                [
                    [1, 0, (z_v / z_w) * (np.cos(theta_new) - np.cos(theta))],
                    [0, 1, (z_v / z_w) * (np.sin(theta_new) - np.sin(theta))],
                    [0, 0, 1],
                ]
            )

        # Step 3: Process noise in position domain
        # The process noise grows with velocity and time
        min_noise = 0.001  # Minimum noise level
        v_factor = max(abs(z_v) * self.dt, min_noise)
        w_factor = max(abs(z_w) * self.dt, min_noise)

        R = np.array(
            [
                [(self.sigma_v) ** 2 * v_factor, 0, 0],
                [0, (self.sigma_v) ** 2 * v_factor, 0],
                [0, 0, (self.sigma_w) ** 2 * w_factor],
            ]
        )

        # Step 4: Update covariance matrix
        self._pose_sigma = G @ self._pose_sigma @ G.T + R

        # Update state
        self._pose = (x_new, y_new, theta_new)

    def correct(self, z: list[float]) -> tuple[bool, tuple[float, float, float]]:
        """
        Execute the correction step of the EKF using LiDAR measurements.
        
        This method:
        1. Predicts expected measurements based on current pose estimate
        2. Extracts line features from both measured and predicted scans
        3. Associates and corrects pose using identified features
        
        Args:
            z: LiDAR measurements as list of distances
            
        Returns:
            tuple containing:
                bool: Success status of the correction
                tuple[float, float, float]: Updated robot pose (x, y, theta)
        """
        # Only correct every 4th iteration
        if self._iteration % 2 != 0:
            return True, self._pose

        # Pre-compute measured points
        z_c = np.array(
            [r if not np.isnan(r) else self._sensor_range_min - 0.01 for r in z]
        )
        self._lidar_length = len(z_c)
        angles = np.linspace(0, 2 * np.pi, self._lidar_length, endpoint=False)
        x_cart_m, y_cart_m = self.pol2cart(z_c, angles)
        points_measured = np.vstack((x_cart_m, y_cart_m)).T

        self.markers = []

        # Predict measurement from current state
        pred = np.array(self._map.sense(self._pose, 240))
        x_cart_s, y_cart_s = self.pol2cart(pred, angles)
        points_simulated = np.vstack((x_cart_s, y_cart_s)).T

        # Process features
        feature_count = 0
        for i in range(
            0, self._lidar_length, max(1, self._lidar_length // self._npoints)
        ):
            # Pick a small window around ray i
            idxs = [
                (i + j) % self._lidar_length
                for j in range(-self._window, self._window + 1)
            ]
            pts_meas = points_measured[idxs]
            pts_sim = points_simulated[idxs]

            # Fit lines
            pm = self._fit_line(pts_meas)
            ps = self._fit_line(pts_sim)
            if pm is None or ps is None:
                continue

            # Get marker points and polar coords
            m_meas = self.closest_point_from_line((0, 0), pm)
            m_sim = self.closest_point_from_line((0, 0), ps)

            # Simple association test
            if (
                np.sqrt((m_meas[0] - m_sim[0]) ** 2 + (m_meas[1] - m_sim[1]) ** 2)
                > 0.15
            ):
                continue

            self.markers.append(m_meas)
            self.markers.append(m_sim)

            r_meas, th_meas = self.cart2polar(*m_meas)
            r_hat, th_hat = self.cart2polar(*m_sim)

            if not (0.1 < r_hat < 1):
                continue

            # Build Jacobian H
            x_m, y_m = m_sim
            theta = self._pose[2]
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)

            # Jacobian of polar measurement wrt (x,y,θ)
            dr_dx = (-x_m * cos_t + y_m * sin_t) / r_hat
            dr_dy = -(x_m * sin_t + y_m * cos_t) / r_hat
            dr_dth = 0
            dth_dx = -(x_m * sin_t + y_m * cos_t) / (r_hat**2)
            dth_dy = (x_m * cos_t - y_m * sin_t) / (r_hat**2)
            dth_dth = -1

            H = np.array([[dr_dx, dr_dy, dr_dth], [dth_dx, dth_dy, dth_dth]])

            # Innovation
            innov = np.array([r_meas - r_hat, self.wrap2pi(th_meas - th_hat)])
            Q = np.eye(len(innov)) * ((self.sigma_z) ** 2)
            # Calculate Kalman gain
            P = self._pose_sigma
            S = H @ P @ H.T + Q
            K = P @ H.T @ np.linalg.inv(S)
            # Update state (single update using all features)
            x_arr = np.array(self._pose)
            change = K @ innov
            x_arr += change
            x_arr[2] = self.wrap2pi(x_arr[2])
            self._pose = tuple(x_arr)

            # Update covariance (Joseph form)
            I3 = np.eye(3)
            self._pose_sigma = (I3 - K @ H) @ P @ (I3 - K @ H).T + K @ Q @ K.T

            # Ensure positive definiteness
            self._pose_sigma = (self._pose_sigma + self._pose_sigma.T) / 2
            feature_count += 1
            if feature_count >= self._npoints:
                break

        return True, self._pose

    def _plot_markers(self, markers: list[tuple[float, float]], scan: np.ndarray) -> None:
        """
        Visualize detected markers and scan points.
        
        Args:
            markers: List of marker points
            scan: Scan points as an array of shape (n, 2)
        """
        plt.clf()
        plt.plot(*zip(*scan), "bo", markersize=2, label="Scan")
        plt.plot(*zip(*markers[::2]), "go", label="markers meas")
        plt.plot(*zip(*markers[1::2]), "ro", label="markers pred")
        plt.axis("equal")
        plt.xlim(-2, 2)
        plt.ylim(-2, 2)
        plt.pause(0.0001)

    def _fit_line(self, points: np.ndarray) -> tuple[float, float]:
        """
        Fit a line to a set of points using least squares.
        
        Args:
            points: Array of points with shape (n, 2)
            
        Returns:
            tuple containing line parameters (slope, intercept),
            or None if points aren't sufficiently collinear
        """
        if not self._check_collinearity(points):
            return None
        else:
            x = points[:, 0]
            y = points[:, 1]

            # Fit a line to the points
            A = np.vstack([x, np.ones(len(x))]).T
            m, b = np.linalg.lstsq(A, y, rcond=None)[0]

            return m, b

    def _check_collinearity(self, points: np.ndarray, threshold: float = 0.001) -> bool:
        """
        Check if a set of points are approximately collinear.
        
        Args:
            points: Array of points with shape (n, 2)
            threshold: Maximum average distance for points to be considered collinear
            
        Returns:
            True if points are approximately collinear, False otherwise
        """
        if len(points) < 3:
            return True

        # Fit a line to all points
        x = points[:, 0]
        y = points[:, 1]

        # Check if points are vertically aligned
        x_range = np.max(x) - np.min(x)
        if x_range < 0.01:
            return True

        try:
            A = np.vstack([x, np.ones(len(x))]).T
            m, b = np.linalg.lstsq(A, y, rcond=None)[0]

            # Calculate average distance from points to line
            distances = np.abs(y - (m * x + b))
            avg_distance = np.mean(distances)

            # If average distance is small, points are collinear
            return avg_distance < threshold

        except np.linalg.LinAlgError:
            return False

    def show(
        self,
        title: str = "",
        orientation: bool = True,
        display: bool = False,
        block: bool = False,
        save_figure: bool = False,
        save_dir: str = "images",
    ) -> None:
        """
        Display and/or save the current EKF state visualization.
        
        Args:
            title: Plot title
            orientation: Whether to draw robot orientation
            display: True to visualize in real-time (may be slow)
            block: True to stop program execution until window is closed
            save_figure: True to save visualization to a file
            save_dir: Directory to save images in
        """
        figure = self._figure
        axes = self._axes
        axes.clear()

        axes = self._map.plot(axes)
        axes = self.plot(axes, orientation)

        axes.set_title(title + " (Iteration #" + str(self._iteration) + ")")
        figure.tight_layout()  # Reduce white margins

        if display:
            plt.show(block=block)
            plt.pause(0.001)  # Wait 1 ms or the figure won't be displayed

        if save_figure:
            save_path = os.path.realpath(
                os.path.join(os.path.dirname(__file__), "..", save_dir, self._timestamp)
            )

            if not os.path.isdir(save_path):
                os.makedirs(save_path)

            file_name = (
                "k" + str(self._iteration).zfill(4) + " " + title.lower() + ".png"
            )
            file_path = os.path.join(save_path, file_name)
            figure.savefig(file_path)

    def plot(self, axes: plt.Axes, orientation: bool = True) -> plt.Axes:
        """
        Plot the current pose and covariance ellipse on given axes.
        
        Args:
            axes: Matplotlib axes to plot on
            orientation: Whether to draw robot orientation
            
        Returns:
            Updated matplotlib axes
        """
        if any(np.isnan(p) for p in self._pose):
            return axes

        x, y, theta = self._pose

        # Plot the covariance ellipse
        if orientation:
            self._plot_covariance_ellipse(axes, x, y, theta)

        return axes

    def _plot_covariance_ellipse(self, axes: plt.Axes, x: float, y: float, theta: float) -> None:
        """
        Plot the covariance ellipse representing position uncertainty.
        
        Args:
            axes: Matplotlib axes to plot on
            x: Robot x-position
            y: Robot y-position
            theta: Robot orientation
        """
        if any(np.isnan(p) for p in self._pose):
            return

        # Calculate the covariance ellipse
        eigenvalues, eigenvectors = np.linalg.eigh(self._pose_sigma[:2, :2])
        angle = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
        width, height = 2 * np.sqrt(eigenvalues)

        # Create an ellipse
        ellipse = Ellipse(
            (x, y),
            width=width,
            height=height,
            angle=np.degrees(angle),  # Ellipse uses degrees
            color="blue",
            alpha=0.5,
            fill=True,
        )

        # Add the ellipse to the plot
        axes.add_patch(ellipse)

        # Draw the robot's orientation
        if self._pose[2] is not None:
            orientation_x = x + 0.2 * np.cos(theta)
            orientation_y = y + 0.2 * np.sin(theta)
            axes.plot([x, orientation_x], [y, orientation_y], "g-", linewidth=2)
        else:
            axes.plot(x, y, "g-", linewidth=2)

    def _to_world_frame(self, points: np.ndarray) -> np.ndarray:
        """
        Transform points from robot frame to world frame.
        
        Args:
            points: Points in robot frame as array of shape (n, 2)
            
        Returns:
            Points in world frame as array of shape (n, 2)
        """
        if len(points) == 0:
            return []
        x, y, theta = self._pose
        return self.translate(points, x, y, theta)

    @staticmethod
    def translate(points: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
        """
        Transform points by translation and rotation.
        
        Args:
            points: Points as array of shape (n, 2)
            x: Translation in x-direction
            y: Translation in y-direction
            theta: Rotation angle in radians
            
        Returns:
            Transformed points as array of shape (n, 2)
        """
        return np.array([x, y]) + points @ np.array(
            [
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)],
            ]
        )

    @staticmethod
    def inverse_translate(points: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
        """
        Apply inverse transformation (rotation and translation) to points.
        
        Args:
            points: Points as array of shape (n, 2)
            x: Translation in x-direction to undo
            y: Translation in y-direction to undo
            theta: Rotation angle in radians to undo
            
        Returns:
            Transformed points as array of shape (n, 2)
        """
        # First apply inverse rotation
        rotated = points @ np.array(
            [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
        )
        # Then apply inverse translation
        return rotated - np.array([x, y])

    @staticmethod
    def cart2polar(x: float, y: float, offset: tuple[float, float] = (0, 0)) -> tuple[float, float]:
        """
        Convert Cartesian coordinates to polar coordinates.
        
        Args:
            x: x-coordinate
            y: y-coordinate
            offset: Origin offset as (x_offset, y_offset)
            
        Returns:
            tuple containing:
                r: Radius (distance from origin)
                theta: Angle in radians
        """
        x_o, y_o = offset
        x = x - x_o
        y = y - y_o
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        return r, theta

    @staticmethod
    def wrap2pi(angle: float) -> float:
        """
        Wrap an angle to the interval [-π, π].
        
        Args:
            angle: Angle in radians
            
        Returns:
            Wrapped angle in radians
        """
        return np.arctan2(np.sin(angle), np.cos(angle))

    @staticmethod
    def pol2cart(r: np.ndarray, theta: np.ndarray, offset: tuple[float, float] = (0, 0)) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert polar coordinates to Cartesian coordinates.
        
        Args:
            r: Radii array
            theta: Angles array in radians
            offset: Origin offset as (x_offset, y_offset)
            
        Returns:
            tuple containing:
                x: x-coordinates array
                y: y-coordinates array
        """
        x_o, y_o = offset
        x = r * np.cos(theta) + x_o
        y = r * np.sin(theta) + y_o
        return x, y

    @staticmethod
    def point_line_distance(p: tuple[float, float], line_params: tuple[float, float]) -> float:
        """
        Calculate the distance from a point to a line.
        
        Args:
            p: Point as (x, y)
            line_params: Line parameters as (slope, intercept)
            
        Returns:
            Distance from point to line
        """
        if line_params is None:
            return float("nan")

        m, b = line_params
        x, y = p

        # Calculate the distance from the point to the line
        distance = abs(m * x - y + b) / np.sqrt(m**2 + 1)
        return distance

    @staticmethod
    def closest_point_from_line(point: tuple[float, float], line_params: tuple[float, float]) -> tuple[float, float]:
        """
        Find the closest point on a line to a given point.
        
        Args:
            point: Point as (x, y)
            line_params: Line parameters as (slope, intercept)
            
        Returns:
            Closest point on the line as (x, y)
        """
        if line_params is None:
            return None

        m, b = line_params
        x, y = point

        # Calculate the closest point on the line to the given point
        x_closest = (x + m * (y - b)) / (1 + m**2)
        y_closest = m * x_closest + b

        return x_closest, y_closest