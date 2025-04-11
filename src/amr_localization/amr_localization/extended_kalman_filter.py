from amr_localization.localization_module import LocalizationModule
import numpy as np
from amr_localization.corner_finder import CornerFinder
from amr_localization.maps import Map
import matplotlib.pyplot as plt
import os
import datetime
import pytz
from matplotlib.patches import Ellipse
import rclpy
import rclpy.logging


class EKF(LocalizationModule):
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
        self._corner_finder = CornerFinder()
        self._map = Map(
            map_path,
            self._sensor_range_max,
            compiled_intersect=True,
            use_regions=False,
            safety_distance=0.08,
        )

        self._figure, self._axes = plt.subplots(1, 1, figsize=(7, 7))
        self._timestamp = datetime.datetime.now(
            pytz.timezone("Europe/Madrid")
        ).strftime("%Y-%m-%d_%H-%M-%S")
        self._npoints = 4
        self._iteration = 0
        self._rays_difference = 4  # Number of rays between left and right rays

    def set_initial_pose(self, initial_pose):
        self._pose = initial_pose

    def move(self, z_v, z_w):
        # Implement the motion model of the EKF
        self._iteration += 1

        if any(np.isnan(p) for p in self._pose):
            return

        # Extract current state
        x, y, theta = self._pose

        # Step 1: Predict new state
        theta_new = theta + z_w * self.dt
        if abs(z_w) < 0.01:
            x_new = x + z_v * self.dt * np.cos(theta)
            y_new = y + z_v * self.dt * np.sin(theta)
        else:
            x_new = x + (z_v / z_w) * (np.sin(theta_new) - np.sin(theta))
            y_new = y + (z_v / z_w) * (-np.cos(theta_new) + np.cos(theta))

        # Step 2: Calculate Jacobian of motion model
        G = np.array(
            [
                [1, 0, -z_v * self.dt * np.sin(theta)],
                [0, 1, z_v * self.dt * np.cos(theta)],
                [0, 0, 1],
            ]
        )

        # Step 3: Process noise in position domain
        # The process noise grows with velocity and time
        v_factor = abs(z_v) * self.dt  # Noise increases with speed

        # Define process noise covariance directly in position space
        R = np.array(
            [
                [self.sigma_v**2 * v_factor, 0, 0],
                [0, self.sigma_v**2 * v_factor, 0],
                [0, 0, self.sigma_w**2 * abs(z_w) * self.dt],
            ]
        )

        # Step 4: Update covariance matrix
        self._pose_sigma = G @ self._pose_sigma @ G.T + R

        # Update state
        self._pose = (x_new, y_new, theta_new)

    def correct(self, z):
        # Implement the correction step of the EKF
        self._lidar_length = len(z)
        x, y, theta = self._pose
        ray_increment = 360 / self._lidar_length
        degree_increment = 360 / self._npoints
        angles_z = np.linspace(0, 2 * np.pi, self._lidar_length, endpoint=False)
        x_cart_z, y_cart_z = self.pol2cart(z, angles_z)
        points = np.array([x_cart_z, y_cart_z]).T

        # Create the angles matching _sense exactly

        angles_center = np.radians([degree_increment * i for i in range(self._npoints)])
        angles_left = np.radians(
            [
                degree_increment * i - self._rays_difference * ray_increment
                for i in range(self._npoints)
            ]
        )
        angles_right = np.radians(
            [
                degree_increment * i + self._rays_difference * ray_increment
                for i in range(self._npoints)
            ]
        )
        angles = []
        for a_left, a_center, a_right in zip(angles_left, angles_center, angles_right):
            angles.extend([a_left, a_center, a_right])
        angles = np.array(angles)
        angles = np.mod(angles, 2 * np.pi)  # Ensure angles are in [0, 2*pi]
        z_c = np.array(
            [r if not np.isnan(r) else self._sensor_range_min - 0.01 for r in z]
        )
        ranges_left = z_c[
            np.round(self._lidar_length / (2 * np.pi) * angles_left).astype(int)
        ]
        ranges_center = z_c[0 :: self._lidar_length // self._npoints]
        ranges_right = z_c[self._rays_difference :: self._lidar_length // self._npoints]

        ranges = []
        for left, center, right in zip(ranges_left, ranges_center, ranges_right):
            ranges.extend(
                [
                    left,
                    center,
                    right,
                ]
            )

        ranges = np.array(ranges)

        x_cart, y_cart = self.pol2cart(ranges, angles)
        predicted_ranges = np.array(self._sense(self._pose))
        x_p_cart, y_p_cart = self.pol2cart(predicted_ranges, angles)
        points_measured = np.array([x_cart, y_cart]).T
        points_simulated = np.array([x_p_cart, y_p_cart]).T

        markers = []
        self.fitted_lines = []  # Store fitted lines for plotting
        self.selected_points = []
        for i in range(1, len(points_measured), 3):
            line_params_measured = self._fit_line(
                np.array(
                    [
                        points_measured[i - 1],
                        points_measured[i],
                        points_measured[(i + 1)],
                    ]
                )
            )
            # rclpy.logging.get_logger("Lidar").warn(
            #     f"Considered points: {points_measured[i - 1]}, {points_measured[i]}, {points_measured[(i + 1)]}"
            # )
            line_params_simulated = self._fit_line(
                np.array(
                    [
                        points_simulated[i - 1],
                        points_simulated[i],
                        points_simulated[(i + 1)],
                    ]
                )
            )
            self.selected_points.extend(
                [
                    points_measured[i - 1],
                    points_simulated[i - 1],
                    points_measured[i],
                    points_simulated[i],
                    points_measured[(i + 1)],
                    points_simulated[(i + 1)],
                ]
            )

            # rclpy.logging.get_logger("Lidar").warn(
            #     f"Parameters: {line_params_measured}, {line_params_simulated}"
            # )
            self.fitted_lines.append(line_params_measured)
            self.fitted_lines.append(line_params_simulated)
            if line_params_measured is None or line_params_simulated is None:
                continue
            # Calculate the distance from the point to the line
            marker_measured = self.closest_point_from_line((0, 0), line_params_measured)
            marker_simulated = self.closest_point_from_line(
                (0, 0), line_params_simulated
            )
            markers.append(marker_measured)
            markers.append(marker_simulated)

            r, theta = self.cart2polar(marker_measured[0], marker_measured[1])
            r_hat, theta_hat = self.cart2polar(
                marker_simulated[0],
                marker_simulated[1],
            )
            if r_hat < 1e-6:
                continue

            H = np.array(
                [
                    [
                        -(marker_simulated[0] - x) / np.sqrt(r_hat),
                        -(marker_simulated[1] - y) / np.sqrt(r_hat),
                        0,
                    ],
                    [
                        (marker_simulated[1] - y) / r_hat,
                        -(marker_simulated[0] - x) / r_hat,
                        -1,
                    ],
                ]
            )
            Q = np.array(
                [
                    [(self.sigma_z) ** 2, 0],
                    [0, (self.sigma_z) ** 2],
                ]
            )
            S = H @ self._pose_sigma @ H.T + Q
            K = self._pose_sigma @ H.T @ np.linalg.inv(S)
            # rclpy.logging.get_logger("Lidar").warn(f"{self._pose}")
            innovation = np.array([r - r_hat, theta - theta_hat])
            # Normalize angular component to prevent jumps across -π/π boundary
            innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))
            pose_array = np.array(self._pose)
            self._pose = tuple(pose_array + K @ innovation)
            # rclpy.logging.get_logger("Lidar").warn(f"Updated: {self._pose}")
            self._pose_sigma = (np.eye(3) - K @ H) @ self._pose_sigma
            self._pose_sigma = (
                self._pose_sigma + self._pose_sigma.T
            ) / 2  # Ensure symmetry
        if markers != []:
            self._plot_markers(markers, points)
        return True, self._pose

    def _plot_markers(self, markers, scan):

        plt.clf()
        plt.plot(*zip(*scan), "bo", markersize=2, label="Scan")
        plt.plot(*zip(*markers[::2]), "go", label="markers meas")
        plt.plot(*zip(*markers[1::2]), "ro", label="markers pred")
        plt.plot(*zip(*self.selected_points[::2]), "yo", label="selected points meas")
        plt.plot(*zip(*self.selected_points[1::2]), "co", label="selected points pred")
        # Add this to visualize the full fitted lines
        for i in range(0, len(markers), 2):
            # Plot extended line through the marker point

            if i < len(self.fitted_lines):
                if self.fitted_lines[i] is not None:
                    m, b = self.fitted_lines[i]
                    x_vals = np.array([-2, 2])  # Range for x values
                    y_vals = m * x_vals + b  # Calculate corresponding y values
                    plt.plot(x_vals, y_vals, "g--", alpha=0.5)  # Plot line
        plt.axis("equal")
        plt.xlim(-2, 2)
        plt.ylim(-2, 2)
        plt.pause(0.0001)

    def _sense(self, particle: tuple[float, float, float]) -> list[float]:
        """Obtains the predicted measurement of every LiDAR ray given the robot's pose.

        Args:
            particle: Particle pose (x, y, theta) [m, m, rad].

        Returns: List of predicted measurements; nan if a sensor is out of range.

        """
        z_hat: list[float] = []

        lidar_rays_center = self._lidar_rays(
            particle, tuple(range(self._npoints)), 360 / self._npoints
        )
        lidar_rays_left = self._lidar_rays(
            particle,
            tuple(range(self._npoints)),
            360 / self._npoints,
            -self._rays_difference,
        )
        lidar_rays_right = self._lidar_rays(
            particle,
            tuple(range(self._npoints)),
            360 / self._npoints,
            self._rays_difference,
        )
        lidar_rays = []
        for left, center, right in zip(
            lidar_rays_left, lidar_rays_center, lidar_rays_right
        ):
            lidar_rays.extend(
                [
                    left,
                    center,
                    right,
                ]
            )
        z_hat = [
            self._map.check_collision(lidar_ray, compute_distance=True)[1]
            for lidar_ray in lidar_rays
        ]
        z_hat = [
            (
                self._sensor_range_min - 0.01
                if np.isnan(i) or i < self._sensor_range_min
                else i
            )
            for i in z_hat
        ]
        # rclpy.logging.get_logger("Lidar").warn(f"z_hat: {z_hat}")
        return z_hat

    def _lidar_rays(
        self,
        pose: tuple[float, float, float],
        indices: tuple[float],
        degree_increment: float = 1.5,
        offset: float = 0,
    ) -> list[list[tuple[float, float]]]:
        """Determines the simulated LiDAR ray segments for a given robot pose.

        Args:
            pose: Robot pose (x, y, theta) in [m] and [rad].
            indices: Rays of interest in counterclockwise order (0 for to the forward-facing ray).
            degree_increment: Angle difference of the sensor between contiguous rays [degrees].

        Returns: Ray segments. Format:
                 [[(x0_start, y0_start), (x0_end, y0_end)],
                  [(x1_start, y1_start), (x1_end, y1_end)],
                  ...]

        """
        x, y, theta = pose

        # Convert the sensor origin to world coordinates
        x_start = x - 0.035 * np.cos(theta)
        y_start = y - 0.035 * np.sin(theta)

        rays = []

        for index in indices:
            ray_angle = np.radians(
                degree_increment * index + offset * 360 / self._lidar_length
            )
            x_end = x_start + self._sensor_range_max * np.cos(theta + ray_angle)
            y_end = y_start + self._sensor_range_max * np.sin(theta + ray_angle)
            rays.append([(x_start, y_start), (x_end, y_end)])

        return rays

    def _fit_line(self, points):
        if not self._check_collinearity(points):
            return None
        else:
            x = points[:, 0]
            y = points[:, 1]

            # Fit a line to the points
            A = np.vstack([x, np.ones(len(x))]).T
            m, b = np.linalg.lstsq(A, y, rcond=None)[0]

            return m, b

    def _check_collinearity(self, points, threshold=0.0025):
        """Check if points are approximately collinear"""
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
    ):
        """Displays the current particle set on the map.

        Args:
            title: Plot title.
            orientation: Draw particle orientation.
            display: True to open a window to visualize the particle filter evolution in real-time.
                Time consuming. Does not work inside a container unless the screen is forwarded.
            block: True to stop program execution until the figure window is closed.
            save_figure: True to save figure to a .png file.
            save_dir: Image save directory.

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

            file_name = str(self._iteration).zfill(4) + " " + title.lower() + ".png"
            file_path = os.path.join(save_path, file_name)
            figure.savefig(file_path)

    def plot(self, axes, orientation=True):
        """Plot the current pose and covariance ellipse.

        Args:
            axes: Matplotlib axes to plot on.
            orientation: Draw particle orientation.

        Returns:
            Matplotlib axes with the plot.

        """
        if any(np.isnan(p) for p in self._pose):
            return axes

        x, y, theta = self._pose

        # Plot the robot's position
        # axes.plot(x, y, "ro", markersize=5)

        # Plot the covariance ellipse
        if orientation:
            self._plot_covariance_ellipse(axes, x, y, theta)

        return axes

    def _plot_covariance_ellipse(self, axes, x, y, theta):
        """Plot the covariance ellipse of the robot's position.

        Args:
            axes: Matplotlib axes to plot on.
            x: x-coordinate of the robot's position.
            y: y-coordinate of the robot's position.
            theta: Orientation of the robot.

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

    def _correct_found_corners(self, found_corners):
        if len(found_corners) == 0:
            return []
        x, y, theta = self._pose
        return np.array([x, y]) + found_corners @ np.array(
            [
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)],
            ]
        )

    @staticmethod
    def cart2polar(x, y, offset=(0, 0)):
        """Convert cartesian coordinates to polar coordinates.

        Args:
            x: x-coordinate.
            y: y-coordinate.

        Returns:
            r: radius.
            theta: angle.

        """
        x_o, y_o = offset
        x = x - x_o
        y = y - y_o
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        return r, theta

    @staticmethod
    def pol2cart(r, theta, offset=(0, 0)):
        """Convert polar coordinates to cartesian coordinates.

        Args:
            r: radius.
            theta: angle.

        Returns:
            x: x-coordinate.
            y: y-coordinate.

        """
        x_o, y_o = offset
        x = r * np.cos(theta) + x_o
        y = r * np.sin(theta) + y_o
        return x, y

    @staticmethod
    def point_line_distance(p, line_params):
        """Calculate the distance from a point to a line defined by its slope and intercept.

        Args:
            p: Point (x, y).
            line_params: Line parameters (slope, intercept).

        Returns:
            Distance from the point to the line.

        """
        if line_params is None:
            return float("nan")

        m, b = line_params
        x, y = p

        # Calculate the distance from the point to the line
        distance = abs(m * x - y + b) / np.sqrt(m**2 + 1)
        return distance

    @staticmethod
    def closest_point_from_line(point, line_params):
        """Find the closest point on a line defined by its slope and intercept to a given point.

        Args:
            point: Point (x, y).
            line_params: Line parameters (slope, intercept).

        Returns:
            Closest point on the line to the given point.

        """
        if line_params is None:
            return None

        m, b = line_params
        x, y = point

        # Calculate the closest point on the line to the given point
        x_closest = (x + m * (y - b)) / (1 + m**2)
        y_closest = m * x_closest + b

        return x_closest, y_closest
