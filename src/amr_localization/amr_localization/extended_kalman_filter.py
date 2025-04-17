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
        self._earlier_timestamp = None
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
        self._npoints = 8
        self._window = 4
        self._iteration = 0
        self._rays_difference = 4  # Number of rays between left and right rays

    def set_initial_pose(self, initial_pose):
        self._pose = initial_pose

    def move(self, z_v, z_w):
        # if self._earlier_timestamp is not None:
        #     rclpy.logging.get_logger("Lidar").warn(
        #         f"Time difference: {self.dt} seconds, {self._earlier_timestamp} -> {datetime.datetime.now() - self._earlier_timestamp}"
        #     )
        # self._earlier_timestamp = datetime.datetime.now()
        # Implement the motion model of the EKF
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
                [(self.sigma_v * 2) ** 2 * v_factor, 0, 0],
                [0, (self.sigma_v * 2) ** 2 * v_factor, 0],
                [0, 0, (self.sigma_w * 2) ** 2 * w_factor],
            ]
        )

        # Step 4: Update covariance matrix
        self._pose_sigma = G @ self._pose_sigma @ G.T + R

        # Update state
        self._pose = (x_new, y_new, theta_new)

    def correct(self, z):
        if self._iteration % 4 == 0:
            # Implement the correction step of the EKF
            self._lidar_length = len(z)
            x, y, theta = self._pose

            z_c = np.array(
                [r if not np.isnan(r) else self._sensor_range_min - 0.01 for r in z]
            )
            angles = np.linspace(0, 2 * np.pi, self._lidar_length, endpoint=False)
            x_cart, y_cart = self.pol2cart(z_c, angles)
            points = np.array([x_cart, y_cart]).T

            # Create the angles matching _sense exactly

            predicted_ranges = np.array(self._sense(self._pose))
            x_p_cart, y_p_cart = self.pol2cart(predicted_ranges, angles)
            points_measured = np.array([x_cart, y_cart]).T
            points_simulated = np.array([x_p_cart, y_p_cart]).T

            markers = []
            self.fitted_lines = []  # Store fitted lines for plotting
            self.selected_points = []
            _pose_updates = []
            _pose_sigma_updates = []
            counter = 0

            for i in range(
                0, len(points_measured), len(points_measured) // self._npoints
            ):
                selected_points_measured = []
                selected_points_simulated = []
                for j in range(-self._window, self._window + 1):
                    selected_points_measured.append(
                        points_measured[(i + j) % self._lidar_length]
                    )
                    selected_points_simulated.append(
                        points_simulated[(i + j) % self._lidar_length]
                    )
                line_params_measured = self._fit_line(
                    np.array(selected_points_measured)
                )
                # rclpy.logging.get_logger("Lidar").warn(
                #     f"Considered points: {points_measured[i - 1]}, {points_measured[i]}, {points_measured[(i + 1)]}"
                # )
                line_params_simulated = self._fit_line(
                    np.array(selected_points_simulated)
                )
                for m, s in zip(selected_points_measured, selected_points_simulated):
                    self.selected_points.append(m)
                    self.selected_points.append(s)

                # rclpy.logging.get_logger("Lidar").warn(
                #     f"Parameters: {line_params_measured}, {line_params_simulated}"
                # )
                self.fitted_lines.append(line_params_measured)
                self.fitted_lines.append(line_params_simulated)
                if line_params_measured is None or line_params_simulated is None:
                    continue
                # Calculate the distance from the point to the line
                marker_measured = self.closest_point_from_line(
                    (0, 0), line_params_measured
                )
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
                if r_hat < 1e-2 or r_hat > 0.5:
                    continue

                # H = np.array(
                #     [
                #         [
                #             0,
                #             0,
                #             0,
                #         ],
                #         [
                #             0,
                #             0,
                #             -1,
                #         ],
                #     ]
                # )
                x_m, y_m = marker_simulated

                # Partial derivatives for range measurement
                dr_dx = -x_m / r_hat
                dr_dy = -y_m / r_hat
                dr_dtheta = 0  # Range doesn't directly depend on robot orientation

                # Partial derivatives for bearing measurement
                dtheta_dx = y_m / (r_hat**2)
                dtheta_dy = -x_m / (r_hat**2)
                dtheta_dtheta = (
                    -1
                )  # Changes in robot orientation directly affect bearing

                H = np.array(
                    [[dr_dx, dr_dy, dr_dtheta], [dtheta_dx, dtheta_dy, dtheta_dtheta]]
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
                innovation = np.array([r - r_hat, self.wrap2pi(theta - theta_hat)])
                I = np.eye(3)

                # 1) update state immediately
                pose_arr = np.array(self._pose)
                pose_arr += K @ innovation
                self._pose = tuple(pose_arr)

                # 2) update covariance with Joseph form for stability
                self._pose_sigma = (I - K @ H) @ self._pose_sigma @ (
                    I - K @ H
                ).T + K @ Q @ K.T
                # _pose_updates.append(K @ innovation)
                # # _pose_sigma_updates.append(np.eye(3) - K @ H)
                # _pose_sigma_updates.append(np.eye(3) - K @ H)

                # Normalize angular component to prevent jumps across -π/π boundary

                # rclpy.logging.get_logger("Lidar").warn(f"Updated: {self._pose}")
                # self._pose_sigma = (np.eye(3) - K @ H) @ self._pose_sigma
                counter += 1
                # if counter > 4:
                #     break
                # self._pose_sigma = (
                #     self._pose_sigma + self._pose_sigma.T
                # ) / 2  # Ensure symmetry
            # pose_array = np.array(self._pose)
            # self._pose = tuple(pose_array + np.sum(_pose_updates, axis=0))
            # combined_K = np.zeros((3, 3))
            # for i in _pose_sigma_updates:
            #     combined_K += i

            # # Joseph form update
            # I_minus_KH = np.eye(3) - combined_K
            # self._pose_sigma = I_minus_KH @ self._pose_sigma @ I_minus_KH.T
            # combined_update = np.eye(3)
            # for update in _pose_sigma_updates:
            #     combined_update = update @ combined_update
            # self._pose_sigma = combined_update @ self._pose_sigma

            # self._pose_sigma = (self._pose_sigma + self._pose_sigma.T) / 2

            # pose_array = np.array(self._pose)
            # rclpy.logging.get_logger("Lidar").warn(f"{np.median(_pose_changes, axis=0)}")
            # self._pose = tuple(pose_array + np.mean(_pose_changes, axis=0))
            # self._pose_sigma = (
            #     np.eye(3) - np.median(_pose_sigma_changes, axis=0)
            # ) @ self._pose_sigma
            # if markers != []:
            #     self._plot_markers(markers, points)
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
        n_rays: int = 240
        lidar_rays = self._lidar_rays(particle, tuple(range(n_rays)), 360 / n_rays)
        z_hat = [
            self._map.check_collision(lidar_ray, compute_distance=True)[1]
            for lidar_ray in lidar_rays
        ]
        z_hat = [(self._sensor_range_min - 0.01 if np.isnan(i) else i) for i in z_hat]
        # rclpy.logging.get_logger("Lidar").warn(f"z_hat: {z_hat}")
        return z_hat

    def _lidar_rays(
        self,
        pose: tuple[float, float, float],
        indices: tuple[float],
        degree_increment: float = 1.5,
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
            ray_angle = np.radians(degree_increment * index)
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

    def _check_collinearity(self, points, threshold=0.001):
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

    def _to_world_frame(self, points):
        if len(points) == 0:
            return []
        x, y, theta = self._pose
        return np.array([x, y]) + points @ np.array(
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
    def wrap2pi(angle):
        """Wrap an angle to the range [-pi, pi].

        Args:
            angle: Angle in radians.

        Returns:
            Wrapped angle in radians.

        """
        return np.arctan2(np.sin(angle), np.cos(angle))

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
