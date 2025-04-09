from amr_localization.localization_module import LocalizationModule
import numpy as np
from amr_localization.corner_finder import CornerFinder
from amr_localization.maps import Map
import matplotlib.pyplot as plt
import os
from scipy.spatial import cKDTree
import datetime
import pytz
from matplotlib.patches import Ellipse
import rclpy
import open3d as o3d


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
        corner_tolerance: float = 0.1,
    ):
        super().__init__()
        self._pose = initial_pose
        self.dt = dt
        self.sigma_v = sigma_v
        self.sigma_w = sigma_w
        self.sigma_z = sigma_z
        self.sensor_range_max = sensor_range_max
        self.sensor_range_min = sensor_range_min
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
            self.sensor_range_max,
            compiled_intersect=True,
            use_regions=False,
            safety_distance=0.08,
        )
        self._corners = self._map.get_corners()
        self._corner_tree = cKDTree(self._corners)
        self._corner_tolerance = corner_tolerance
        self._figure, self._axes = plt.subplots(1, 1, figsize=(7, 7))
        self._timestamp = datetime.datetime.now(
            pytz.timezone("Europe/Madrid")
        ).strftime("%Y-%m-%d_%H-%M-%S")
        self._iteration = 0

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
        if self._last_pointcloud is not None:
            x, y, theta = self._pose
            angles = np.linspace(0, 2 * np.pi, len(z), endpoint=False)
            ranges = np.array(
                [r if not np.isnan(r) else self.sensor_range_min - 0.01 for r in z]
            )
            x_cart, y_cart = self.pol2cart(ranges, angles)

            found_corners = self._corner_finder.find_corners(
                np.array([x_cart, y_cart]).T
            )

        corrected_corners = self._correct_found_corners(found_corners)
        for corner in corrected_corners:
            dist, ind = self._corner_tree.query(corner, k=1)
            if dist > self._corner_tolerance:
                continue
            corner_x, corner_y = self._corners[ind]

            r, theta = self.cart2polar(corner[0], corner[1], offset=(x, y))
            r_hat, theta_hat = self.cart2polar(
                corner_x,
                corner_y,
                offset=(x, y),
            )

            H = np.array(
                [
                    [
                        -(corner_x - x) / np.sqrt(r_hat),
                        -(corner_y - y) / np.sqrt(r_hat),
                        0,
                    ],
                    [(corner_y - y) / r_hat, -(corner_x - x) / r_hat, -1],
                ]
            )
            Q = np.array(
                [
                    [self.sigma_z**2, 0],
                    [0, self.sigma_z**2],
                ]
            )
            S = H @ self._pose_sigma @ H.T + Q
            K = self._pose_sigma @ H.T @ np.linalg.inv(S)
            self._pose = self._pose + K @ (
                np.array([r, theta]) - np.array([r_hat, theta_hat])
            )
            self._pose_sigma = (np.eye(3) - K @ H) @ self._pose_sigma
        return True, self._pose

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
        eigenvalues, eigenvectors = np.linalg.eig(self._pose_sigma[:2, :2])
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
    def match_icp(current_scan, previous_scan, initial_pose=None):
        """
        Match two 2D laser scans using Open3D's ICP

        Args:
            current_scan: Nx2 array of current scan points in cartesian coordinates
            previous_scan: Nx2 array of previous scan points in cartesian coordinates
            initial_pose: Optional 3x3 transformation matrix as initial guess

        Returns:
            transformation: 4x4 transformation matrix
            fitness: ICP fitness score (higher is better)
        """
        # Convert to Open3D point clouds (adding z=0 for 3D requirement)
        source = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(
            np.hstack([current_scan, np.zeros((current_scan.shape[0], 1))])
        )

        target = o3d.geometry.PointCloud()
        target.points = o3d.utility.Vector3dVector(
            np.hstack([previous_scan, np.zeros((previous_scan.shape[0], 1))])
        )

        # Default initial transformation (identity) if not provided
        if initial_pose is None:
            initial_pose = np.eye(4)

        # ICP parameters
        max_correspondence_distance = (
            0.3  # Maximum distance between points considered as match
        )
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=50,  # Maximum number of iterations
            relative_fitness=1e-6,  # Minimum improvement between iterations
            relative_rmse=1e-6,  # Minimum RMSE improvement between iterations
        )

        # Run point-to-point ICP
        result = o3d.pipelines.registration.registration_icp(
            source,
            target,
            max_correspondence_distance,
            initial_pose,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria,
        )

        return result.transformation, result.fitness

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
