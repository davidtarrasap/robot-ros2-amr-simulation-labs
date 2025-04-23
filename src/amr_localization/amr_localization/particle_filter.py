import datetime
import math
import numpy as np
import os
import pytz
import random
import rclpy

from amr_localization.localization_module import LocalizationModule
from amr_localization.maps import Map
from amr_localization.sampling_test import SamplingTest
from matplotlib import pyplot as plt
from sklearn.cluster import DBSCAN
from time import perf_counter

import rclpy.logging


class ParticleFilter(LocalizationModule):
    """Particle filter implementation."""

    def __init__(
        self,
        dt: float,
        map_path: str,
        particle_count_uniform: int = 1000,
        particle_count_estimate: int = 100,
        sigma_v: float = 0.05,
        sigma_w: float = 0.1,
        sigma_z: float = 0.2,
        sensor_range_max: float = 8.0,
        sensor_range_min: float = 0.16,
        global_localization: bool = True,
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
        max_generating_time: float = 3.0,
    ):
        """Particle filter class initializer.

        Args:
            dt: Sampling period [s].
            map_path: Path to the map of the environment.
            particle_count: Initial number of particles.
            sigma_v: Standard deviation of the linear velocity [m/s].
            sigma_w: Standard deviation of the angular velocity [rad/s].
            sigma_z: Standard deviation of the measurements [m].
            sensor_range_max: Maximum sensor measurement range [m].
            sensor_range_min: Minimum sensor measurement range [m].
            global_localization: First localization if True, pose tracking otherwise.
            initial_pose: Approximate initial robot pose (x, y, theta) for tracking [m, m, rad].
            initial_pose_sigma: Standard deviation of the initial pose guess [m, m, rad].

        """
        self._dt: float = dt
        self._initial_particle_count: int = (
            particle_count_uniform + particle_count_estimate
        )
        self._particle_count: int = particle_count_uniform + particle_count_estimate
        self._particle_count_uniform: int = particle_count_uniform
        self._particle_count_estimate: int = particle_count_estimate
        self._sensor_range_max: float = sensor_range_max
        self._sensor_range_min: float = sensor_range_min
        self._sigma_v: float = sigma_v
        self._sigma_w: float = sigma_w
        self._sigma_z: float = sigma_z
        self._iteration: int = 0
        self._map_path: str = map_path

        self._map = Map.get_instance(
            map_path,
            sensor_range_max,
            sensor_range_min,
            compiled_intersect=True,
            use_regions=False,
            safety_distance=0.08,
        )

        self._global_localization = global_localization
        self._initial_pose = initial_pose
        self._initial_pose_sigma = initial_pose_sigma

        self._figure, self._axes = plt.subplots(1, 1, figsize=(7, 7))
        self._timestamp = datetime.datetime.now(
            pytz.timezone("Europe/Madrid")
        ).strftime("%Y-%m-%d_%H-%M-%S")
        self._particles = None
        self.first_measurement = None
        self.max_generating_time = max_generating_time

    def initialize_particle_filter(self) -> None:
        self._particles = self._init_particles(
            self._particle_count_uniform,
            self._particle_count_estimate,
            self.max_generating_time,
            self._global_localization,
            self._initial_pose,
            self._initial_pose_sigma,
        )

    def compute_pose(self) -> tuple[bool, tuple[float, float, float]]:
        """Computes the pose estimate when the particles form a single DBSCAN cluster.

        Adapts the amount of particles depending on the number of clusters during localization.
        100 particles are kept for pose tracking.

        Returns:
            localized: True if the pose estimate is valid.
            pose: Robot pose estimate (x, y, theta) [m, m, rad].

        """
        # TODO: 3.10. Complete the missing function body with your code.
        tetra_particles = np.array(
            [
                [particle[0], particle[1], np.cos(particle[2]), np.sin(particle[2])]
                for particle in self._particles
            ]
        )
        clusters = DBSCAN(eps=0.2, min_samples=5, algorithm="kd_tree", n_jobs=-1).fit(
            tetra_particles
        )
        labels = clusters.labels_
        unique_labels = set(labels) - {-1}
        if len(unique_labels) == 1:
            localized = True
            self._particle_count = 75
        else:
            localized = False

        most_frequent_label = max(unique_labels, key=lambda x: len(labels[labels == x]))
        centroid_most_frequent_label = np.mean(
            tetra_particles[labels == most_frequent_label], axis=0
        )

        pose_theta = np.arctan2(
            centroid_most_frequent_label[3], centroid_most_frequent_label[2]
        )

        pose: tuple[float, float, float] = (
            centroid_most_frequent_label[0],
            centroid_most_frequent_label[1],
            pose_theta,
        )

        self._pose = pose

        return localized, pose

    def move(self, v: float, w: float) -> None:
        """Performs a motion update on the particles.

        Args:
            v: Linear velocity [m].
            w: Angular velocity [rad/s].

        """
        if self._particles is None:
            return

        self._iteration += 1

        # TODO: 3.5. Complete the function body with your code.
        for i in range(self._particles.shape[0]):
            noise_v = v + random.gauss(0, self._sigma_v)
            noise_w = w + random.gauss(0, self._sigma_w)
            earlier_particle = self._particles[i].copy()
            if abs(noise_w) < 1e-3:
                # Straight line motion equations
                self._particles[i][0] += (
                    noise_v * np.cos(self._particles[i][2]) * self._dt
                )
                self._particles[i][1] += (
                    noise_v * np.sin(self._particles[i][2]) * self._dt
                )
                self._particles[i][2] = (self._particles[i][2] + noise_w * self._dt) % (
                    2 * np.pi
                )
            else:
                # Circular motion equations
                self._particles[i][0] += (noise_v / noise_w) * (
                    -np.sin(self._particles[i][2])
                    + np.sin(self._particles[i][2] + noise_w * self._dt)
                )
                self._particles[i][1] += (noise_v / noise_w) * (
                    np.cos(self._particles[i][2])
                    - np.cos(self._particles[i][2] + noise_w * self._dt)
                )
                self._particles[i][2] = (self._particles[i][2] + noise_w * self._dt) % (
                    2 * np.pi
                )

            collision, _ = self._map.check_collision(
                [
                    (earlier_particle[0], earlier_particle[1]),
                    (self._particles[i][0], self._particles[i][1]),
                ]
            )
            # Move particles outside the map to the border
            if collision and not self._map.contains(
                (self._particles[i][0], self._particles[i][1])
            ):
                self._particles[i][0] = collision[0]
                self._particles[i][1] = collision[1]

    def correct(self, z):
        if self.first_measurement is None:
            self.first_measurement = z
            self.initialize_particle_filter()

        self.resample(z)
        localized, pose = self.compute_pose()

        return localized, pose

    def resample(self, measurements: list[float]) -> None:
        """Samples a new set of particles.

        Args:
            measurements: Sensor measurements [m].

        """
        # TODO: 3.9. Complete the function body with your code (i.e., replace the pass statement).
        unnormalised_weights = [
            self._measurement_probability(measurements, particle)
            for particle in self._particles
        ]
        W = sum(unnormalised_weights)
        normalised_weights = np.array(unnormalised_weights) / W
        selected_indices = self.systematic_resample(normalised_weights)
        # selected_indices = self.multinomial_resample(normalised_weights)
        self._particles = self._particles[selected_indices]
        # rclpy.logging.get_logger("Resampling").warn(f"{selected_indices}")

    def systematic_resample(self, weights):
        N = self._particle_count
        positions = (np.random.uniform() + np.arange(N)) / N
        cumulative_sum = np.cumsum(weights)
        indices = np.searchsorted(cumulative_sum, positions)
        return indices

    def multinomial_resample(self, weights):
        N = self._particle_count
        indices = np.random.choice(np.arange(N), size=N, p=weights)
        return indices

    def plot(self, axes, orientation: bool = True):
        """Draws particles.

        Args:
            axes: Figure axes.
            orientation: Draw particle orientation.

        Returns:
            axes: Modified axes.

        """
        if self._particles is None:
            return axes
        if orientation:
            dx = [math.cos(particle[2]) for particle in self._particles]
            dy = [math.sin(particle[2]) for particle in self._particles]
            axes.quiver(
                self._particles[:, 0],
                self._particles[:, 1],
                dx,
                dy,
                color="b",
                scale=15,
                scale_units="inches",
            )
        else:
            axes.plot(self._particles[:, 0], self._particles[:, 1], "bo", markersize=1)

        return axes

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
        if self._particles is None:
            return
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

    def _init_particles(
        self,
        particle_count_uniform: int,
        particle_count_estimate: int,
        max_generating_time: float,
        global_localization: bool,
        initial_pose: tuple[float, float, float],
        initial_pose_sigma: tuple[float, float, float],
    ) -> np.ndarray:
        """Draws N random valid particles.

        The particles are guaranteed to be inside the map and
        can only have the following orientations [0, pi/2, pi, 3*pi/2].

        Args:
            particle_count: Number of particles.
            global_localization: First localization if True, pose tracking otherwise.
            initial_pose: Approximate initial robot pose (x, y, theta) for tracking [m, m, rad].
            initial_pose_sigma: Standard deviation of the initial pose guess [m, m, rad].

        Returns: A NumPy array of tuples (x, y, theta) [m, m, rad].

        """
        # particles = np.empty((particle_count_uniform + particle_count_estimate, 3), dtype=object)

        # TODO: 3.4. Complete the missing function body with your code.
        x_min, y_min, x_max, y_max = self._map.bounds()
        if global_localization:
            # --- Uniform sampling ---
            particles_uniform = np.empty((particle_count_uniform, 3), dtype=object)

            for i in range(particle_count_uniform):
                x = (x_max - x_min) * random.random() + x_min
                y = (y_max - y_min) * random.random() + y_min
                while not self._map.contains((x, y)):
                    x = (x_max - x_min) * random.random() + x_min
                    y = (y_max - y_min) * random.random() + y_min
                theta = random.randint(0, 3) * np.pi / 2
                particles_uniform[i, :] = np.array([x, y, theta])

            # --- Estimate sampling ---
            sampler = SamplingTest(
                self._map,
                self._sensor_range_min,
                self._sensor_range_max,
                max_generating_time,
            )
            import time

            t0 = time.time()
            # por qué está hardcodeado el valor de initial_pose a (-0.2, -0.2, 0)?
            particles_estimate = sampler.test_sampling(
                self.first_measurement, initial_pose, particle_count_estimate
            )
            t1 = time.time()
            rclpy.logging.get_logger("Sampling").warn(
                f"Sampling time: {t1 - t0} seconds, particles: {len(particles_estimate)}"
            )
            particles = np.concatenate([particles_uniform, particles_estimate], axis=0)

        else:
            particles = np.empty(
                (particle_count_uniform + particle_count_estimate, 3), dtype=object
            )
            for i in range(particle_count_estimate + particle_count_uniform):
                # x = (x_max - x_min) * random.random() + x_min
                # y = (y_max - y_min) * random.random() + y_min
                # while not self._map.contains((x, y)):
                #     x = (x_max - x_min) * random.random() + x_min
                #     y = (y_max - y_min) * random.random() + y_min
                # theta = random.randint(0, 3) * np.pi / 2
                x = initial_pose[0] + random.gauss(0, initial_pose_sigma[0])
                y = initial_pose[1] + random.gauss(0, initial_pose_sigma[1])
                while not self._map.contains((x, y)):
                    x = initial_pose[0] + random.gauss(0, initial_pose_sigma[0])
                    y = initial_pose[1] + random.gauss(0, initial_pose_sigma[1])
                theta = random.gauss(initial_pose[2], initial_pose_sigma[2]) % (
                    2 * np.pi
                )
                particles[i, :] = np.array([x, y, theta])

        return particles

    # def _sense(self, particle: tuple[float, float, float]) -> list[float]:
    #     """Obtains the predicted measurement of every LiDAR ray given the robot's pose.

    #     Args:
    #         particle: Particle pose (x, y, theta) [m, m, rad].

    #     Returns: List of predicted measurements; nan if a sensor is out of range.

    #     """
    #     z_hat: list[float] = []
    #     n_rays: int = 8
    #     # TODO: 3.6. Complete the missing function body with your code.
    #     lidar_rays = self._lidar_rays(particle, tuple(range(n_rays)), 360 / n_rays)
    #     z_hat = [
    #         self._map.check_collision(lidar_ray, compute_distance=True)[1]
    #         for lidar_ray in lidar_rays
    #     ]
    #     z_hat = [
    #         (
    #             self._sensor_range_min - 0.01
    #             if np.isnan(i) or i < self._sensor_range_min
    #             else i
    #         )
    #         for i in z_hat
    #     ]
    #     # rclpy.logging.get_logger("Lidar").warn(f"z_hat: {z_hat}")
    #     return z_hat

    @staticmethod
    def _gaussian(mu: float, sigma: float, x: float) -> float:
        """Computes the value of a Gaussian.

        Args:
            mu: Mean.
            sigma: Standard deviation.
            x: Variable.

        Returns:
            float: Gaussian value.

        """
        # TODO: 3.7. Complete the function body (i.e., replace the code below).
        return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    # def _lidar_rays(
    #     self,
    #     pose: tuple[float, float, float],
    #     indices: tuple[float],
    #     degree_increment: float = 1.5,
    # ) -> list[list[tuple[float, float]]]:
    #     """Determines the simulated LiDAR ray segments for a given robot pose.

    #     Args:
    #         pose: Robot pose (x, y, theta) in [m] and [rad].
    #         indices: Rays of interest in counterclockwise order (0 for to the forward-facing ray).
    #         degree_increment: Angle difference of the sensor between contiguous rays [degrees].

    #     Returns: Ray segments. Format:
    #              [[(x0_start, y0_start), (x0_end, y0_end)],
    #               [(x1_start, y1_start), (x1_end, y1_end)],
    #               ...]

    #     """
    #     x, y, theta = pose

    #     # Convert the sensor origin to world coordinates
    #     x_start = x - 0.035 * math.cos(theta)
    #     y_start = y - 0.035 * math.sin(theta)

    #     rays = []

    #     for index in indices:
    #         ray_angle = math.radians(degree_increment * index)
    #         x_end = x_start + self._sensor_range_max * math.cos(theta + ray_angle)
    #         y_end = y_start + self._sensor_range_max * math.sin(theta + ray_angle)
    #         rays.append([(x_start, y_start), (x_end, y_end)])

    #     return rays

    def _measurement_probability(
        self, measurements: list[float], particle: tuple[float, float, float]
    ) -> float:
        """Computes the probability of a set of measurements given a particle's pose.

        If a measurement is unavailable (usually because it is out of range), it is replaced with
        the minimum sensor range to perform the computation because the environment is smaller
        than the maximum range.

        Args:
            measurements: Sensor measurements [m].
            particle: Particle pose (x, y, theta) [m, m, rad].

        Returns:
            float: Probability.

        """
        probability = 0.0

        measurements = [
            (
                self._sensor_range_min - 0.01
                if np.isnan(i) or i < self._sensor_range_min
                else i
            )
            for i in measurements
        ]
        particle_measurements = self._map.sense(particle)
        particle_measurements = [
            (
                self._sensor_range_min - 0.01
                if np.isnan(m) or m < self._sensor_range_min
                else m
            )
            for m in particle_measurements
        ]
        for actual, predicted in zip(
            measurements[:: len(measurements) // len(particle_measurements)],
            particle_measurements,
        ):
            probability += np.log(
                self._gaussian(mu=predicted, sigma=self._sigma_z, x=actual)
            )

        return np.exp(probability)
