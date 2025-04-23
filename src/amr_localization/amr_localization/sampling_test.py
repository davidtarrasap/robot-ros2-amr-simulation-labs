from amr_localization.maps import Map
from amr_localization.MCSampler import MCSampler
import numpy as np
import rclpy.logging
import cProfile
import pstats
import io
from pstats import SortKey
import math


class SamplingTest:
    def __init__(
        self, map_obj, sensor_range_min, sensor_range_max, max_generating_time=3.0
    ):
        self.likelihood_measurement = LikelihoodMeasurement(
            map_obj,
            sensor_range_min,
            sensor_range_max,
        )
        self._sampler = MCSampler(
            self.likelihood_measurement,
            proposal_variance=1,
            warmup=50,
            spacing=10,
            max_generating_time=max_generating_time,
        )

    def test_sampling(self, initial_measurement, initial_pose, num_samples=1000):
        self.likelihood_measurement.set_initial_measurement(initial_measurement)
        # profiler = cProfile.Profile()
        # profiler.enable()

        samples = self._sampler.generate_samples(
            initial_pose,
            num_samples=num_samples,
        )

        # profiler.disable()

        # Print results sorted by cumulative time
        # s = io.StringIO()
        # ps = pstats.Stats(profiler, stream=s).sort_stats(SortKey.CUMULATIVE)
        # ps.print_stats(20)  # Print top 20 time-consuming functions
        # print(s.getvalue())

        return samples


class LikelihoodMeasurement:
    def __init__(self, map_obj, sensor_range_min, sensor_range_max, sigma_z=0.2):
        self._map = map_obj
        self._sensor_range_min = sensor_range_min
        self._sensor_range_max = sensor_range_max
        self._sigma_z = sigma_z

    def set_initial_measurement(self, initial_measurement):
        self._initial_measurement = initial_measurement[
            :: len(initial_measurement) // 8
        ]

    def _measurement_probability(self, pose: tuple[float, float, float]) -> float:
        """Computes the probability of a set of measurements given a pose's pose.

        If a measurement is unavailable (usually because it is out of range), it is replaced with
        the minimum sensor range to perform the computation because the environment is smaller
        than the maximum range.

        Args:
            measurements: Sensor measurements [m].
            pose: pose pose (x, y, theta) [m, m, rad].

        Returns:
            float: Probability.

        """
        # probability = 0.0

        # TODO: 3.8. Complete the missing function body with your code.
        # measurements = [
        #     (
        #         self._sensor_range_min - 0.01
        #         if np.isnan(i) or i < self._sensor_range_min
        #         else i
        #     )
        #     for i in measurements
        # ]
        pose_measurements = np.array(self._map.sense(pose))
        # Vectorized calculation of log probabilities
        diff_squared = np.square(self._initial_measurement - pose_measurements)
        log_probs = -0.5 * (
            np.log(2 * np.pi)
            + 2 * np.log(self._sigma_z)
            + diff_squared / (self._sigma_z**2)
        )

        # Sum log probabilities and exponentiate
        probability = np.sum(log_probs)
        return np.exp(probability)

    def compare_probabilities(
        self,
        pose: tuple[float, float, float],
    ) -> float:
        """Compares the predicted measurement with the actual measurement.

        Args:
            pose: pose pose (x, y, theta) [m, m, rad].
            measurement: Actual measurement from the sensor.

        Returns: Probability of the predicted measurement given the actual measurement.
        """

        probability = self._measurement_probability(pose)
        # Calculate the probability of the predicted measurement given the actual measurement
        # This is a placeholder implementation. Replace with your actual probability calculation.

        return probability

    def is_valid(self, pose: tuple[float, float, float]) -> bool:
        """Checks if the pose is valid.

        Args:
            pose: pose pose (x, y, theta) [m, m, rad].

        Returns: True if the pose is valid, False otherwise.
        """
        return self._map.contains(pose[:2])

    def __call__(self, *args, **kwds):
        return self.compare_probabilities(*args, **kwds)
