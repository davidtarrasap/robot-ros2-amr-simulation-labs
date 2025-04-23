import numpy as np
import rclpy.logging
from time import perf_counter
from typing import Callable, List, Tuple, Union, Optional, Any


class MCSampler:
    """
    Monte Carlo Sampler for generating samples from a probability distribution.

    This class implements a Metropolis-Hastings algorithm (a type of Markov Chain
    Monte Carlo method) to sample from complex distributions where direct sampling
    may be difficult. It's particularly useful for robot localization problems
    when the position distribution is non-parametric.
    """

    def __init__(
        self,
        likelihood: Callable[[np.ndarray], float],
        proposal_variance: Union[float, np.ndarray] = 1,
        warmup: int = 50,
        spacing: int = 10,
        max_generating_time: float = 3.0,
    ):
        """
        Initialize the Monte Carlo sampler.

        Args:
            likelihood: Function that evaluates the likelihood of a given state
            proposal_variance: Variance for the proposal distribution
            warmup: Number of initial samples to discard before collecting actual samples
            spacing: Number of iterations between collecting samples to reduce correlation
            max_generating_time: Maximum time (in seconds) allowed for generating samples
        """
        self.likelihood = likelihood
        self.proposal_variance = proposal_variance
        self.warmup = warmup
        self.spacing = spacing
        self.max_generating_time = max_generating_time  # seconds

    def generate_samples(
        self, initial_point: np.ndarray, num_samples: int = 1000
    ) -> np.ndarray:
        """
        Generate samples using the Metropolis-Hastings algorithm.

        This method efficiently generates samples from the target distribution starting from
        an initial point. It implements a modified version of Metropolis-Hastings with
        discrete theta values and optimization for performance.

        Args:
            initial_point: Starting point for the Markov chain
            num_samples: Number of samples to generate

        Returns:
            Array of samples from the target distribution
        """
        t0 = perf_counter()
        # Define the allowed discrete theta values
        theta_values = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])

        # Use direct standard deviations instead of covariance matrix
        proposal_std = np.sqrt(self.proposal_variance)

        samples = []
        current_point = np.array(initial_point)

        # Ensure initial theta is one of the allowed values
        closest_theta_idx = np.argmin(
            [abs((current_point[2] % (2 * np.pi)) - t) for t in theta_values]
        )
        current_point[2] = theta_values[closest_theta_idx]

        current_likelihood = self.likelihood(current_point)
        warmup = 0
        spacing = 0

        while len(samples) < num_samples:
            if perf_counter() - t0 > self.max_generating_time:
                break
            # Generate proposal for x,y more efficiently using normal distribution
            proposal_xy = current_point[:2] + np.random.normal(0, proposal_std, 2)

            # Generate proposal for theta (discrete)
            if np.random.rand() < 0.33:  # 33% chance to change theta
                proposal_theta = theta_values[np.random.randint(0, 4)]
            else:
                proposal_theta = current_point[2]

            # Combine into full proposal point
            proposal_point = np.array([proposal_xy[0], proposal_xy[1], proposal_theta])

            # Only check validity if we're not deep inside the map
            if self.likelihood.is_valid(proposal_point):
                proposal_likelihood = self.likelihood(proposal_point)

                # Calculate acceptance probability
                acceptance_prob = min(
                    1, proposal_likelihood / (current_likelihood + 1e-10)
                )

                # Accept or reject the proposal with optimized random check
                if np.random.random() < acceptance_prob:
                    current_point = proposal_point
                    current_likelihood = proposal_likelihood

                # Store the sample after warmup and spacing
                if warmup >= self.warmup and spacing % self.spacing == 0:
                    samples.append(current_point.copy())
                    spacing += 1
                elif warmup < self.warmup:
                    warmup += 1
                else:
                    spacing += 1

        return np.array(samples)
