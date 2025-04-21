import numpy as np
import rclpy.logging


class MCSampler:
    """
    Monte Carlo Sampler for generating samples from a given distribution.
    """

    def __init__(self, likelihood, proposal_variance=1, warmup=50, spacing=10):

        self.likelihood = likelihood
        self.proposal_variance = proposal_variance
        self.warmup = warmup
        self.spacing = spacing

    def generate_samples(self, initial_point, num_samples=1000):
        """
        Generate samples from the distribution with discrete theta values.

        Args:
            initial_point: Initial starting point (x, y, theta)
            num_samples (int): Number of samples to generate.

        Returns:
            list: List of generated samples.
        """
        # Define the allowed discrete theta values
        theta_values = [0, np.pi / 2, np.pi, 3 * np.pi / 2]

        # Create proposal covariance for x,y only (not theta)
        proposal_cov_xy = np.eye(2) * self.proposal_variance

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
            # Generate proposal for x,y (continuous)
            proposal_xy = np.random.multivariate_normal(
                current_point[:2], proposal_cov_xy
            )

            # Generate proposal for theta (discrete)
            # Either choose the current theta or pick a new one with 33% probability
            if np.random.rand() < 0.33:  # 33% chance to change theta
                proposal_theta = np.random.choice(theta_values)
            else:
                proposal_theta = current_point[2]

            # Combine into full proposal point
            proposal_point = np.array([proposal_xy[0], proposal_xy[1], proposal_theta])

            if self.likelihood.is_valid(proposal_point):
                proposal_likelihood = self.likelihood(proposal_point)

                # Calculate acceptance probability
                acceptance_prob = min(
                    1, proposal_likelihood / (current_likelihood + 1e-10)
                )

                # Accept or reject the proposal
                if np.random.rand() < acceptance_prob:
                    current_point = proposal_point
                    current_likelihood = proposal_likelihood

                # Store the sample after warmup and spacing
                if warmup >= self.warmup and spacing % self.spacing == 0:
                    samples.append(
                        current_point.copy()
                    )  # Make a copy to avoid reference issues
                    spacing += 1
                elif warmup < self.warmup:
                    warmup += 1
                else:
                    spacing += 1

        return np.array(samples)
