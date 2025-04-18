import numpy as np


class MCSampler:
    """
    Monte Carlo Sampler for generating samples from a given distribution.
    """

    def __init__(self, likelihood, proposal_variance=1, warmup=50, spacing=10):
        """ """
        self.likelihood = likelihood
        self.proposal_variance = proposal_variance
        self.warmup = warmup
        self.spacing = spacing

    def generate_samples(self, initial_point, num_samples=1000):
        """
        Generate samples from the distribution.

        Args:
            num_samples (int): Number of samples to generate.

        Returns:
            list: List of generated samples.
        """
        proposal_cov = np.eye(len(initial_point)) * self.proposal_variance
        samples = []
        current_point = initial_point
        current_likelihood = self.likelihood(current_point)
        while len(samples) < num_samples:
            # Generate a proposal point
            proposal_point = np.random.multivariate_normal(current_point, proposal_cov)
            if self.likelihood.is_valid(proposal_point):
                proposal_likelihood = self.likelihood(proposal_point)

                # Calculate acceptance probability
                acceptance_prob = min(1, proposal_likelihood / current_likelihood)

                # Accept or reject the proposal
                if np.random.rand() < acceptance_prob:
                    current_point = proposal_point
                    current_likelihood = proposal_likelihood

                # Store the sample after warmup and spacing
                if len(samples) >= self.warmup and len(samples) % self.spacing == 0:
                    samples.append(current_point)
        return samples
