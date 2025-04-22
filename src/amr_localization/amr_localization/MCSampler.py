import numpy as np
import rclpy.logging
from time import perf_counter


class MCSampler:
    """
    Monte Carlo Sampler for generating samples from a given distribution.
    """

    def __init__(self, likelihood, proposal_variance=1, warmup=50, spacing=10, max_generating_time=3.0):

        self.likelihood = likelihood
        self.proposal_variance = proposal_variance
        self.warmup = warmup
        self.spacing = spacing
        self.max_generating_time = max_generating_time  # seconds

    def generate_samples(self, initial_point, num_samples=1000):
        """Generate samples more efficiently."""
        t0 = perf_counter()
        # Define the allowed discrete theta values
        theta_values = np.array([0, np.pi/2, np.pi, 3*np.pi/2])
        
        # Use direct standard deviations instead of covariance matrix
        proposal_std = np.sqrt(self.proposal_variance)
        
        samples = []
        current_point = np.array(initial_point)
        
        # Ensure initial theta is one of the allowed values
        closest_theta_idx = np.argmin([abs((current_point[2] % (2*np.pi)) - t) for t in theta_values])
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
                acceptance_prob = min(1, proposal_likelihood / (current_likelihood + 1e-10))
                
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
