import numpy as np
from sklearn.cluster import DBSCAN


class CornerFinder:
    def __init__(self, plot=False):
        self._plot = plot

    # def find_corners(self, scan):
    #     n = len(scan)
    #     areas = [
    #         self.area(scan[i - 1], scan[i], scan[(i + 1) % n]) for i in range(len(scan))
    #     ]
    #     corners_indexes = self.filter_areas(areas)
    #     corners = [
    #         self.get_line_intersection(
    #             (scan[i - 2], scan[i - 1]), (scan[(i + 1) % n], scan[(i + 2) % n])
    #         )
    #         for i in corners_indexes
    #         if np.linalg.norm(
    #             self.get_line_intersection(
    #                 (scan[i - 2], scan[i - 1]), (scan[(i + 1) % n], scan[(i + 2) % n])
    #             )
    #             - scan[i]
    #         )
    #         < 0.3
    #     ]
    #     if self._plot:
    #         self._plot_corners(scan, corners)
    #     return corners
    def find_corners(self, scan):
        """Find corners using angle-based detection"""
        if len(scan) < 5:  # Need minimum points for reliable detection
            return []

        # Parameters
        min_angle_change = np.radians(60)  # Minimum angle change for corner detection
        window_size = 2  # Points on each side to use for line fitting

        corners = []
        n = len(scan)

        for i in range(n):
            # Get points before and after current point
            p_prev = scan[(i - window_size) % n]
            p_curr = scan[i]
            p_next = scan[(i + window_size) % n]

            # Calculate vectors
            v1 = np.array(p_curr) - np.array(p_prev)
            v2 = np.array(p_next) - np.array(p_curr)

            # Skip zero-length vectors
            if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
                continue

            # Calculate angle between vectors
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Ensure valid domain for arccos
            angle = np.arccos(cos_angle)

            # Check if angle indicates a corner
            if angle < (np.pi - min_angle_change):
                # Fit lines and find better corner position
                corner = self.refined_corner_position(scan, i, window_size)
                if corner is not None:
                    corners.append(corner)

        if self._plot:
            self._plot_corners(scan, corners)
        return corners

    def refined_corner_position(self, scan, index, window_size):
        """Find a refined corner position using line fitting"""
        n = len(scan)

        # Get points for line fitting
        points_before = [scan[(index - i) % n] for i in range(1, window_size + 1)]
        points_after = [scan[(index + i) % n] for i in range(1, window_size + 1)]

        # Convert to numpy arrays for easier handling
        points_before = np.array(points_before)
        points_after = np.array(points_after)

        # Fit lines to points before and after
        if len(points_before) < 2 or len(points_after) < 2:
            return None

        # Simple linear regression for line fitting
        x1, y1 = points_before[:, 0], points_before[:, 1]
        x2, y2 = points_after[:, 0], points_after[:, 1]

        try:
            # Line 1: y = m1*x + b1
            A1 = np.vstack([x1, np.ones(len(x1))]).T
            m1, b1 = np.linalg.lstsq(A1, y1, rcond=None)[0]

            # Line 2: y = m2*x + b2
            A2 = np.vstack([x2, np.ones(len(x2))]).T
            m2, b2 = np.linalg.lstsq(A2, y2, rcond=None)[0]

            # Check if lines are nearly parallel
            if abs(m1 - m2) < 0.1:  # Threshold for nearly parallel
                return None

            # Find intersection
            x = (b2 - b1) / (m1 - m2)
            y = m1 * x + b1

            # Check if intersection is too far from original point
            original_point = scan[index]
            distance = np.sqrt(
                (x - original_point[0]) ** 2 + (y - original_point[1]) ** 2
            )

            if distance > 0.5:  # Max distance threshold
                return None

            return (x, y)

        except np.linalg.LinAlgError:
            # Handle vertical or nearly vertical lines
            return None

    def _plot_corners(self, scan, corners):
        import matplotlib.pyplot as plt

        plt.clf()
        plt.plot(*zip(*scan), "b-", label="Scan")
        plt.plot(*zip(*corners), "ro", label="Corners")
        plt.axis("equal")
        plt.pause(0.0001)

    @staticmethod
    def area(a, b, c):
        return 0.5 * abs(
            a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])
        )

    def filter_areas(self, areas):
        """Filter areas using DBSCAN clustering to identify distinct groups."""

        # Empty list check
        if not areas:
            return []

        # Reshape for sklearn
        X = np.array(areas).reshape(-1, 1)

        # Normalize the data to better handle area scale differences
        X_normalized = (X - np.min(X)) / (np.max(X) - np.min(X) + 1e-10)

        # DBSCAN parameters:
        # eps: maximum distance between points in same neighborhood
        # min_samples: minimum points to form dense region
        clustering = DBSCAN(eps=0.05, min_samples=3).fit(X_normalized)

        # Get the labels (-1 represents noise/outliers)
        labels = clustering.labels_

        # Find unique clusters (excluding outliers)
        unique_clusters = np.unique(labels)
        unique_clusters = unique_clusters[unique_clusters != -1]

        # Find the cluster with the largest average area
        cluster_averages = []
        for cluster in unique_clusters:
            indices = np.where(labels == cluster)[0]
            avg = np.mean([areas[i] for i in indices])
            cluster_averages.append((cluster, avg))

        # Get the cluster with largest average
        smallest_cluster = min(cluster_averages, key=lambda x: x[1])[0]
        large_areas_indices = np.where(labels != smallest_cluster)[0]

        # Additionally, add outliers as they might be very large areas
        outlier_indices = np.where(labels == -1)[0]

        return np.concatenate([large_areas_indices, outlier_indices]).tolist()

    @staticmethod
    def get_line_intersection(line1, line2):
        """Get the intersection point of two lines."""
        xdiff = (line1[0][0] - line1[1][0], line2[0][0] - line2[1][0])
        ydiff = (line1[0][1] - line1[1][1], line2[0][1] - line2[1][1])

        def det(a, b):
            return a[0] * b[1] - a[1] * b[0]

        div = det(xdiff, ydiff)
        if div == 0:
            raise ValueError("Lines do not intersect")

        d = (det(*line1), det(*line2))
        x = det(d, xdiff) / div
        y = det(d, ydiff) / div

        return x, y
