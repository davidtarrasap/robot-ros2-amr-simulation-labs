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

    # def find_corners(self, scan):
    #     """Find corners using regression-first approach"""
    #     if len(scan) < 5:  # Need minimum points for reliable detection
    #         return []

    #     # Parameters
    #     min_angle_change = np.radians(70)  # Minimum angle change for corner detection
    #     window_size = 2  # Points on each side to use for line fitting
    #     max_distance = 0.4  # Maximum distance from original point

    #     corners = []
    #     n = len(scan)

    #     for i in range(n):
    #         # Get points for line fitting
    #         points_before = [scan[(i - j) % n] for j in range(1, window_size + 1)]
    #         points_after = [scan[(i + j) % n] for j in range(1, window_size + 1)]

    #         # Convert to numpy arrays
    #         points_before = np.array(points_before)
    #         points_after = np.array(points_after)

    #         # Skip if not enough points
    #         if len(points_before) < 2 or len(points_after) < 2:
    #             continue

    #         # Simple linear regression for line fitting
    #         x1, y1 = points_before[:, 0], points_before[:, 1]
    #         x2, y2 = points_after[:, 0], points_after[:, 1]

    #         try:
    #             # Line 1: y = m1*x + b1
    #             A1 = np.vstack([x1, np.ones(len(x1))]).T
    #             m1, b1 = np.linalg.lstsq(A1, y1, rcond=None)[0]

    #             # Line 2: y = m2*x + b2
    #             A2 = np.vstack([x2, np.ones(len(x2))]).T
    #             m2, b2 = np.linalg.lstsq(A2, y2, rcond=None)[0]

    #             # Check if lines are nearly parallel
    #             if abs(m1 - m2) < 0.1:  # Threshold for nearly parallel
    #                 continue

    #             # Calculate angle between regression lines
    #             # Convert slopes to direction vectors
    #             v1 = np.array([1, m1])
    #             v2 = np.array([1, m2])

    #             # Normalize vectors
    #             v1 = v1 / np.linalg.norm(v1)
    #             v2 = v2 / np.linalg.norm(v2)

    #             # Calculate angle
    #             cos_angle = np.dot(v1, v2)
    #             cos_angle = np.clip(cos_angle, -1.0, 1.0)
    #             angle = np.arccos(cos_angle)

    #             # Check if angle indicates a corner
    #             if angle < (np.pi - min_angle_change):
    #                 # Find intersection point
    #                 x = (b2 - b1) / (m1 - m2)
    #                 y = m1 * x + b1

    #                 # Check if intersection is too far from original point
    #                 original_point = scan[i]
    #                 distance = np.sqrt(
    #                     (x - original_point[0]) ** 2 + (y - original_point[1]) ** 2
    #                 )

    #                 if distance <= max_distance:
    #                     corners.append((x, y))

    #         except np.linalg.LinAlgError:
    #             # Handle cases where linear regression fails
    #             continue

    #     # Optional: Filter nearby corners
    #     filtered_corners = []
    #     if corners:
    #         # Sort corners by x-coordinate for consistent processing
    #         corners.sort(key=lambda c: c[0])

    #         # Add first corner
    #         filtered_corners.append(corners[0])

    #         # Add subsequent corners if they're far enough from previous corners
    #         min_corner_distance = 0.3
    #         for corner in corners[1:]:
    #             if all(
    #                 np.linalg.norm(np.array(corner) - np.array(c)) > min_corner_distance
    #                 for c in filtered_corners
    #             ):
    #                 filtered_corners.append(corner)

    #     if self._plot:
    #         self._plot_corners(scan, filtered_corners)

    #     return filtered_corners
    def find_corners(self, scan):
        """Find corners using regression-first approach with improved filtering"""
        if len(scan) < 5:
            return []

        # Parameters
        min_angle_change = np.radians(70)

        max_distance = 0.25
        fit_error_threshold = 0.01  # parameter to check line fit quality

        corners = []
        n = len(scan)
        window_distance = 0.1

        for i in range(n):
            window_size = 3
            while (
                np.linalg.norm(scan[i] - scan[(i + window_size) % n]) < window_distance
                or np.linalg.norm(scan[i] - scan[(i - window_size) % n])
                < window_distance
            ):
                window_size += 1
                if window_size >= n // 2:
                    break
            # Get points for line fitting - using more points
            points_before = [scan[(i - j) % n] for j in range(1, window_size + 1)]
            points_after = [scan[(i + j) % n] for j in range(1, window_size + 1)]

            points_before = np.array(points_before)
            points_after = np.array(points_after)

            if len(points_before) < 2 or len(points_after) < 2:
                continue

            # Check if points are nearly collinear before proceeding
            if self._check_collinearity(
                np.vstack((points_before, scan[i], points_after))
            ):
                continue

            x1, y1 = points_before[:, 0], points_before[:, 1]
            x2, y2 = points_after[:, 0], points_after[:, 1]

            try:
                # Fit lines
                discontinuity = self.detect_discontinuities(scan, window_size, i)
                if discontinuity is not None:
                    corners.append(discontinuity)
                    continue
                A1 = np.vstack([x1, np.ones(len(x1))]).T
                m1, b1 = np.linalg.lstsq(A1, y1, rcond=None)[0]

                A2 = np.vstack([x2, np.ones(len(x2))]).T
                m2, b2 = np.linalg.lstsq(A2, y2, rcond=None)[0]

                # Check quality of line fits to filter out noisy segments
                fit_error1 = np.mean(np.abs(m1 * x1 + b1 - y1))
                fit_error2 = np.mean(np.abs(m2 * x2 + b2 - y2))

                if fit_error1 > fit_error_threshold or fit_error2 > fit_error_threshold:
                    continue

                # Stricter check for parallel lines
                if abs(m1 - m2) < 0.15:  # Increased from 0.1
                    continue
                # Calculate angle between regression lines
                # Convert slopes to direction vectors
                v1 = np.array([1, m1])
                v2 = np.array([1, m2])

                # Normalize vectors
                v1 = v1 / np.linalg.norm(v1)
                v2 = v2 / np.linalg.norm(v2)

                # Calculate angle
                cos_angle = np.dot(v1, v2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)

                # Check if angle indicates a corner
                if (angle < (np.pi - min_angle_change)) or (
                    angle > (np.pi + min_angle_change)
                ):
                    # Find intersection point
                    x = (b2 - b1) / (m1 - m2)
                    y = m1 * x + b1

                    # Check if intersection is reasonable
                    original_point = scan[i]
                    distance = np.sqrt(
                        (x - original_point[0]) ** 2 + (y - original_point[1]) ** 2
                    )

                    if distance <= max_distance:
                        corners.append((x, y))

            except np.linalg.LinAlgError:
                # Handle cases where linear regression fails
                continue

        # Optional: Filter nearby corners

        # Combine both types

        filtered_corners = []
        if corners:
            # Sort corners by x-coordinate for consistent processing
            corners.sort(key=lambda c: c[0])

            # Add first corner
            filtered_corners.append(corners[0])

            # Add subsequent corners if they're far enough from previous corners
            min_corner_distance = 0.3
            for corner in corners[1:]:
                if all(
                    np.linalg.norm(np.array(corner) - np.array(c)) > min_corner_distance
                    for c in filtered_corners
                ):
                    filtered_corners.append(corner)

        if self._plot:
            self._plot_corners(scan, filtered_corners)

    def _check_collinearity(self, points, threshold=0.02):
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

    def detect_discontinuities(self, scan, window_size, i, threshold=0.2):
        """Detect significant discontinuities in the scan data."""
        if len(scan) < 3 or window_size < 5:
            return None

        n = len(scan)

        p_curr = np.array(scan[i])
        p_next = np.array(scan[(i + 1) % n])

        # Calculate distance between adjacent points
        dist = np.linalg.norm(p_curr - p_next)

        # If distance exceeds threshold, mark as discontinuity
        if dist > threshold:
            # Store the endpoint of the wall as a corner
            return scan[i]

        return None

    def _plot_corners(self, scan, corners):
        import matplotlib.pyplot as plt

        plt.clf()
        plt.plot(*zip(*scan), "bo", markersize=2, label="Scan")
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
