import numpy as np
import matplotlib.pyplot as plt


class CornerFinder:
    def __init__(self, plot=False):
        self._plot = plot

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
        window = 3
        curvatures = np.zeros(n)

        scan_points = np.array(scan)
        for i in range(n):
            prev_pt = scan_points[(i - window) % n]
            curr_pt = scan_points[i]
            next_pt = scan_points[(i + window) % n]

            v1 = prev_pt - curr_pt
            v2 = next_pt - curr_pt

            # Normalize vectors
            v1 = v1 / (np.linalg.norm(v1) + 1e-10)
            v2 = v2 / (np.linalg.norm(v2) + 1e-10)

            # Calculate curvature - dot product of normalized vectors
            curvatures[i] = np.abs(np.dot(v1, v2))

        # Only process points with low curvature values (sharp corners have low dot product)
        corner_candidates = np.where(curvatures < 0.7)[0]

        # Process only promising candidates (huge speedup)
        for i in corner_candidates:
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
                if np.all(
                    [
                        np.linalg.norm(np.array(corner) - np.array(c))
                        > min_corner_distance
                        for c in filtered_corners
                    ]
                ):
                    filtered_corners.append(corner)

        if self._plot:
            self._plot_corners(scan, filtered_corners)

        return np.array(filtered_corners)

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

        plt.clf()
        plt.plot(*zip(*scan), "bo", markersize=2, label="Scan")
        plt.plot(*zip(*corners), "ro", label="Corners")
        plt.axis("equal")
        plt.pause(0.0001)
