import ctypes as ct
import json
import math
import numpy as np
import os
import platform
import time

from matplotlib import pyplot as plt
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon, LineString


class Map:
    """Class to perform operations on metric maps."""

    _instance = None
    _initialized = False

    @classmethod
    def get_instance(
        cls,
        json_file=None,
        sensor_range=None,
        sensor_range_min=0.0,
        safety_distance=0.0,
        use_regions=True,
        compiled_intersect=True,
    ):
        """Get or create the Map singleton instance.

        Args:
            json_file: Path to map file, required on first call
            sensor_range: Sensor range in meters, required on first call
            safety_distance: Buffer distance for obstacles
            use_regions: Whether to use region optimization
            compiled_intersect: Whether to use compiled intersection code

        Returns:
            The singleton Map instance
        """
        if cls._instance is None:
            if json_file is None or sensor_range is None:
                raise ValueError(
                    "First Map instantiation requires json_file and sensor_range"
                )
            cls._instance = cls(
                json_file,
                sensor_range,
                sensor_range_min,
                safety_distance,
                use_regions,
                compiled_intersect,
            )
        return cls._instance

    def __init__(
        self,
        json_file: str,
        sensor_range: float,
        sensor_range_min: float = 0.0,
        safety_distance: float = 0.0,
        use_regions: bool = True,
        compiled_intersect: bool = True,
    ):
        """Map class initializer.

        Args:
            json_file: Coordinates of the external boundary and the internal hole vertices.
            sensor_range: Sensor measurement range [m].
            safety_distance: Minimum separation distance the robot should keep with the walls [m].
            use_regions: Split the map in regions to reduce the number of comparisons.
            compiled_intersect: Use compiled intersect library for increased performance.

        """
        # Skip initialization if already done
        if Map._initialized:
            return
        # Load map from JSON file
        with open(json_file, "r") as read_file:
            data = json.load(read_file)

        boundary = data["metric"]["boundary"]
        holes = data["metric"]["holes"]

        # Create a polygon map
        self._map_polygon = Polygon(boundary, holes=holes)
        self._sensor_range_min = sensor_range_min

        # Create a safe map by enlarging obstacles
        self._safe_map_polygon = self._map_polygon.buffer(
            -safety_distance, single_sided=True
        )

        # Create a segment map
        self._map_segments = []

        for i in range(len(boundary) - 1):
            self._map_segments.append([boundary[i], boundary[i + 1]])

        self._map_segments.append([boundary[-1], boundary[0]])

        for hole in holes:
            for i in range(len(hole) - 1):
                self._map_segments.append([hole[i], hole[i + 1]])

            self._map_segments.append([hole[-1], hole[0]])

        # Create a grid map
        try:
            map_size = data["grid"]["size"]
            obstacles = data["grid"]["obstacles"]

            self._grid_map = np.zeros(map_size, np.int8)

            for obstacle in obstacles:
                self._grid_map[tuple(obstacle)] = 1
        except KeyError:
            self._grid_map = None

        # Performance optimizations
        self._sensor_range = sensor_range
        self._seg_bboxes = np.array(
            [
                (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), x0, y0, x1, y1)
                for (x0, y0), (x1, y1) in self._map_segments
            ],
            dtype=np.float64,
        )
        lib = self._init_intersect()
        self._nsegs = self._seg_bboxes.shape[0]

        # bind the batched C routine
        self._map_check = lib.map_check_collision
        self._map_check.argtypes = [
            ct.POINTER(ct.c_double),  # seg_bboxes ptr
            ct.c_int,  # nsegs
            ct.c_double,
            ct.c_double,  # x0, y0
            ct.c_double,
            ct.c_double,  # x1, y1
            ct.POINTER(ct.c_double),  # out_x
            ct.POINTER(ct.c_double),  # out_y
        ]
        self._map_check.restype = ct.c_bool
        self._intersect = self._init_intersect() if compiled_intersect else None
        self._region_segments = self._init_regions() if use_regions else None
        self._compute_times = [0.0, 0.0, 0.0]
        self.iters = 0
        Map._initialized = True

    def bounds(self) -> tuple[float, float, float, float]:
        """Coordinates of a bounding box that contains the map.

        Returns:
            x_min: Bottom left corner x coordinate [m].
            y_min: Bottom left corner y coordinate [m].
            x_max: Top right corner x coordinate [m].
            y_max: Top right corner y coordinate [m].

        """
        return self._map_polygon.bounds

    def check_collision(self, segment, compute_distance=False):
        x0, y0 = segment[0]
        x1, y1 = segment[1]
        # prepare output holders
        xi = ct.c_double()
        yi = ct.c_double()
        # get pointer to flat array
        ptr = self._seg_bboxes.ctypes.data_as(ct.POINTER(ct.c_double))

        hit = self._map_check(
            ptr, self._nsegs, x0, y0, x1, y1, ct.byref(xi), ct.byref(yi)
        )
        if not hit:
            return ([], float("nan"))
        dist = math.hypot(xi.value - x0, yi.value - y0)
        return (xi.value, yi.value), dist

    def contains(self, point: tuple[float, float]) -> bool:
        """Determines whether a point is within the map limits.

        Args:
            point: (x, y) coordinates to check.

        Returns:
            bool: True if the point is inside the map; False otherwise.

        """
        x_min, y_min, x_max, y_max = self._map_polygon.bounds
        if not (x_min < point[0] < x_max and y_min < point[1] < y_max):
            return False
        pt = Point(point[0], point[1])

        return self._safe_map_polygon.contains(pt)

    def crosses(self, segment: list[tuple[float, float]]) -> bool:
        """Determines whether a segment intersects with a wall in the safe environment.

        Args:
            segment: List with two tuples indicating the start and end coordinates [(start), (end)].

        Returns:
            bool: True if the segment intersects with a wall; False otherwise.

        """
        line = LineString(segment)

        return line.crosses(self._safe_map_polygon)

    @property
    def grid_map(self) -> np.ndarray:
        """Grid map getter.

        Returns:
            A 2D matrix containing 1 in cells with obstacles and 0 elsewhere. None if not available.

        """
        return self._grid_map

    def plot(self, axes):
        """Draws the map.

        Args:
            axes: Figure axes.

        Returns:
            axes: Modified axes.

        """
        x_min, y_min, x_max, y_max = self.bounds()

        major_ticks = np.arange(
            math.floor(min(x_min, y_min)), math.ceil(max(x_max, y_max)) + 0.01, 1
        )
        minor_ticks = np.arange(
            math.floor(min(x_min, y_min)), math.ceil(max(x_max, y_max)) + 0.01, 0.5
        )

        axes.set_xticks(major_ticks)
        axes.set_xticks(minor_ticks, minor=True)
        axes.set_yticks(major_ticks)
        axes.set_yticks(minor_ticks, minor=True)

        axes.set_xlim(math.floor(x_min), math.ceil(x_max))
        axes.set_ylim(math.floor(y_min), math.ceil(y_max))
        axes.grid(which="both", alpha=0.33, linestyle="dashed", zorder=1)
        axes.set(xlabel="x [m]", ylabel="y [m]")

        # Plot map
        x, y = self._safe_map_polygon.exterior.xy
        axes.plot(
            x, y, color="gray", alpha=1, linewidth=3, solid_capstyle="round", zorder=2
        )

        x, y = self._map_polygon.exterior.xy
        axes.plot(
            x, y, color="black", alpha=1, linewidth=3, solid_capstyle="round", zorder=3
        )

        for interior, safe_interior in zip(
            self._map_polygon.interiors, self._safe_map_polygon.interiors
        ):
            x, y = safe_interior.xy
            axes.plot(
                x,
                y,
                color="gray",
                alpha=1,
                linewidth=3,
                solid_capstyle="round",
                zorder=2,
            )

            x, y = interior.xy
            axes.plot(
                x,
                y,
                color="black",
                alpha=1,
                linewidth=3,
                solid_capstyle="round",
                zorder=3,
            )

        return axes

    def show(
        self,
        title: str,
        figure_number: int = 1,
        block: bool = True,
        figure_size: tuple[float, float] = (7, 7),
        save_figure: bool = False,
        save_dir: str = "maps",
    ):
        """Displays the map in a figure.

        Args:
            title: Plot title.
            figure_number: Any existing figure with the same value will be overwritten.
            block: True to stop program execution until the figure window is closed.
            figure_size: Figure window dimensions.
            save_figure: True to save figure to a .png file.
            save_dir: Image save directory.

        """
        figure, axes = plt.subplots(1, 1, figsize=figure_size, num=figure_number)
        axes = self.plot(axes)
        axes.set_title(f"Map ({title})")
        figure.tight_layout()  # Reduce white margins

        plt.show(block=block)
        plt.pause(0.0001)  # Wait for 0.1 ms or the figure won't be displayed

        if save_figure:
            save_path = os.path.realpath(
                os.path.join(os.path.dirname(__file__), "..", save_dir)
            )

            if not os.path.isdir(save_path):
                os.makedirs(save_path)

            file_name = title.lower() + ".png"
            file_path = os.path.join(save_path, file_name)
            figure.savefig(file_path)

    def show_regions(
        self,
        title: str,
        figure_number: int = 1,
        block: bool = True,
        figure_size: tuple[float, float] = (7, 7),
        save_figure: bool = False,
        save_dir: str = "maps",
    ):
        """Displays the map segments that belong to each region.

        Args:
            title: Plot title.
            figure_number: Any existing figure with the same value will be overwritten.
            block: True to stop program execution until the figure window is closed.
            figure_size: Figure window dimensions.
            save_figure: True to save figure to a .png file.
            save_dir: Image save directory.

        """
        x_min, y_min, x_max, y_max = self.bounds()
        rows, cols = self._region_segments.shape
        major_ticks = np.arange(min(x_min, y_min), max(x_max, y_max) + 0.01, 1)

        if rows <= 5 and cols <= 5:
            label_size = 8.0
            map_line_width = 2.0
            marker_size = 5.0
            figure, axes = plt.subplots(
                rows,
                cols,
                figsize=figure_size,
                num=figure_number,
                sharex=True,
                sharey=True,
            )
        else:
            label_size = 5.0
            map_line_width = 1.75
            marker_size = 1.5
            figure, axes = plt.subplots(
                rows,
                cols,
                figsize=figure_size,
                num=figure_number,
                sharex=True,
                sharey=True,
                gridspec_kw={"hspace": 0, "wspace": 0},
            )

        for ax in axes.flat:
            ax.set_xlabel("x [m]", fontsize="small")
            ax.set_ylabel("y [m]", fontsize="small")
            ax.label_outer()  # Hide x and tick labels for top plots and y ticks for right plots.

            ax.set_xticks(major_ticks)
            ax.set_yticks(major_ticks)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.tick_params(axis="x", labelsize=label_size, rotation=90)
            ax.tick_params(axis="y", labelsize=label_size)

            ax.grid(which="both", alpha=0.33, linestyle="dashed", zorder=1)

        figure.suptitle(f"Map regions ({title})")
        figure.tight_layout()  # Reduce white margins

        for y in np.arange(y_max - 0.5, y_min, -1):
            for x in np.arange(x_min + 0.5, x_max):
                circle = Point(x, y).buffer(self._sensor_range + 1 / math.sqrt(2))
                cx, cy = circle.exterior.xy

                r, c = m._xy_to_rc((x, y))
                axes[r, c].plot(x, y, "bo", markersize=marker_size)
                axes[r, c].plot(
                    cx,
                    cy,
                    color="green",
                    alpha=1,
                    linewidth=1,
                    linestyle="dashed",
                    zorder=3,
                )

                for s in m._region_segments[r][c]:
                    lx, ly = LineString(s).xy
                    axes[r, c].plot(
                        lx,
                        ly,
                        color="black",
                        linewidth=map_line_width,
                        solid_capstyle="round",
                        zorder=2,
                    )

        plt.show(block=block)

        if save_figure:
            save_path = os.path.realpath(
                os.path.join(os.path.dirname(__file__), "..", save_dir)
            )

            if not os.path.isdir(save_path):
                os.makedirs(save_path)

            file_name = title.lower() + "_regions.png"
            file_path = os.path.join(save_path, file_name)
            figure.savefig(file_path)

    def _init_intersect(self) -> ct.CDLL:
        """Loads a C library to compute intersections faster.

        Returns:
            intersect: An object to call functions in the library.
        """
        library_names = {
            "Windows": "libintersect.dll",
            "Darwin": "libintersect.dylib",
            "Linux": "libintersect.so",
        }

        library_path = os.path.join(
            os.path.dirname(__file__), library_names[platform.system()]
        )
        intersect = ct.CDLL(library_path)

        # Initialize function arguments and return value types
        intersect.segment_intersect.restype = ct.c_bool
        intersect.segment_intersect.argtypes = [
            ct.POINTER(ct.c_double),  # xi
            ct.POINTER(ct.c_double),  # yi
            ct.c_double,
            ct.c_double,  # x0, y0
            ct.c_double,
            ct.c_double,  # x1, y1
            ct.c_double,
            ct.c_double,  # x2, y2
            ct.c_double,
            ct.c_double,
        ]  # x3, y3

        return intersect

    def _init_regions(self) -> np.ndarray:
        """Divides the map in 1x1 m squares and finds the potentially visible segments.

        This function can be further improved by considering occlusions.

        Returns:
            region_segments: A 2D matrix that contains the segments for each region.
        """
        # Obtain map dimensions
        x_min, y_min, x_max, y_max = self.bounds()
        map_rows, map_cols = math.ceil(y_max - y_min), math.ceil(x_max - x_min)

        # Precomputed constants to convert from (x, y) to (row, col) faster
        self._XC = math.floor(map_cols / 2.0)
        self._YR = map_rows - math.ceil(map_rows / 2.0)

        # Find the segments visible from each region
        region_segments = np.zeros((map_rows, map_cols), dtype=list)

        for y in np.arange(y_max - 0.5, y_min, -1):
            for x in np.arange(x_min + 0.5, x_max):
                circle = Point(x, y).buffer(self._sensor_range + 1 / math.sqrt(2))
                segments = []

                for segment in self._map_segments:
                    line = LineString(segment)

                    if line.intersects(circle) and not line.touches(circle):
                        segments.append(segment)

                r, c = self._xy_to_rc((x, y))
                region_segments[r][c] = segments

        return region_segments

    def _xy_to_rc(self, xy: tuple[float, float]) -> tuple[int, int]:
        """Converts (x, y) coordinates of a metric map to (row, col) coordinates of a grid map.

        Args:
            xy: (x, y) [m].

        Returns:
            rc: (row, col) starting from (0, 0) at the top left corner.

        """
        x = math.floor(xy[0])
        y = math.ceil(xy[1])

        row = max(0, int(self._YR - y))
        col = max(0, int(x + self._XC))

        return row, col

    def get_corners(self):
        """Extract all corners from the map polygon.

        Returns:
            list: List of (x, y) tuples representing all corners of the map
        """
        corners = []

        # Get exterior boundary vertices (excluding the closing point which duplicates the first)
        exterior_corners = list(self._map_polygon.exterior.coords)[:-1]
        corners.extend(exterior_corners)

        # Get interior holes vertices
        for interior in self._map_polygon.interiors:
            interior_corners = list(interior.coords)[:-1]
            corners.extend(interior_corners)

        return corners

    def sense(self, particle: tuple[float, float, float], n_rays=8) -> list[float]:
        """Obtains the predicted measurement of every LiDAR ray given the robot's pose.

        Args:
            particle: Particle pose (x, y, theta) [m, m, rad].

        Returns: List of predicted measurements; nan if a sensor is out of range.

        """
        z_hat: list[float] = []
        lidar_rays = self._lidar_rays(particle, tuple(range(n_rays)), 360 / n_rays)
        z_hat = [
            self.check_collision(lidar_ray, compute_distance=True)[1]
            for lidar_ray in lidar_rays
        ]
        z_hat = [(self._sensor_range_min - 0.01 if np.isnan(i) else i) for i in z_hat]
        return z_hat

    def _lidar_rays(
        self,
        pose: tuple[float, float, float],
        indices: tuple[float],
        degree_increment: float = 1.5,
    ) -> list[list[tuple[float, float]]]:
        """Determines the simulated LiDAR ray segments for a given robot pose.

        Args:
            pose: Robot pose (x, y, theta) in [m] and [rad].
            indices: Rays of interest in counterclockwise order (0 for to the forward-facing ray).
            degree_increment: Angle difference of the sensor between contiguous rays [degrees].

        Returns: Ray segments. Format:
                 [[(x0_start, y0_start), (x0_end, y0_end)],
                  [(x1_start, y1_start), (x1_end, y1_end)],
                  ...]

        """
        x, y, theta = pose
        # use math for scalars (faster than np.cos/sin on scalars)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        # sensor offset in robot frame
        x_start = x - 0.035 * cos_t
        y_start = y - 0.035 * sin_t

        # convert degree increment to radians once
        rad_inc = degree_increment * (math.pi / 180.0)
        rng = self._sensor_range

        # build rays with a list‑comp
        return [
            [
                (x_start, y_start),
                (
                    x_start + rng * math.cos(theta + idx * rad_inc),
                    y_start + rng * math.sin(theta + idx * rad_inc),
                ),
            ]
            for idx in indices
        ]


if __name__ == "__main__":
    # Display the full map and its regions
    map_name = "lab03"
    map_path = os.path.realpath(
        os.path.join(os.path.dirname(__file__), "..", "maps", map_name + ".json")
    )

    m = Map(map_path, sensor_range=1.0)
    m.show(
        title=map_name,
        figure_number=1,
        block=False,
        figure_size=(8, 8),
        save_figure=True,
    )
    m.show_regions(
        title=map_name, figure_number=2, figure_size=(8, 8), save_figure=True
    )
