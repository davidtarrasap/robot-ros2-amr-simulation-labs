import datetime
import numpy as np
import os
import pytz
import random
import time
import scipy.spatial
from shapely.geometry import Point

# This try-except enables local debugging of the PRM class
try:
    from amr_planning.maps import Map
except ImportError:
    from maps import Map

from matplotlib import pyplot as plt


class PRM:
    """Class to plan a path to a given destination using probabilistic roadmaps (PRM)."""

    def __init__(
        self,
        map_path: str,
        obstacle_safety_distance=0.08,
        use_grid: bool = False,
        node_count: int = 50,
        grid_size=0.1,
        connection_distance: float = 0.15,
        sensor_range_max: float = 8.0,
    ):
        """Probabilistic roadmap (PRM) class initializer.

        Args:
            map_path: Path to the map of the environment.
            obstacle_safety_distance: Distance to grow the obstacles by [m].
            use_grid: Sample from a uniform distribution when False.
                Use a fixed step grid layout otherwise.
            node_count: Number of random nodes to generate. Only considered if use_grid is False.
            grid_size: If use_grid is True, distance between consecutive nodes in x and y.
            connection_distance: Maximum distance to consider adding an edge between two nodes [m].
            sensor_range_max: Sensor measurement range [m].
        """
        self._map: Map = Map(
            map_path,
            sensor_range=sensor_range_max,
            safety_distance=obstacle_safety_distance,
            compiled_intersect=False,
            use_regions=False,
        )

        self._graph: dict[tuple[float, float], list[tuple[float, float]]] = (
            self._create_graph(
                use_grid,
                node_count,
                grid_size,
                connection_distance,
            )
        )

        self._figure, self._axes = plt.subplots(1, 1, figsize=(7, 7))
        self._timestamp = datetime.datetime.now(
            pytz.timezone("Europe/Madrid")
        ).strftime("%Y-%m-%d_%H-%M-%S")

    def find_path(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """Computes the shortest path from a start to a goal location using the A* algorithm.

        Args:
            start: Initial location in (x, y) [m] format.
            goal: Destination in (x, y) [m] format.

        Returns:
            Path to the destination. The first value corresponds to the initial location.

        """
        # Check if the target points are valid
        if not self._map._map_polygon.contains(Point(start)):
            raise ValueError("Start location is outside the environment.")

        if not self._map._map_polygon.contains(Point(goal)):
            raise ValueError("Goal location is outside the environment.")

        ancestors: dict[tuple[float, float], tuple[float, float]] = (
            {}
        )  # {(x, y: (x_prev, y_prev)}

        # TODO: 4.3. Complete the function body (i.e., replace the code below).

        # Get Start Node (closest node to the start)
        start_index = 1
        _, indices = self._kdtree.query(start, start_index)
        start_node = tuple(self._kdtree.data[indices])
        while self._map.crosses([start, start_node]):
            start_index += 1
            _, indices = self._kdtree.query(start, start_index)
            start_node = tuple(
                self._kdtree.data[indices[-1]]
            )  # Take the last one if multiple

        # Get Goal Node (closest node to the goal)
        goal_index = 1
        _, indices = self._kdtree.query(goal, goal_index)
        goal_node = tuple(self._kdtree.data[indices])
        while self._map.crosses([goal, goal_node]):
            goal_index += 1
            _, indices = self._kdtree.query(goal, goal_index)
            goal_node = tuple(
                self._kdtree.data[indices[-1]]
            )  # Take the last one if multiple

        dist = lambda x, y: np.sqrt((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2)
        h_score = lambda x: dist(x, goal)

        open_list: dict[tuple[float, float], tuple[float, float]] = {
            start_node: (h_score, 0.0)
        }
        closed_list = set()

        while open_list:
            current_node = min(open_list, key=lambda x: open_list[x][0])

            _, g = open_list[current_node]
            del open_list[current_node]
            closed_list.add(current_node)

            adjacent = self._graph[current_node]
            for neighbor in adjacent:
                g_new = g + dist(current_node, neighbor)
                f_new = g_new + h_score(neighbor)
                if (
                    neighbor not in open_list
                    and neighbor not in closed_list
                    or neighbor in open_list
                    and f_new < open_list[neighbor][0]
                ):
                    open_list[neighbor] = (f_new, g_new)
                    ancestors[neighbor] = current_node

                    if goal_node == neighbor:
                        return (
                            [start]
                            + self._reconstruct_path(start_node, goal_node, ancestors)
                            + [goal]
                        )

        return None

    def _find_path_legacy(self, start, goal, start_node, goal_node, ancestors):

        h_score = lambda x: dist(x, goal)
        dist = lambda x, y: np.sqrt((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2)
        values = {start_node: h_score(start_node)}

        costs: dict[tuple[float, float], int] = {start_node: 0}

        while values:
            current_node = min(values, key=lambda x: values[x])

            del values[current_node]

            if goal_node == current_node:
                return (
                    [start]
                    + self._reconstruct_path(start_node, goal_node, ancestors)
                    + [goal]
                )
            adjacent = self._graph[current_node]
            for neighbor in adjacent:
                hypothetical_value = (
                    costs[current_node]
                    + dist(current_node, neighbor)
                    + h_score(neighbor)
                )
                if neighbor not in costs or hypothetical_value < values.get(
                    neighbor, -1
                ):
                    values[neighbor] = hypothetical_value
                    costs[neighbor] = costs[current_node] + dist(current_node, neighbor)
                    ancestors[neighbor] = current_node
        return None

    @staticmethod
    def smooth_path(
        path: list[tuple[float, float]],
        data_weight: float = 0.1,
        smooth_weight: float = 0.3,
        additional_smoothing_points: int = 0,
        tolerance: float = 1e-6,
    ) -> list[tuple[float, float]]:
        """Computes a smooth path from a piecewise linear path.

        Args:
            path: Non-smoothed path to the goal (start location first).
            data_weight: The larger, the more similar the output will be to the original path.
            smooth_weight: The larger, the smoother the output path will be.
            additional_smoothing_points: Number of equally spaced intermediate points to add
                between two nodes of the original path.
            tolerance: The algorithm will stop when after an iteration the smoothed path changes
                less than this value.

        Returns: Smoothed path (initial location first) in (x, y) format.

        """
        # TODO: 4.5. Complete the function body (i.e., load smoothed_path).
        if additional_smoothing_points > 0:
            # Insert additional points between path segments
            expanded_path = []
            for i in range(len(path) - 1):
                expanded_path.append(path[i])
                for j in range(additional_smoothing_points):
                    # Simple linear interpolation
                    t = (j + 1) / (additional_smoothing_points + 1)
                    x = path[i][0] * (1 - t) + path[i + 1][0] * t
                    y = path[i][1] * (1 - t) + path[i + 1][1] * t
                    expanded_path.append((x, y))
            expanded_path.append(path[-1])
            smoothed_path = expanded_path
            path = expanded_path.copy()
        else:
            smoothed_path = path.copy()

        total_change = float("inf")
        while total_change > tolerance:
            total_change = 0
            for i in range(1, len(smoothed_path) - 1):
                change = data_weight * (
                    np.array(path[i]) - np.array(smoothed_path[i])
                ) + smooth_weight * (
                    np.array(smoothed_path[i + 1])
                    + np.array(smoothed_path[i - 1])
                    - 2 * np.array(smoothed_path[i])
                )
                smoothed_path[i] = tuple(np.array(smoothed_path[i]) + change)
                total_change += np.linalg.norm(change)

        return smoothed_path

    def plot(
        self,
        axes,
        path: list[tuple[float, float]] = (),
        smoothed_path: list[tuple[float, float]] = (),
    ):
        """Draws particles.

        Args:
            axes: Figure axes.
            path: Path (start location first).
            smoothed_path: Smoothed path (start location first).

        Returns:
            axes: Modified axes.

        """
        # Plot the nodes
        x, y = zip(*self._graph.keys())
        axes.plot(list(x), list(y), "co", markersize=1)

        # Plot the edges
        for node, neighbors in self._graph.items():
            x_start, y_start = node

            if neighbors:
                for x_end, y_end in neighbors:
                    axes.plot([x_start, x_end], [y_start, y_end], "c-", linewidth=0.25)

        # Plot the path
        if path:
            x_val = [x[0] for x in path]
            y_val = [x[1] for x in path]

            axes.plot(x_val, y_val)  # Plot the path
            axes.plot(
                x_val[1:-1], y_val[1:-1], "bo", markersize=4
            )  # Draw nodes as blue circles

        # Plot the smoothed path
        if smoothed_path:
            x_val = [x[0] for x in smoothed_path]
            y_val = [x[1] for x in smoothed_path]

            axes.plot(x_val, y_val, "y")  # Plot the path
            axes.plot(
                x_val[1:-1], y_val[1:-1], "yo", markersize=2
            )  # Draw nodes as yellow circles

        if path or smoothed_path:
            axes.plot(
                x_val[0], y_val[0], "rs", markersize=7
            )  # Draw a red square at the start location
            axes.plot(
                x_val[-1], y_val[-1], "g*", markersize=12
            )  # Draw a green star at the goal location

        return axes

    def show(
        self,
        title: str = "",
        path=(),
        smoothed_path=(),
        display: bool = False,
        block: bool = False,
        save_figure: bool = False,
        save_dir: str = "images",
    ):
        """Displays the current particle set on the map.

        Args:
            title: Plot title.
            path: Path (start location first).
            smoothed_path: Smoothed path (start location first).
            display: True to open a window to visualize the particle filter evolution in real-time.
                Time consuming. Does not work inside a container unless the screen is forwarded.
            block: True to stop program execution until the figure window is closed.
            save_figure: True to save figure to a .png file.
            save_dir: Image save directory.

        """
        figure = self._figure
        axes = self._axes
        axes.clear()

        axes = self._map.plot(axes)
        axes = self.plot(axes, path, smoothed_path)

        axes.set_title(title)
        figure.tight_layout()  # Reduce white margins

        if display:
            plt.show(block=block)
            plt.pause(0.001)  # Wait for 1 ms or the figure won't be displayed

        if display:
            plt.show(block=block)

        if save_figure:
            save_path = os.path.join(os.path.dirname(__file__), "..", save_dir)

            if not os.path.isdir(save_path):
                os.makedirs(save_path)

            file_name = f"{self._timestamp} {title.lower()}.png"
            file_path = os.path.join(save_path, file_name)
            figure.savefig(file_path)

    def _connect_nodes(
        self,
        graph: dict[tuple[float, float], list[tuple[float, float]]],
        connection_distance: float = 0.15,
    ) -> dict[tuple[float, float], list[tuple[float, float]]]:
        """Connects every generated node with all the nodes that are closer than a given threshold.

        Args:
            graph: A dictionary with (x, y) [m] tuples as keys and empty lists as values.
            connection_distance: Maximum distance to consider adding an edge between two nodes [m].

        Returns: A modified graph with lists of connected nodes as values.

        """
        # TODO: 4.2. Complete the missing function body with your code.
        points = np.array(list(graph.keys()))
        self._kdtree = scipy.spatial.cKDTree(points)
        for point in graph.keys():
            point_tuple = tuple(point) if not isinstance(point, tuple) else point

            close_indices = self._kdtree.query_ball_point(point, connection_distance)

            connections = []
            for idx in close_indices:
                neighbor = tuple(points[idx])

                # Skip self-connections
                if neighbor == point_tuple:
                    continue

                # Check if there's a clear path between points
                if not self._map.crosses([point_tuple, neighbor]):
                    connections.append(neighbor)

            graph[point_tuple] = connections

        return graph

    def _create_graph(
        self,
        use_grid: bool = False,
        node_count: int = 50,
        grid_size=0.1,
        connection_distance: float = 0.15,
    ) -> dict[tuple[float, float], list[tuple[float, float]]]:
        """Creates a roadmap as a graph with edges connecting the closest nodes.

        Args:
            use_grid: Sample from a uniform distribution when False.
                Use a fixed step grid layout otherwise.
            node_count: Number of random nodes to generate. Only considered if use_grid is False.
            grid_size: If use_grid is True, distance between consecutive nodes in x and y.
            connection_distance: Maximum distance to consider adding an edge between two nodes [m].

        Returns: A dictionary with (x, y) [m] tuples as keys and lists of connected nodes as values.
            Key elements are rounded to a fixed number of decimal places to allow comparisons.

        """
        graph = self._generate_nodes(use_grid, node_count, grid_size)
        graph = self._connect_nodes(graph, connection_distance)

        return graph

    def _generate_nodes(
        self, use_grid: bool = False, node_count: int = 50, grid_size=0.1
    ) -> dict[tuple[float, float], list[tuple[float, float]]]:
        """Creates a set of valid nodes to build a roadmap with.

        Args:
            use_grid: Sample from a uniform distribution when False.
                Use a fixed step grid layout otherwise.
            node_count: Number of random nodes to generate. Only considered if use_grid is False.
            grid_size: If use_grid is True, distance between consecutive nodes in x and y.

        Returns: A dictionary with (x, y) [m] tuples as keys and empty lists as values.
            Key elements are rounded to a fixed number of decimal places to allow comparisons.

        """
        graph: dict[tuple[float, float], list[tuple[float, float]]] = {}

        # TODO: 4.1. Complete the missing function body with your code.
        x_min, y_min, x_max, y_max = self._map.bounds()
        if use_grid:
            for x in np.arange(x_min, x_max, grid_size):
                for y in np.arange(y_min, y_max, grid_size):
                    if self._map.contains((x, y)):
                        graph[(x, y)] = []
        else:
            for _ in range(node_count):
                x = (x_max - x_min) * random.random() + x_min
                y = (y_max - y_min) * random.random() + y_min
                while (x, y) in graph or not self._map.contains((x, y)):
                    x = (x_max - x_min) * random.random() + x_min
                    y = (y_max - y_min) * random.random() + y_min

                graph[(round(x, 4), round(y, 4))] = []

        return graph

    def _reconstruct_path(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        ancestors: dict[tuple[int, int], tuple[int, int]],
    ) -> list[tuple[float, float]]:
        """Computes the path from the start to the goal given the ancestors of a search algorithm.

        Args:
            start: Initial location in (x, y) [m] format.
            goal: Goal location in (x, y) [m] format.
            ancestors: Dictionary with (x, y) [m] tuples as keys and the node (x_prev, y_prev) [m]
                from which it was added to the open list as values.

        Returns: Path to the goal (start location first) in (x, y) [m] format.

        """
        path: list[tuple[float, float]] = []

        # TODO: 4.4. Complete the missing function body with your code.
        current_node = goal
        while current_node in ancestors:
            path.append(current_node)
            current_node = ancestors[current_node]

        return path[::-1]


if __name__ == "__main__":
    map_name = "project"
    map_path = os.path.realpath(
        os.path.join(os.path.dirname(__file__), "..", "maps", map_name + ".json")
    )

    # Create the roadmap
    start_time = time.perf_counter()
    prm = PRM(
        map_path, use_grid=True, node_count=250, grid_size=0.1, connection_distance=0.15
    )
    roadmap_creation_time = time.perf_counter() - start_time

    print(f"Roadmap creation time: {roadmap_creation_time:1.3f} s")

    # Find the path
    start_time = time.perf_counter()
    path = prm.find_path(start=(-1.0, -1.0), goal=(-0.6, 1.0))
    pathfinding_time = time.perf_counter() - start_time

    print(f"Pathfinding time: {pathfinding_time:1.3f} s")

    # Smooth the path
    start_time = time.perf_counter()
    smoothed_path = prm.smooth_path(
        path, data_weight=0.1, smooth_weight=0.3, additional_smoothing_points=3
    )
    smoothing_time = time.perf_counter() - start_time

    print(f"Smoothing time: {smoothing_time:1.3f} s")

    prm.show(path=path, smoothed_path=smoothed_path, save_figure=True)
