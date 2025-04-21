from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node

import math


def generate_launch_description():
    world = "project"
    # start = (0.2, -0.6, math.radians(0))
    start = (0.6, -1.0, math.radians(180))
    # start = (-0.2, -1.0, math.radians(180))
    goal = (-0.6, 1.0)

    particles = 100
    global_localization = False
    start_sigma = (0.1, 0.1, math.radians(5))
    sigma_v = 0.05
    sigma_w = 0.1
    sigma_z = 0.2

    # particle_filter_node = LifecycleNode(
    #     package="amr_localization",
    #     executable="particle_filter",
    #     name="particle_filter",
    #     namespace="",
    #     output="screen",
    #     arguments=["--ros-args", "--log-level", "WARN"],
    #     parameters=[
    #         {
    #             "enable_plot": False,
    #             "global_localization": global_localization,
    #             "initial_pose": start,
    #             "initial_pose_sigma": start_sigma,
    #             "particles": particles,
    #             "sigma_v": sigma_v,
    #             "sigma_w": sigma_w,
    #             "sigma_z": sigma_z,
    #             "world": world,
    #         }
    #     ],
    # )
    localization_node = LifecycleNode(
        package="amr_localization",
        executable="localization",
        # prefix="python3 -m cProfile -o ./prof/ros_profiles/localization.prof",
        name="localization",
        namespace="",
        output="screen",
        arguments=["--ros-args", "--log-level", "WARN"],
        parameters=[
            {
                "enable_plot": False,
                "global_localization": global_localization,
                "initial_pose": start,
                "initial_pose_sigma": start_sigma,
                "particles": particles,
                "sigma_v": sigma_v,
                "sigma_w": sigma_w,
                "sigma_z": sigma_z,
                "world": world,
            }
        ],
    )

    probabilistic_roadmap_node = LifecycleNode(
        package="amr_planning",
        executable="probabilistic_roadmap",
        name="probabilistic_roadmap",
        # prefix="python3 -m cProfile -o ./prof/ros_profiles/roadmap.prof",
        namespace="",
        output="screen",
        arguments=["--ros-args", "--log-level", "WARN"],
        parameters=[
            {
                "connection_distance": 0.15,  # 0.3,
                "enable_plot": False,
                "goal": goal,
                "grid_size": 0.1,
                "node_count": 250,
                "obstacle_safety_distance": 0.15,  # 0.08,
                "smoothing_additional_points": 3,
                "smoothing_data_weight": 0.1,
                "smoothing_smooth_weight": 0.25,
                "use_grid": True,
                "world": world,
            }
        ],
    )

    pure_pursuit_node = LifecycleNode(
        package="amr_control",
        executable="pure_pursuit",
        # prefix="python3 -m cProfile -o ./prof/ros_profiles/pure_pursuit.prof",
        name="pure_pursuit",
        namespace="",
        output="screen",
        arguments=["--ros-args", "--log-level", "WARN"],
        parameters=[{"lookahead_distance": 0.15}],
    )

    coppeliasim_node = LifecycleNode(
        package="amr_simulation",
        executable="coppeliasim",
        # prefix="python3 -m cProfile -o ./prof/ros_profiles/coppeliasim.prof",  # Add this line
        name="coppeliasim",
        namespace="",
        output="screen",
        arguments=["--ros-args", "--log-level", "WARN"],
        parameters=[
            {
                "enable_localization": True,
                "goal": goal,
                "goal_tolerance": 0.1,
                "start": start,
            }
        ],
    )

    # corner_finder_node = LifecycleNode(
    #     package="amr_corner_test",
    #     executable="corner_finder",
    #     name="corner_finder",
    #     namespace="",
    #     output="screen",
    #     arguments=["--ros-args", "--log-level", "WARN"],
    # )

    lifecycle_manager_node = Node(
        package="amr_bringup",
        executable="lifecycle_manager",
        output="screen",
        arguments=["--ros-args", "--log-level", "WARN"],
        parameters=[
            {
                "node_startup_order": (
                    # "particle_filter",
                    "localization",
                    "probabilistic_roadmap",
                    "pure_pursuit",
                    # "corner_finder",
                    "coppeliasim",  # Must be started last
                )
            }
        ],
    )

    return LaunchDescription(
        [
            # particle_filter_node,
            localization_node,
            probabilistic_roadmap_node,
            pure_pursuit_node,
            # corner_finder_node,
            coppeliasim_node,
            lifecycle_manager_node,  # Must be launched last
        ]
    )
