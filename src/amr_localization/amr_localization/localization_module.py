from abc import ABC, abstractmethod
from typing import Tuple, List, Optional


class LocalizationModule(ABC):
    """
    Abstract base class defining the interface for robot localization algorithms.

    This class provides a common interface for localization methods such as
    Particle Filter or Extended Kalman Filter. Concrete implementations must
    provide methods for motion updates, measurement correction, and visualization.
    """

    def __init__(self) -> None:
        """
        Initialize the localization module.

        Sets the initial pose to None, indicating that the robot position is unknown.
        """
        super().__init__()
        self._pose: Optional[Tuple[float, float, float]] = None

    @property
    def pose(self) -> Optional[Tuple[float, float, float]]:
        """
        Get the current estimated robot pose.

        Returns:
            The current robot pose as (x, y, theta) in [m, m, rad],
            or None if the pose hasn't been initialized
        """
        return self._pose

    @abstractmethod
    def move(self, z_v: float, z_w: float) -> None:
        """
        Update the state estimate based on motion commands (prediction step).

        This method implements the motion model to predict how the robot's state
        changes given control inputs.

        Args:
            z_v: Linear velocity measurement in m/s
            z_w: Angular velocity measurement in rad/s
        """
        pass

    @abstractmethod
    def correct(
        self, z: List[float]
    ) -> Tuple[bool, Optional[Tuple[float, float, float]]]:
        """
        Update the state estimate based on sensor measurements (correction step).

        This method implements the measurement model to correct the predicted state
        using sensor data.

        Args:
            z: Sensor measurements (typically LiDAR distances)

        Returns:
            tuple containing:
                bool: Success indicator for the correction step
                Optional[Tuple[float, float, float]]: Updated pose estimate (x, y, theta)
        """
        pass

    @abstractmethod
    def show(self, title: str) -> None:
        """
        Visualize the current state of the localization algorithm.

        Args:
            title: Title for the visualization
        """
        pass
