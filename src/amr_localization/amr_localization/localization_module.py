from abc import ABC, abstractmethod


class LocalizationModule(ABC):

    def __init__(self):
        super().__init__()
        self._pose = None

    @property
    def pose(self):
        return self._pose

    @abstractmethod
    def move(self, z_v, z_w):
        pass

    @abstractmethod
    def correct(self, z):
        pass

    @abstractmethod
    def show(self, title):
        pass
