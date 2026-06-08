from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple


class StateEstimator(ABC):
    """
    Абстрактний базовий клас для системи оцінки стану робота.
    Ізолює алгоритми локалізації від логіки керування.
    """

    @abstractmethod
    def update(self) -> None:
        """
        Оновлює внутрішній стан. Викликається на кожній ітерації головного циклу.
        """
        pass

    @abstractmethod
    def get_pose(self) -> Tuple[np.ndarray, float]:
        """
        Повертає оцінену позицію та орієнтацію.
        :return: Кортеж (np.array([x, y]), theta_in_radians)
        """
        pass


class IdealStateEstimator(StateEstimator):
    """
    Оцінювач для роботи в симуляторі (CoppeliaSim або MockKinematicRobot).
    Припускає, що апаратний рівень повертає ідеальні координати без шуму.
    """

    def __init__(self, robot_hardware):
        """
        :param robot_hardware: Об'єкт, що успадковує BaseRobot.
        """
        self.robot = robot_hardware
        self.pos = np.zeros(2)
        self.theta = 0.0

    def update(self) -> None:
        self.pos, self.theta = self.robot.get_raw_state()

    def get_pose(self) -> Tuple[np.ndarray, float]:
        return self.pos.copy(), self.theta