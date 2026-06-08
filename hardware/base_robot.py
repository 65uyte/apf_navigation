from abc import ABC, abstractmethod
import numpy as np
from typing import List, Tuple


class BaseRobot(ABC):
    """
    Абстрактний базовий клас (Інтерфейс) для мобільної платформи.
    Визначає єдиний контракт взаємодії (Hardware Abstraction Layer - HAL).
    """

    @abstractmethod
    def get_raw_state(self) -> Tuple[np.ndarray, float]:
        """
        Отримує поточну позицію та орієнтацію робота у глобальній системі координат.

        :return: Кортеж (позиція, кут), де позиція - це np.array([x, y]), а кут - float у радіанах.
        """
        pass

    @abstractmethod
    def set_cmd_vel(self, v: float, omega: float) -> None:
        """
        Встановлює цільові (command) лінійну та кутову швидкості платформи.
        Реалізація цього методу повинна перетворювати (v, omega) у керуючі
        сигнали для конкретних моторів (наприклад, через обернену кінематику).

        :param v: Цільова лінійна швидкість (м/с).
        :param omega: Цільова кутова швидкість (рад/с).
        """
        pass

    @abstractmethod
    def get_lidar_data(self) -> List[np.ndarray]:
        """
        Повертає хмару точок у ЛОКАЛЬНІЙ системі координат робота.

        :return: Список точок (point cloud), де кожна точка - це np.array([x_local, y_local]),
                 що відповідає зафіксованій перешкоді.
        """
        pass

    @abstractmethod
    def emergency_stop(self) -> None:
        """
        Екстрена зупинка всіх рушіїв платформи.
        """
        pass