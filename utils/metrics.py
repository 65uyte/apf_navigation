import numpy as np
from typing import List


class PathMetrics:
    """
    Клас для розрахунку критеріїв ефективності побудованого маршруту.
    Використовується для аналізу роботи алгоритму ШПП та порівняння результатів.
    """

    def __init__(self, dt: float = 0.1):
        """
        :param dt: Крок часу (секунди) між ітераціями симуляції/опитуванням датчиків.
        """
        self.dt = dt

    @staticmethod
    def compute_path_length(trajectory: List[np.ndarray]) -> float:
        """
        Обчислює загальну довжину пройденої траєкторії (в метрах).

        :param trajectory: Список точок [x, y], які пройшов робот.
        :return: Довжина шляху.
        """
        if len(trajectory) < 2:
            return 0.0

        # Перетворюємо список у numpy масив для швидких матричних операцій
        traj_array = np.array(trajectory)

        # Обчислюємо вектори переміщення між сусідніми точками
        diffs = np.diff(traj_array, axis=0)

        # Обчислюємо евклідову відстань для кожного кроку і сумуємо їх
        distances = np.linalg.norm(diffs, axis=1)
        total_length = np.sum(distances)

        return total_length

    def compute_travel_time(self, num_steps: int) -> float:
        """
        Обчислює загальний час руху робота до цілі.

        :param num_steps: Кількість ітерацій (кроків) циклу керування.
        :return: Час у секундах.
        """
        return num_steps * self.dt

    @staticmethod
    def compute_smoothness(trajectory_angles: List[float]) -> float:
        """
        Обчислює "гладкість" (smoothness) маршруту на основі сумарної зміни кута курсу.
        Чим менше значення, тим плавніший рух (робот менше петляє і повертається).

        :param trajectory_angles: Список кутів орієнтації робота (theta у радіанах) на кожному кроці.
        :return: Сумарна абсолютна зміна кута (у радіанах).
        """
        if len(trajectory_angles) < 2:
            return 0.0

        total_angle_change = 0.0
        for i in range(1, len(trajectory_angles)):
            # Знаходимо різницю кутів
            diff = trajectory_angles[i] - trajectory_angles[i - 1]

            # Нормалізуємо різницю в межах [-pi, pi], щоб уникнути стрибків через 360 градусів
            diff = np.arctan2(np.sin(diff), np.cos(diff))

            total_angle_change += abs(diff)

        return total_angle_change

    def generate_report(self, trajectory: List[np.ndarray], trajectory_angles: List[float]) -> dict:
        """
        Генерує комплексний звіт з усіма метриками для виведення в консоль або збереження.
        """
        length = self.compute_path_length(trajectory)
        time = self.compute_travel_time(len(trajectory))
        smoothness = self.compute_smoothness(trajectory_angles)

        return {
            "path_length_m": round(length, 3),
            "travel_time_s": round(time, 3),
            "total_rotation_rad": round(smoothness, 3),
            "average_speed_m_s": round(length / time, 3) if time > 0 else 0.0
        }