import numpy as np
from typing import List

class Environment:
    """
    Локальне середовище.
    Зберігає інформацію про перешкоди на основі даних сенсорів
    у заданому радіусі навколо мобільної платформи
    """

    def __init__(self, resolution: float = 0.25, local_size: float = 5.0):
        """
        :param resolution: Роздільна здатність дискретної сітки для A* (метри).
        :param local_size: Розмір сторони квадратного локального вікна навколо робота (метри).
        """
        self.resolution = resolution
        self.local_size = local_size

        # Множина для зберігання дискретизованих координат перешкод (x, y)
        self.local_obstacles = set()

    def update_local_map(self, robot_pos: np.ndarray, cluster_points: List[np.ndarray]):
        """
        Оновлює локальну карту: додає нові виявлені кластери та видаляє ті,
        що вийшли за межі локального вікна видимості.
        """
        for pt in cluster_points:
            grid_x = round(pt[0] / self.resolution) * self.resolution
            grid_y = round(pt[1] / self.resolution) * self.resolution
            self.local_obstacles.add((grid_x, grid_y))

        # Розрахунок поточних меж вікна
        half_size = self.local_size / 2.0
        min_x, max_x = robot_pos[0] - half_size, robot_pos[0] + half_size
        min_y, max_y = robot_pos[1] - half_size, robot_pos[1] + half_size

        # Фільтрація лише тих точок, які знаходяться в межах вікна.
        self.local_obstacles = {
            (x, y) for (x, y) in self.local_obstacles
            if min_x <= x <= max_x and min_y <= y <= max_y
        }

    def get_local_bounds(self, robot_pos: np.ndarray) -> List[float]:
        """
        Повертає межі поточного локального вікна для алгоритму A*.

        :return: [min_x, min_y, max_x, max_y]
        """
        half_size = self.local_size / 2.0
        return [
            robot_pos[0] - half_size,
            robot_pos[1] - half_size,
            robot_pos[0] + half_size,
            robot_pos[1] + half_size
        ]