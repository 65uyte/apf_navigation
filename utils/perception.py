import numpy as np
from typing import List

class LidarProcessor:
    def __init__(self, cluster_threshold: float = 0.3):
        """
        :param cluster_threshold: Максимальна відстань між двома точками одного кластера (м).
        """
        self.cluster_threshold = cluster_threshold

    def extract_obstacles(self, point_cloud: List[np.ndarray], current_pos: np.ndarray) -> List[np.ndarray]:
        """
        Групує точки лідара у кластери та повертає список найближчих точок для кожного кластера.
        """
        if not point_cloud:
            return []

        clusters = []
        current_cluster = [point_cloud[0]]

        # Формування кластерів
        for i in range(1, len(point_cloud)):
            dist_between_points = np.linalg.norm(point_cloud[i] - point_cloud[i-1])
            if dist_between_points < self.cluster_threshold:
                current_cluster.append(point_cloud[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [point_cloud[i]]
        clusters.append(current_cluster)

        # Вибір репрезентативної (найближчої) точки з кожного кластера
        closest_points = []
        for cluster in clusters:
            closest_pt = min(cluster, key=lambda p: np.linalg.norm(current_pos - p))
            closest_points.append(closest_pt)

        return closest_points