import numpy as np
import heapq
from typing import List, Tuple, Dict


class AStarLocalPlanner:
    """
    Евристичний локальний планувальник на базі A*.
    Використовується виключно для виведення мобільної платформи з локальних мінімумів ШПП.
    """

    def __init__(self, clearance: float = 0.3, max_nodes: int = 1500):
        """
        :param clearance: Безпечна відстань до перешкод (м).
        :param max_nodes: Максимальна кількість досліджених вузлів (запобіжник продуктивності).
        """
        self.clearance = clearance
        self.max_nodes = max_nodes

    @staticmethod
    def heuristic(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        """Евклідова відстань."""
        return np.hypot(a[0] - b[0], a[1] - b[1])

    def is_collision(self, node: Tuple[float, float], env, center_pos: np.ndarray) -> bool:
        """
        Перевірка на зіткнення з використанням швидкого пошуку у множині `local_obstacles`.
        """
        min_x, min_y, max_x, max_y = env.get_local_bounds(center_pos)
        if not (min_x <= node[0] <= max_x and min_y <= node[1] <= max_y):
            return True

        res = env.resolution

        dist_to_start = np.hypot(node[0] - center_pos[0], node[1] - center_pos[1])

        if dist_to_start < 0.4:
            clearance_steps = 0
        else:
            clearance_steps = int(np.ceil(self.clearance / res))

        for dx in range(-clearance_steps, clearance_steps + 1):
            for dy in range(-clearance_steps, clearance_steps + 1):
                check_x = node[0] + dx * res
                check_y = node[1] + dy * res

                # Приведення до формату зберігання в environment.py
                grid_pt = (round(check_x / res) * res, round(check_y / res) * res)
                if grid_pt in env.local_obstacles:
                    return True

        return False

    def plan(self, start_pos: np.ndarray, target_pos: np.ndarray, env) -> List[np.ndarray]:
        """ Побудова шляху від поточної позиції до локальної підцілі. """
        res = env.resolution

        start_node = (round(start_pos[0] / res) * res, round(start_pos[1] / res) * res)
        goal_node = (round(target_pos[0] / res) * res, round(target_pos[1] / res) * res)

        # Якщо старт у перешкоді, шукає шлях без перевірки першої точки
        if self.is_collision(start_node, env, start_pos):
            pass

        open_set = []
        heapq.heappush(open_set, (0.0, start_node))

        came_from: Dict[Tuple[float, float], Tuple[float, float]] = {}
        g_score: Dict[Tuple[float, float], float] = {start_node: 0.0}

        f_score: Dict[Tuple[float, float], float] = {start_node: self.heuristic(start_node, goal_node)}

        motions = [
            (res, 0), (-res, 0), (0, res), (0, -res),
            (res, res), (res, -res), (-res, res), (-res, -res)
        ]

        nodes_expanded = 0
        closest_node = start_node
        min_h = f_score[start_node]

        while open_set:
            if nodes_expanded > self.max_nodes:
                # Якщо ліміт перевищено, повертає шлях до вузла, який був найближче до цілі
                return self._reconstruct_path(came_from, closest_node)

            current = heapq.heappop(open_set)[1]
            nodes_expanded += 1

            if current == goal_node or self.heuristic(current, goal_node) < res:
                return self._reconstruct_path(came_from, current)

            for dx, dy in motions:
                neighbor = (current[0] + dx, current[1] + dy)
                neighbor = (round(neighbor[0] / res) * res, round(neighbor[1] / res) * res)

                if self.is_collision(neighbor, env, start_pos):
                    continue

                cost = np.hypot(dx, dy)
                tentative_g_score = g_score[current] + cost

                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score

                    h = self.heuristic(neighbor, goal_node)
                    f_score[neighbor] = tentative_g_score + h
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

                    # Зберігання найближчого вузла на випадок тайм-ауту пошуку
                    if h < min_h:
                        min_h = h
                        closest_node = neighbor

        # Якщо шлях не знайдено, повертає шлях до найближчої доступної точки
        return self._reconstruct_path(came_from, closest_node)

    @staticmethod
    def _reconstruct_path(came_from: Dict[Tuple[float, float], Tuple[float, float]],
                          current: Tuple[float, float]) -> List[np.ndarray]:
        """Відновлення та згладжування шляху """
        if not came_from:
            return []

        path = [np.array(current)]
        while current in came_from:
            current = came_from[current]
            path.append(np.array(current))

        path.reverse()
        return path