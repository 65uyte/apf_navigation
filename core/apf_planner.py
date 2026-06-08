import numpy as np
from typing import List


class APFPlanner:
    """
    Головний планувальник на основі методу штучних потенційних полів (ШПП).
    Включає інтеграцію алгоритму A* для вирішення проблеми локальних мінімумів.
    """

    def __init__(self, k_att: float, k_rep: float, d_0: float, alpha: float = 0.25):
        self.k_att = k_att
        self.k_rep = k_rep
        self.d_0 = d_0
        self.alpha = alpha
        self.prev_f_res = np.array([0.0, 0.0])
        self.last_dir_sign = 1.0
        self.is_escaping = False
        self.local_path: List[np.ndarray] = []
        self.subgoal_idx = 0

    def compute_force(self, current_pos: np.ndarray, goal_pos: np.ndarray,
                      cluster_points: List[np.ndarray],
                      env=None, local_planner=None,
                      is_physically_stuck: bool = False) -> np.ndarray:
        dist_to_global_goal = np.linalg.norm(goal_pos - current_pos)
        f_rep_base = np.array([0.0, 0.0])
        f_rep = np.array([0.0, 0.0])
        emergency_rep = np.array([0.0, 0.0])
        closest_point = None
        min_dist = float('inf')

        if cluster_points:
            for point in cluster_points:
                dist_to_obs = np.linalg.norm(current_pos - point)
                if dist_to_obs < min_dist:
                    min_dist = dist_to_obs
                    closest_point = point

                if dist_to_obs <= self.d_0:
                    diff = current_pos - point
                    unit_rep = diff / dist_to_obs
                    safe_dist = max(dist_to_obs, 0.1)

                    rep_magnitude = self.k_rep * (1.0 / safe_dist - 1.0 / self.d_0) * (1.0 / (safe_dist ** 2))
                    rep_magnitude = min(rep_magnitude, 150.0)
                    f_rep_base += rep_magnitude * unit_rep

                    if safe_dist < 0.35:
                        emergency_rep += 20.0 * np.exp(-safe_dist / 0.15) * unit_rep

            f_rep_norm = np.linalg.norm(f_rep_base)
            f_tan = np.array([0.0, 0.0])

            if not self.is_escaping and f_rep_norm > 0.01 and closest_point is not None:
                v_to_goal = goal_pos - current_pos
                v_to_obs = closest_point - current_pos
                cross_prod = v_to_goal[0] * v_to_obs[1] - v_to_goal[1] * v_to_obs[0]

                if abs(cross_prod) > 0.1:
                    self.last_dir_sign = 1.0 if cross_prod > 0 else -1.0

                f_tan = np.array([-f_rep_base[1], f_rep_base[0]]) * self.last_dir_sign
                f_tan = (f_tan / np.linalg.norm(f_tan)) * (f_rep_norm * 0.7)

            f_rep = f_rep_base + f_tan + emergency_rep

            if dist_to_global_goal < self.d_0:
                f_rep *= (dist_to_global_goal / self.d_0)

        f_att_global = self.k_att * (goal_pos - current_pos)
        f_res_test = f_att_global + f_rep

        is_stuck = is_physically_stuck or (
                    np.linalg.norm(f_res_test) < 0.5 and min_dist < 1.0 and dist_to_global_goal > 1.0)

        if is_stuck and not self.is_escaping and env is not None and local_planner is not None:
            self.local_path = local_planner.plan(current_pos, goal_pos, env)
            if self.local_path and len(self.local_path) > 1:
                self.is_escaping = True
                self.subgoal_idx = 1

        active_goal = goal_pos

        if self.is_escaping:
            current_subgoal = self.local_path[self.subgoal_idx]
            dist_to_subgoal = np.linalg.norm(current_subgoal - current_pos)

            if dist_to_subgoal < 0.4:
                self.subgoal_idx += 1
                if self.subgoal_idx >= len(self.local_path):
                    self.is_escaping = False
                else:
                    current_subgoal = self.local_path[self.subgoal_idx]

            if self.is_escaping:
                active_goal = current_subgoal
                dot_product = np.dot(f_att_global, f_rep)
                if dot_product > 0 and np.linalg.norm(f_rep) < 0.5:
                    self.is_escaping = False
                    active_goal = goal_pos

        direction_to_goal = active_goal - current_pos
        dist_to_active = np.linalg.norm(direction_to_goal)

        if self.is_escaping:
            f_rep *= 0.1
            f_att = (direction_to_goal / max(dist_to_active, 0.1)) * (self.k_att * 2.0)
        else:
            if dist_to_active > 1.0:
                f_att = (direction_to_goal / dist_to_active) * (self.k_att * 3.0)
            else:
                f_att = self.k_att * direction_to_goal

        f_res_raw = f_att + f_rep
        f_res = self.alpha * f_res_raw + (1.0 - self.alpha) * self.prev_f_res
        self.prev_f_res = f_res.copy()

        return f_res