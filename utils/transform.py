import numpy as np
from typing import List


def local_to_global(local_points: List[np.ndarray], robot_pos: np.ndarray, robot_theta: float) -> List[np.ndarray]:
    if not local_points:
        return []

    pts_array = np.array(local_points)

    c, s = np.cos(robot_theta), np.sin(robot_theta)
    rotation_matrix = np.array([[c, -s],
                                [s, c]])

    global_pts = np.dot(pts_array, rotation_matrix.T) + robot_pos

    return list(global_pts)