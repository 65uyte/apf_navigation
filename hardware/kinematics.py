import numpy as np
from typing import Tuple

def force_to_velocities(f_res: np.ndarray, current_theta: float, k_w: float = 2.0,
                        v_max: float = 1.0, omega_max: float = 2.0) -> Tuple[float, float]:
    f_mag = np.linalg.norm(f_res)
    if f_mag < 0.05:
        return 0.0, 0.0

    theta_d = np.arctan2(f_res[1], f_res[0])
    e_theta = np.arctan2(np.sin(theta_d - current_theta), np.cos(theta_d - current_theta))

    omega = k_w * e_theta
    omega = np.clip(omega, -omega_max, omega_max)

    # Якщо вектор сили вказує вбік або назад (кути >= 90 градусів), косинус <= 0.
    # Функція max(0.0, cos) обнуляє лінійну швидкість (v=0).
    direction_factor = max(0.0, np.cos(e_theta))

    f_norm = np.tanh(f_mag / 2.0)

    # експонента для плавного гальмування при малих відхиленнях
    v = v_max * f_norm * direction_factor * np.exp(-1.0 * abs(e_theta))

    return float(v), float(omega)

class DifferentialDriveKinematics:
    """
    Клас оберненої та прямої кінематики для платформи з диференціальним приводом.
    """

    def __init__(self, wheel_radius: float, track_width: float, max_wheel_speed: float = None):
        self.R = wheel_radius
        self.L = track_width
        self.max_wheel_speed = max_wheel_speed

    def inverse_kinematics(self, v: float, omega: float) -> Tuple[float, float]:
        """
        Обернена кінематика: трансляція (v, omega) у швидкості коліс.
        """
        w_l = (v - (self.L / 2.0) * omega) / self.R
        w_r = (v + (self.L / 2.0) * omega) / self.R

        # Пропорційне масштабування при перевищенні лімітів моторів
        if self.max_wheel_speed is not None:
            max_calculated = max(abs(w_l), abs(w_r))
            if max_calculated > self.max_wheel_speed:
                scale = self.max_wheel_speed / max_calculated
                w_l *= scale
                w_r *= scale

        return w_l, w_r

    def forward_kinematics(self, w_l: float, w_r: float) -> Tuple[float, float]:
        """
        Пряма кінематика: розрахунок (v, omega) на основі даних енкодерів коліс.
        """
        v = (self.R / 2.0) * (w_r + w_l)
        omega = (self.R / self.L) * (w_r - w_l)
        return v, omega