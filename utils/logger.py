import csv
import numpy as np

class Logger:
    """
    Клас для запису параметрів руху платформи.
    Зберігає дані в оперативній пам'яті під час роботи, записує на диск при виклику save().
    """

    def __init__(self, filename: str = "nav_log.csv"):
        """
        :param filename: Ім'я файлу для збереження результатів.
        """
        self.filename = filename
        self.data = []
        # Заголовки синхронізовано з параметрами, які записуються
        self.headers = ["time_s", "x_m", "y_m", "theta_rad", "v_m_s", "omega_rad_s", "num_clusters"]

    def log_state(self, time: float, pos: np.ndarray, theta: float, v: float, omega: float, num_clusters: int) -> None:
        """
        Додає поточний стан системи до буфера.

        :param time: Поточний час симуляції.
        :param pos: Координати [x, y].
        :param theta: Кут орієнтації (радіани).
        :param v: Задана лінійна швидкість.
        :param omega: Задана кутова швидкість.
        :param num_clusters: Кількість виявлених кластерів перешкод.
        """
        # Збереження у вигляді списку для швидкого запису через csv.writerows
        self.data.append([time, pos[0], pos[1], theta, v, omega, num_clusters])

    def save(self) -> None:
        """
        Записує накопичені дані у CSV-файл.
        """
        try:
            with open(self.filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(self.headers)
                writer.writerows(self.data)
            print(f"Дані навігації збережено у файл: {self.filename}")
        except IOError as e:
            print(f"Помилка запису у файл {self.filename}: {e}")