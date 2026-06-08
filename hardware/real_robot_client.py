import numpy as np
import math
from typing import List, Tuple
from hardware.base_robot import BaseRobot

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
except ImportError:
    raise ImportError("Бібліотека rclpy не знайдена. Переконайтеся, що ROS 2 встановлено та налаштовано.")


class RealRobotNode(Node):
    """
    Внутрішній клас ROS 2 вузла для обробки публікацій та підписок.
    """

    def __init__(self, cmd_vel_topic: str = '/cmd_vel', odom_topic: str = '/odom', lidar_topic: str = '/scan'):
        super().__init__('apf_real_robot_client')

        # Публікатор команд швидкості
        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)

        # Підписники на сенсори
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odom_callback, 10)
        self.lidar_sub = self.create_subscription(LaserScan, lidar_topic, self.lidar_callback, 10)

        # Внутрішній стан
        self.current_pos = np.zeros(2)
        self.current_theta = 0.0
        self.latest_scan: LaserScan = None

    def odom_callback(self, msg: Odometry):
        self.current_pos[0] = msg.pose.pose.position.x
        self.current_pos[1] = msg.pose.pose.position.y

        # Перетворення кватерніона у кут Ейлера (yaw)
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.current_theta = math.atan2(siny_cosp, cosy_cosp)

    def lidar_callback(self, msg: LaserScan):
        self.latest_scan = msg


class RealRobotClient(BaseRobot):
    """
    Клієнт для керування реальною мобільною платформою через ROS 2.
    Реалізує інтерфейс BaseRobot.
    """

    def __init__(self, cmd_vel_topic: str = '/cmd_vel', odom_topic: str = '/odom', lidar_topic: str = '/scan'):
        """
        Ініціалізує ROS 2 та створює вузол зв'язку.
        """
        if not rclpy.ok():
            rclpy.init()

        self.node = RealRobotNode(cmd_vel_topic, odom_topic, lidar_topic)

    def _spin_once(self):
        """Обробляє вхідні повідомлення ROS 2."""
        rclpy.spin_once(self.node, timeout_sec=0.01)

    def get_raw_state(self) -> Tuple[np.ndarray, float]:
        """
        Отримує останні дані одометрії.
        """
        self._spin_once()
        return self.node.current_pos.copy(), self.node.current_theta

    def set_cmd_vel(self, v: float, omega: float) -> None:
        """
        Формує та відправляє повідомлення Twist на контролер робота.
        На рівні ROS перетворення у швидкості коліс виконується драйвером бази (base_controller).
        """
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(omega)
        self.node.cmd_pub.publish(msg)

    def get_lidar_data(self, d_0_max=2.0) -> List[np.ndarray]:
        self._spin_once()
        point_cloud = []
        scan = self.node.latest_scan

        if scan is None:
            return point_cloud

        robot_pos = self.node.current_pos
        robot_theta = self.node.current_theta

        # Децимація: беремо кожен 5-й промінь (наприклад, з 400 точок залишиться 80)
        step = 5

        for i in range(0, len(scan.ranges), step):
            distance = scan.ranges[i]

            # Фільтрація: беремо тільки валідні точки ТА ті, що ближче за d_0_max
            if math.isinf(distance) or math.isnan(distance) or distance < scan.range_min or distance > d_0_max:
                continue

            angle = scan.angle_min + i * scan.angle_increment
            global_angle = robot_theta + angle

            x = robot_pos[0] + distance * math.cos(global_angle)
            y = robot_pos[1] + distance * math.sin(global_angle)
            point_cloud.append(np.array([x, y]))

        return point_cloud

    def emergency_stop(self) -> None:
        """
        Відправляє нульові швидкості та зупиняє вузол ROS 2.
        """
        self.set_cmd_vel(0.0, 0.0)
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()