import numpy as np
from typing import List, Tuple
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

from hardware.base_robot import BaseRobot
from hardware.kinematics import DifferentialDriveKinematics


class CoppeliaClient(BaseRobot):
    """
    Клієнт для взаємодії з симулятором CoppeliaSim через ZeroMQ Remote API.
    Реалізує інтерфейс BaseRobot.
    """

    def __init__(self,
                 max_wheel_speed: float = 20.0,
                 robot_name: str = '/PioneerP3DX',
                 left_motor_name: str = '/leftMotor',
                 right_motor_name: str = '/rightMotor',
                 lidar_name: str = '/fastHokuyo'):

        self.client = RemoteAPIClient()
        self.sim = self.client.getObject('sim')

        self.robot_handle = self.sim.getObject(robot_name)
        self.left_motor = self.sim.getObject(left_motor_name)
        self.right_motor = self.sim.getObject(right_motor_name)

        try:
            self.lidar_handle = self.sim.getObject(lidar_name)
        except Exception as e:
            self.lidar_handle = None
            print(f"Попередження: Лідар {lidar_name} не знайдено у сцені: {e}")

        # Синхронний режим для стабільності симуляції
        self.client.setStepping(True)
        self.sim.startSimulation()

        # визначення параметрів шасі
        wheel_radius, track_width = self.get_robot_physical_params(left_motor_name)

        self.kinematics = DifferentialDriveKinematics(
            wheel_radius=wheel_radius,
            track_width=track_width,
            max_wheel_speed=max_wheel_speed
        )

    def get_robot_physical_params(self, left_motor_path: str) -> Tuple[float, float]:
        pos_l = self.sim.getObjectPosition(self.left_motor, self.sim.handle_world)
        pos_r = self.sim.getObjectPosition(self.right_motor, self.sim.handle_world)
        track_width = float(np.linalg.norm(np.array(pos_l) - np.array(pos_r)))

        try:
            left_wheel = self.sim.getObject(left_motor_path + '/leftWheel')
        except Exception:
            children = self.sim.getObjectsInTree(self.left_motor, self.sim.handle_all, 1)
            left_wheel = children[1] if len(children) > 1 else self.left_motor

        _, min_x = self.sim.getObjectFloatParameter(left_wheel, self.sim.objfloatparam_objbbox_min_x)
        _, max_x = self.sim.getObjectFloatParameter(left_wheel, self.sim.objfloatparam_objbbox_max_x)

        wheel_radius = (max_x - min_x) / 2.0

        return wheel_radius, track_width

    def get_raw_state(self) -> Tuple[np.ndarray, float]:
        pos = self.sim.getObjectPosition(self.robot_handle, self.sim.handle_world)
        ori = self.sim.getObjectOrientation(self.robot_handle, self.sim.handle_world)

        current_pos = np.array([pos[0], pos[1]])
        current_theta = ori[2]

        return current_pos, current_theta

    def set_cmd_vel(self, v: float, omega: float) -> None:
        try:
            w_l, w_r = self.kinematics.inverse_kinematics(v, omega)
            self.sim.setJointTargetVelocity(self.left_motor, w_l)
            self.sim.setJointTargetVelocity(self.right_motor, w_r)
            self.client.step()
        except Exception as e:
            print(f"Критична помилка зв'язку з CoppeliaSim: {e}")
            raise SystemExit

    def get_lidar_data(self) -> List[np.ndarray]:
        point_cloud = []
        if self.lidar_handle is None:
            return point_cloud

        try:
            script_handle = self.sim.getScript(self.sim.scripttype_childscript, self.lidar_handle)
            # Невикористані зміннні ігноріються
            _, ret_floats, _, _ = self.sim.callScriptFunction(
                'getLidarData', script_handle, [], [], [], ''
            )

            if ret_floats:
                num_rays = len(ret_floats)
                fov = 240.0 * np.pi / 180.0
                start_angle = -fov / 2.0
                angle_step = fov / (num_rays - 1) if num_rays > 1 else 0.0
                max_distance = 5.0

                for i, distance in enumerate(ret_floats):
                    if distance < max_distance * 0.9999:
                        angle = start_angle + i * angle_step
                        x = distance * np.cos(angle)
                        y = distance * np.sin(angle)
                        point_cloud.append(np.array([x, y]))

        except Exception as e:
            print(f"Помилка отримання даних лідара: {e}")

        return point_cloud

    def emergency_stop(self) -> None:
        self.sim.setJointTargetVelocity(self.left_motor, 0.0)
        self.sim.setJointTargetVelocity(self.right_motor, 0.0)
        self.sim.stopSimulation()

    def get_goal_position(self) -> List[float] | None:
        try:
            goal_handle = self.sim.getObject('/Win')
            pos = self.sim.getObjectPosition(goal_handle, self.sim.handle_world)
            return [pos[0], pos[1]]
        except Exception as e:
            print(f"Попередження: Об'єкт '/Win' не знайдено у сцені. ({e})")
            return None