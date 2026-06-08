import time
import numpy as np
import yaml

from core.environment import Environment
from perception.state_estimator import IdealStateEstimator
from core.apf_planner import APFPlanner
from core.global_planner import AStarLocalPlanner
from hardware.kinematics import force_to_velocities
from hardware.coppelia_client import CoppeliaClient
from utils.logger import Logger
from utils.visualizer import plot_simulation_results
from utils.transform import local_to_global
from utils.perception import LidarProcessor


def load_config(filepath: str) -> dict:
    with open(filepath, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)


def main():
    max_accel = 0.6
    max_alpha = 2.0
    current_v = 0.0
    current_omega = 0.0
    config = load_config("config.yaml")
    logger = Logger(filename=config['logging']['log_filename'])

    dt = float(config['simulation']['dt'])
    sim_mode = config['simulation'].get('mode', 'mock')
    env = Environment(resolution=0.15, local_size=6.0)

    start_pos = np.array(config['mission']['start_pos'], dtype=float)
    goal_pos = np.array(config['mission']['goal_pos'], dtype=float)
    start_theta = float(config['mission']['start_theta'])

    robot = CoppeliaClient(
        max_wheel_speed=float(config['hardware']['max_wheel_speed']),
        robot_name='/PioneerP3DX',
        left_motor_name='/leftMotor',
        right_motor_name='/rightMotor',
        lidar_name='/fastHokuyo'
    )

    scene_start_pos, scene_start_theta = robot.get_raw_state()
    if scene_start_pos is not None:
        start_pos = np.array(scene_start_pos, dtype=float)
        start_theta = float(scene_start_theta)
    print(f"Початкову позицію зчитано: {start_pos}, кут: {start_theta:.2f} рад")

    scene_goal = robot.get_goal_position()
    if scene_goal is not None:
        goal_pos = np.array(scene_goal, dtype=float)
        print(f"Цільову точку завантажено зі сцени: {goal_pos}")

    # 2. Ініціалізація системи Perception
    cluster_threshold = config.get('perception', {}).get('cluster_threshold', 0.3)
    lidar_processor = LidarProcessor(cluster_threshold=cluster_threshold)

    estimator = IdealStateEstimator(robot)

    # Локальний A* для виходу з мінімумів
    local_planner = AStarLocalPlanner(clearance=0.4, max_nodes=2000)

    # планувальник ШПП
    planner = APFPlanner(
        k_att=config['apf']['k_att'],
        k_rep=config['apf']['k_rep'],
        d_0=config['apf']['d_0'],
        alpha=0.4
    )

    trajectory = []
    cluster_history = []
    all_local_paths = []

    position_history = []
    window_time = 2.0
    window_size = int(window_time / dt)

    print("Запуск прямої навігації ШПП з евристичним виходом з локальних мінімумів...")

    # Головний цикл управління
    for step in range(config['simulation']['max_iterations']):
        start_time = time.time()

        estimator.update()
        current_pos, current_theta = estimator.get_pose()
        trajectory.append(current_pos.copy())

        dist_to_final = np.linalg.norm(goal_pos - current_pos)

        # Перевірка досягнення цілі
        if dist_to_final < config['mission']['goal_tolerance']:
            print(f"Ціль досягнуто! Фінальна відстань: {dist_to_final:.3f} м")
            break

        # Отримання та обробка даних сенсорів
        local_lidar_data = robot.get_lidar_data()
        global_lidar_data = local_to_global(local_lidar_data, current_pos, current_theta)

        # репрезентативні точки для математики сил
        cluster_points = lidar_processor.extract_obstacles(global_lidar_data, current_pos)
        cluster_history.append(global_lidar_data)

        env.update_local_map(current_pos, global_lidar_data)

        # Виявлення застрягання через вікно позиції
        position_history.append(current_pos.copy())
        if len(position_history) > window_size:
            position_history.pop(0)

        is_physically_stuck = False
        if len(position_history) == window_size:
            dist_in_window = np.linalg.norm(current_pos - position_history[0])
            if dist_in_window < 0.2:
                is_physically_stuck = True

        if planner.is_escaping:
            position_history.clear()
            is_physically_stuck = False

        f_res = planner.compute_force(
            current_pos, goal_pos, cluster_points,
            env, local_planner, is_physically_stuck=is_physically_stuck
        )

        if planner.is_escaping:
            if not all_local_paths or all_local_paths[-1] is not planner.local_path:
                all_local_paths.append(planner.local_path)

        if step % 100 == 0:
            status = "ESCAPE A*" if planner.is_escaping else "APF"
            print(
                f"Крок {step} [{status}]: Відстань до цілі = {dist_to_final:.3f} м, Сила = {np.linalg.norm(f_res):.3f}")

        # 5. Розрахунок кінематики та відправка команд
        v_target, omega_target = force_to_velocities(
            f_res, current_theta,
            k_w=config['robot_control']['k_w'],
            v_max=config['robot_control']['v_max'],
            omega_max=config['robot_control']['omega_max']
        )

        current_v += np.clip(v_target - current_v, -max_accel * dt, max_accel * dt)
        current_omega += np.clip(omega_target - current_omega, -max_alpha * dt, max_alpha * dt)

        # Відправка згладжених швидкостей
        robot.set_cmd_vel(current_v, current_omega)
        logger.log_state(step * dt, current_pos, current_theta, current_v, current_omega, len(cluster_points))

        # Синхронізація часу
        if sim_mode != "coppelia":
            elapsed_time = time.time() - start_time
            time_to_sleep = dt - elapsed_time
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    # Зупинка двигунів після завершення
    robot.emergency_stop()
    logger.save()

    # ВІзуалізація
    plot_simulation_results(
        env, trajectory, start_pos, goal_pos,
        save_path=config['logging']['plot_filename'],
        local_paths=all_local_paths,
        cluster_history=cluster_history
    )
    print("Роботу завершено.")


if __name__ == "__main__":
    main()