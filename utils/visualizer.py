import numpy as np
import matplotlib.pyplot as plt


def plot_simulation_results(env, trajectory: list, start_pos: np.ndarray, goal_pos: np.ndarray,
                            save_path: str = None, local_paths: list = None, cluster_history: list = None):
    if len(trajectory) > 0:
        traj_array = np.array(trajectory)
    else:
        traj_array = np.array([start_pos])

    fig, ax = plt.subplots(figsize=(12, 9))

    # 1. Відображення накопиченої карти перешкод (всі репрезентативні точки за весь час руху)
    if cluster_history is not None and len(cluster_history) > 0:
        c_x, c_y = [], []
        for frame in cluster_history:
            for pt in frame:
                c_x.append(pt[0])
                c_y.append(pt[1])
        if c_x:
            # Малюємо всі точки дрібним розміром з напівпрозорістю для формування "стін"
            ax.scatter(c_x, c_y, color='red', marker='s', s=8, alpha=0.3, label='Виявлені перешкоди (Лідар)')

    # 2. Відображення всіх побудованих маршрутів виходу з локальних мінімумів (A*)
    if local_paths is not None and len(local_paths) > 0:
        for i, path in enumerate(local_paths):
            if len(path) > 1:
                path_arr = np.array(path)
                # Додаємо легенду лише для першого шляху, щоб не дублювати
                label = 'Локальний шлях виходу (A*)' if i == 0 else None
                ax.plot(path_arr[:, 0], path_arr[:, 1], color='orange', linestyle='--',
                        linewidth=2, marker='.', markersize=6, alpha=0.8, label=label)

    # 3. Траєкторія, Старт та Ціль
    ax.plot(traj_array[:, 0], traj_array[:, 1], color='blue', linewidth=2.5, linestyle='-',
            label='Траєкторія МРП (ШПП)')
    ax.plot(start_pos[0], start_pos[1], marker='o', color='green', markersize=10, label='Старт')
    ax.plot(goal_pos[0], goal_pos[1], marker='*', color='gold', markeredgecolor='black', markersize=16, label='Ціль')

    # Налаштування вигляду
    ax.set_title('Навігація: ШПП з евристичним виходом з локальних мінімумів', fontsize=14, pad=15)
    ax.set_xlabel('Координата X, м', fontsize=12)
    ax.set_ylabel('Координата Y, м', fontsize=12)

    # Захист від дублювання в легенді
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10, framealpha=0.9)

    ax.grid(True, linestyle='--', alpha=0.7)
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Графік збережено: {save_path}")
    else:
        plt.show()

    plt.close(fig)