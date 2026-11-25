"""[N2] Thuật toán Q-Learning dạng bảng (Tabular Q-Learning) cho sinh kiểm thử máy trạng thái.

Module này cài đặt thuật toán Q-Learning tương tác trực tiếp với `Environment` (FSM xác định)
dựa trên chiến lược khám phá epsilon-greedy, Khởi tạo giá trị đầu lạc quan (Optimistic Initial
Values, Sutton & Barto 2018) tại mức `q_init = 2.0` để triệt tiêu bẫy giá trị Q dương cũ khi
phần thưởng khám phá cạn kiệt, và quy tắc cập nhật Bellman với `alpha = 0.5`:
    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_{a'} Q(s', a') - Q(s, a))

Ngoài vai trò chạy độc lập như một thuật toán so sánh (`Q-Learning`), hàm `run_qlearn()` còn
xuất trực tiếp `(q_table, collected_episodes)` để Pha 1 (`Q-Seeding`) của `src/algos/q_ga.py`
tái sử dụng làm quần thể khởi tạo và bảng định hướng đột biến cho Pha 2.
"""

from __future__ import annotations

import math
import random

try:
    from src.env import Environment
except ImportError:
    from env import Environment


QTable = dict[tuple[str, str], float]
EpisodeRecord = tuple[float, int, list[str]]


def _select_epsilon_greedy_action(
    q_table: QTable,
    state: str,
    valid_actions: list[str],
    epsilon: float,
    q_init: float,
    rng: random.Random,
) -> str:
    """Chọn một hành động hợp lệ theo chiến lược epsilon-greedy (phá hòa ngẫu nhiên)."""
    if rng.random() < epsilon:
        return rng.choice(valid_actions)

    max_q = max(q_table.get((state, action), q_init) for action in valid_actions)
    best_actions = [
        action
        for action in valid_actions
        if abs(q_table.get((state, action), q_init) - max_q) < 1e-9
    ]
    return rng.choice(best_actions)


def run_qlearn(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    q_init: float = 2.0,
    return_q_data: bool = True,
) -> tuple[QTable, list[EpisodeRecord]] | list[list[str]]:
    """Chạy thuật toán Tabular Q-Learning trên môi trường FSM trong phạm vi ngân sách bước chạy.

    Args:
        env: Đối tượng `Environment` quản lý mô hình FSM, ngân sách và thu thập test suite.
        budget: Số bước `env.step()` tối đa cấp riêng cho lần gọi này. Nếu là `None`,
            dùng toàn bộ ngân sách còn lại của `env` (`env.budget`).
        seed: Hạt giống ngẫu nhiên cục bộ giúp tái lập kết quả thực nghiệm qua nhiều seeds.
        alpha: Tốc độ học (learning rate), thuộc khoảng `(0, 1]` (mặc định `0.5`).
        gamma: Hệ số chiết khấu (discount factor), thuộc khoảng `[0, 1]` (mặc định `0.9`).
        epsilon: Xác suất khám phá ngẫu nhiên trong chiến lược epsilon-greedy, thuộc `[0, 1]`
            (mặc định `0.2`).
        q_init: Giá trị khởi tạo lạc quan (Optimistic Initial Value) cho mọi cặp `(state, action)`
            hợp lệ chưa từng thăm (mặc định `2.0`).
        return_q_data: Nếu `True` (mặc định), trả về `(q_table, collected_episodes)` để
            tích hợp trực tiếp với Pha 1 `Q-Seeding` trong `run_q_ga()`. Nếu `False`,
            trả về `env.get_test_suite()` (`list[list[str]]`).

    Returns:
        `(q_table, collected_episodes)` nếu `return_q_data=True`, ngược lại là `list[list[str]]`.

    Raises:
        ValueError: Nếu `alpha`, `gamma`, `epsilon` hoặc `q_init` nằm ngoài miền hợp lệ.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"Tham số alpha phải nằm trong khoảng (0, 1], nhận được: {alpha}.")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"Tham số gamma phải nằm trong khoảng [0, 1], nhận được: {gamma}.")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"Tham số epsilon phải nằm trong khoảng [0, 1], nhận được: {epsilon}.")
    if not math.isfinite(q_init):
        raise ValueError(f"Tham số q_init phải là số thực hữu hạn, nhận được: {q_init}.")

    if budget is not None and budget <= 0:
        return ({}, []) if return_q_data else env.get_test_suite()

    target_budget = env.budget if budget is None else min(env.budget, env.total_steps + budget)
    if env.total_steps >= target_budget:
        return ({}, []) if return_q_data else env.get_test_suite()

    rng = random.Random(seed)
    q_table: QTable = {}
    collected_episodes: list[EpisodeRecord] = []

    while env.total_steps < target_budget:
        state = env.reset()
        ep_actions: list[str] = []
        ep_reward = 0.0
        unique_trans: set[tuple[str, str, str]] = set()
        steps_before_ep = env.total_steps

        for _ in range(env.max_steps_per_ep):
            if env.total_steps >= target_budget:
                break

            valid_actions = env.get_valid_actions(state)
            if not valid_actions:
                break

            action = _select_epsilon_greedy_action(
                q_table, state, valid_actions, epsilon, q_init, rng
            )
            next_state, reward, done, info = env.step(action)

            next_valid = env.get_valid_actions(next_state)
            max_next_q = max(
                (q_table.get((next_state, next_action), q_init) for next_action in next_valid),
                default=0.0,
            )
            old_q = q_table.get((state, action), q_init)
            q_table[(state, action)] = float(
                old_q + alpha * (reward + gamma * max_next_q - old_q)
            )

            ep_actions.append(action)
            ep_reward += reward
            unique_trans.add((state, action, next_state))
            state = next_state

            if done or info.get("budget_exhausted", False) or env.total_steps >= target_budget:
                break

        if ep_actions:
            collected_episodes.append((ep_reward, len(unique_trans), ep_actions))

        # Tránh lặp vô hạn khi trạng thái khởi tạo không có hành động hợp lệ nào.
        if env.total_steps == steps_before_ep:
            break

    if return_q_data:
        return q_table, collected_episodes
    return env.get_test_suite()


def run_qlearn_suite(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    q_init: float = 2.0,
) -> list[list[str]]:
    """Wrapper tiện ích chạy Q-Learning và trả về trực tiếp `test_suite` (`list[list[str]]`)."""
    result = run_qlearn(
        env,
        budget=budget,
        seed=seed,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        q_init=q_init,
        return_q_data=False,
    )
    assert isinstance(result, list)
    return result
