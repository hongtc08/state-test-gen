"""[N2] Thuật toán Q-Learning dạng bảng (Tabular Q-Learning) cho sinh kiểm thử máy trạng thái.

Module này cài đặt thuật toán Q-Learning tương tác trực tiếp với `Environment` (FSM xác định)
dựa trên chiến lược khám phá epsilon-greedy, Khởi tạo giá trị đầu lạc quan (Optimistic Initial
Values, Sutton & Barto 2018) tại mức `q_init = 2.0` để triệt tiêu bẫy giá trị Q dương cũ khi
phần thưởng khám phá cạn kiệt, và quy tắc cập nhật Bellman với `alpha = 0.5`:
    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_{a'} Q(s', a') - Q(s, a))

Ngoài vai trò chạy độc lập như một thuật toán so sánh (`Q-Learning`), hàm `run_qlearn()` còn
xuất trực tiếp `(q_table, collected_episodes)` để Pha 1 (`Q-Seeding`) của `src/algos/q_ga.py`
tái sử dụng làm quần thể khởi tạo và bảng định hướng đột biến cho Pha 2, đồng thời hỗ trợ
cơ chế dừng/bàn giao sớm thích nghi (`adaptive_handover=True`) cho biến thể `Q-GA-Adap` (v2).
"""

from __future__ import annotations

from collections import deque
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
    *,
    adaptive_handover: bool = False,
    min_budget: int | None = None,
    window_size: int = 200,
    min_discovery_rate: float = 0.085,
    patience_episodes: int = 2,
    reset_threshold: float = 0.02,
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
        adaptive_handover: Nếu `True`, theo dõi tốc độ phần thưởng khám phá dương trên cửa sổ
            trượt `window_size` bước và tỷ lệ reset về `env.initial` để bàn giao sớm sang Pha 2
            của `Q-GA-Adap` khi khám phá mức bước chững lại (mặc định `False` để bảo toàn tuyệt
            đối hành vi của `Q-Learning` và `Q-GA` v1).
        min_budget: Số bước Pha 1 tối thiểu bắt buộc thực thi trước khi xét dừng thích nghi
            khi `adaptive_handover=True`.
        window_size: Kích thước cửa sổ trượt tính tốc độ khám phá dương (mặc định `200` bước).
        min_discovery_rate: Ngưỡng tốc độ thưởng khám phá dương trung bình trên cửa sổ trượt
            (`(+1.0 * new_trans + 0.5 * new_pair) / W`) để kích hoạt đếm kiên nhẫn chuyển pha
            (mặc định `0.085`, chốt trên tập `seeds 1–5`).
        patience_episodes: Số episode liên tiếp dưới ngưỡng `min_discovery_rate` trước khi bàn
            giao sang Pha 2 (mặc định `2`).
        reset_threshold: Ngưỡng tỷ lệ chuyển tiếp non-self reset về `s0` (`s != s0 -> s0`) để
            nhận diện đồ thị nông nhiều reset (như `ActiveMQ`), qua đó nới ngưỡng giữ Pha 1 lâu
            hơn (mặc định `0.02`).

    Returns:
        `(q_table, collected_episodes)` nếu `return_q_data=True`, ngược lại là `list[list[str]]`.

    Raises:
        ValueError: Nếu tham số học hoặc tham số chuyển pha thích nghi nằm ngoài miền hợp lệ.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"Tham số alpha phải nằm trong khoảng (0, 1], nhận được: {alpha}.")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"Tham số gamma phải nằm trong khoảng [0, 1], nhận được: {gamma}.")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"Tham số epsilon phải nằm trong khoảng [0, 1], nhận được: {epsilon}.")
    if not math.isfinite(q_init):
        raise ValueError(f"Tham số q_init phải là số thực hữu hạn, nhận được: {q_init}.")

    if adaptive_handover:
        if window_size < 1:
            raise ValueError(f"window_size phải >= 1, nhận được: {window_size}.")
        if not math.isfinite(min_discovery_rate) or min_discovery_rate < 0.0:
            raise ValueError(
                f"min_discovery_rate phải là số thực không âm, nhận được: {min_discovery_rate}."
            )
        if patience_episodes < 1:
            raise ValueError(f"patience_episodes phải >= 1, nhận được: {patience_episodes}.")
        if not (0.0 <= reset_threshold <= 1.0):
            raise ValueError(
                f"reset_threshold phải nằm trong [0, 1], nhận được: {reset_threshold}."
            )
        if min_budget is not None and min_budget < 0:
            raise ValueError(f"min_budget không được âm, nhận được: {min_budget}.")

    if budget is not None and budget <= 0:
        return ({}, []) if return_q_data else env.get_test_suite()

    start_steps = env.total_steps
    target_budget = env.budget if budget is None else min(env.budget, start_steps + budget)
    if start_steps >= target_budget:
        return ({}, []) if return_q_data else env.get_test_suite()

    min_steps_req = 0 if min_budget is None else min(target_budget - start_steps, min_budget)
    min_target_steps = start_steps + min_steps_req

    rng = random.Random(seed)
    q_table: QTable = {}
    collected_episodes: list[EpisodeRecord] = []

    win_pos_reward: deque[float] = deque(maxlen=max(1, window_size))
    phase_steps = 0
    non_self_resets = 0
    low_disc_streak = 0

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

            if adaptive_handover:
                win_pos_reward.append(reward if reward > 0.0 else 0.0)
                if state != env.initial and next_state == env.initial:
                    non_self_resets += 1
                phase_steps += 1

            state = next_state

            if done or info.get("budget_exhausted", False) or env.total_steps >= target_budget:
                break

        if ep_actions:
            collected_episodes.append((ep_reward, len(unique_trans), ep_actions))

        # Tránh lặp vô hạn khi trạng thái khởi tạo không có hành động hợp lệ nào.
        if env.total_steps == steps_before_ep:
            break

        if (
            adaptive_handover
            and env.total_steps >= min_target_steps
            and len(win_pos_reward) >= min(window_size, max(1, min_steps_req))
        ):
            disc_rate = sum(win_pos_reward) / len(win_pos_reward)
            obs_reset_rate = non_self_resets / max(1, phase_steps)
            eff_threshold = (
                min_discovery_rate * 0.5
                if obs_reset_rate >= reset_threshold
                else min_discovery_rate
            )
            if disc_rate < eff_threshold:
                low_disc_streak += 1
                if low_disc_streak >= patience_episodes:
                    break
            else:
                low_disc_streak = 0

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
