"""[N2, N3] Thuật toán lai ghép Q-GA (Q-Learning Guided Genetic Algorithm) & Ablation Study (RQ3).

Kiến trúc hoạt động hai pha dưới cùng một ngân sách bước chạy `target_budget`:
1. Pha 1 – Q-Seeding (mặc định `seeding_ratio = 0.2`, tức 20% ngân sách khả dụng):
   - Sử dụng Q-Learning với chiến lược khám phá epsilon-greedy để tương tác với `Environment`.
   - Kết thúc Pha 1, thuật toán thu được:
     (a) Bảng giá trị hành động `q_table` phản ánh tiềm năng khám phá của từng cặp `(state, action)`.
     (b) Tập các chuỗi hành động khởi tạo chất lượng cao (`seeded_episodes`), được chọn lọc và
         xếp hạng giảm dần theo `(num_unique_transitions, ep_reward, len(actions))`.
2. Pha 2 – Tiến hóa GA kết hợp Q-Guided Mutation (80% ngân sách khả dụng còn lại):
   - Truyền `seeded_episodes` vào `run_ga(..., initial_population=seeded_episodes)`.
   - Bên trong `run_ga()`, các chuỗi khởi tạo này được tái dựng thành `Individual` thông qua
     `_reconstruct_from_model()` bằng bảng chuyển tiếp tĩnh `env.transition_map` (hoàn toàn
     không gọi lại `env.step()`). Nếu số cá thể khởi tạo ít hơn `pop_size`, `run_ga()` mới
     sinh bù bằng rollout thực tế và tính vào ngân sách Pha 2.
   - Khi thực hiện đột biến (Mutation) và sửa lỗi động (Dynamic Repair) trên cá thể con,
     thuật toán tra cứu `q_table` để ưu tiên các nhánh có kỳ vọng mở đường mới cao nhất,
     đồng thời tiếp tục cập nhật `q_table` trực tuyến sau mỗi bước `env.step()`.

Bảng cấu hình phục vụ Nghiên cứu cắt bỏ thành phần (Ablation Study - RQ3):

| Configuration | Hàm gọi / Cờ điều khiển | Q-Seeding (Pha 1) | Q-Guided Mutation (Pha 2) | Online Q-update trong Pha 2 |
|---|---|---|---|---|
| **Q-GA Full** | `run_q_ga(..., use_q_seeding=True, use_q_mutation=True)` | Có | Có (`q_table` từ Pha 1) | Có |
| **Q-GA-Seed** | `run_q_ga_seed(...)` (`use_q_seeding=True, use_q_mutation=False`) | Có | Không (`q_table=None`) | Không |
| **Q-GA-Mut** | `run_q_ga_mut(...)` (`use_q_seeding=False, use_q_mutation=True`) | Không | Có (`q_table={}` ban đầu) | Có |

Lưu ý về tham số `epsilon`:
- Tham số `epsilon` trong `run_q_ga()` điều khiển xác suất khám phá ngẫu nhiên của Q-Learning
  ở Pha 1 (`Q-Seeding`).
- Ở Pha 2, cơ chế Q-Guided Dynamic Repair trong `run_ga()` sử dụng mức khám phá cố định `0.2`
  theo đúng chữ ký chuẩn đã khóa của `src/algos/ga.py`.
"""

from __future__ import annotations

import inspect
import math
import random
from typing import Any

try:
    from src.env import Environment
except ImportError:
    from env import Environment

try:
    from src.algos.ga import _get_q, _set_q, run_ga
except ImportError:
    from algos.ga import _get_q, _set_q, run_ga


def _count_unique_transitions(env: Environment, actions: list[str]) -> int:
    """Đếm số lượng chuyển tiếp phân biệt hợp lệ của một chuỗi hành động trên `env.transition_map`.

    Hàm mô phỏng tĩnh từ trạng thái khởi tạo `env.initial` và tuyệt đối không gọi `env.step()`.
    """
    cur = env.initial
    unique_trans: set[tuple[str, str, str]] = set()

    for act in actions[: env.max_steps_per_ep]:
        next_st = env.transition_map.get((cur, act))
        if next_st is None:
            break
        unique_trans.add((cur, act, next_st))
        cur = next_st
        if not env.get_valid_actions(cur):
            break

    return len(unique_trans)


def _try_external_qlearn(
    env: Environment,
    seed_budget: int,
    phase1_target: int,
    seed: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    q_init: float = 2.0,
    *,
    adaptive_handover: bool = False,
    min_seed_budget: int | None = None,
    window_size: int = 200,
    min_discovery_rate: float = 0.085,
    patience_episodes: int = 2,
    reset_threshold: float = 0.02,
) -> tuple[bool, dict[Any, Any], list[tuple[float, int, list[str]]]]:
    """Kiểm tra và gọi `run_qlearn()` từ `src/algos/qlearn.py` (N2) nếu đã được cài đặt tương thích.

    Quy tắc an toàn & Phân biệt loại bảng Q:
    - Chỉ gọi `run_qlearn` khi hàm tồn tại, kiểm tra được chữ ký hỗ trợ giới hạn ngân sách
      (`budget`), và chưa tiêu tốn bước chạy nào.
    - Trường hợp chuẩn (ưu tiên): `run_qlearn()` trả về trực tiếp `q_table` đã được huấn luyện
      bằng Q-Learning thông qua tuple `(q_table, episodes)` hoặc dict `{"q_table": ..., "episodes": ...}`.
    - Trường hợp tương thích dự phòng (surrogate): Nếu `run_qlearn()` đã thực thi trên `env`
      nhưng chỉ trả về `list[list[str]]` (tức chỉ trả về `test_suite` mà không xuất `q_table` nội bộ),
      hàm sẽ tái tạo một **bảng Q đại diện (surrogate Q-table)** bằng cách mô phỏng tĩnh Bellman
      trên `env.transition_map` dọc theo các chuỗi trong `test_suite`. Lưu ý: bảng Q đại diện này
      chỉ là ước lượng hậu nghiệm từ các đường đi đã lưu trong `test_suite` (để không làm sập
      chương trình hay lãng phí `seed_budget` đã chạy), KHÔNG đồng nhất với bảng Q thực sự được
      Q-Learning huấn luyện qua toàn bộ các bước khám phá của Pha 1.
    - Nếu `run_qlearn` làm tăng `env.total_steps` nhưng vượt quá `phase1_target` hoặc trả về kiểu
      dữ liệu không thể xử lý, lập tức ném `RuntimeError` thay vì âm thầm chạy lại fallback.
    """
    try:
        from src.algos import qlearn as qlearn_mod
    except ImportError:
        try:
            from algos import qlearn as qlearn_mod  # type: ignore[no-redef]
        except ImportError:
            return False, {}, []

    run_qlearn_fn = getattr(qlearn_mod, "run_qlearn", None)
    if not callable(run_qlearn_fn):
        return False, {}, []

    try:
        sig = inspect.signature(run_qlearn_fn)
    except (TypeError, ValueError):
        return False, {}, []

    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    # Bắt buộc hàm phải nhận được đối tượng môi trường và tham số giới hạn ngân sách Pha 1
    if "env" not in params and len(params) == 0:
        return False, {}, []
    if "budget" not in params and not accepts_var_kw:
        return False, {}, []

    call_kwargs: dict[str, Any] = {"budget": seed_budget}
    optional_map: dict[str, Any] = {
        "seed": seed,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon": epsilon,
        "q_init": q_init,
    }
    if adaptive_handover:
        if "adaptive_handover" not in params and not accepts_var_kw:
            return False, {}, []
        optional_map.update(
            {
                "adaptive_handover": True,
                "min_budget": min_seed_budget,
                "window_size": window_size,
                "min_discovery_rate": min_discovery_rate,
                "patience_episodes": patience_episodes,
                "reset_threshold": reset_threshold,
            }
        )
    for key, val in optional_map.items():
        if key in params or accepts_var_kw:
            call_kwargs[key] = val

    steps_before = env.total_steps
    try:
        result = run_qlearn_fn(env, **call_kwargs)
    except NotImplementedError:
        if env.total_steps != steps_before:
            raise RuntimeError(
                "Hàm run_qlearn() trong src/algos/qlearn.py ném NotImplementedError sau khi "
                f"đã tiêu tốn {env.total_steps - steps_before} bước step()."
            )
        return False, {}, []

    if env.total_steps > phase1_target:
        raise RuntimeError(
            f"Hàm run_qlearn() vi phạm ngân sách Pha 1: total_steps={env.total_steps} "
            f"vượt quá phase1_target={phase1_target}."
        )

    extracted_q: dict[Any, Any] | None = None
    raw_episodes: list[Any] = []

    if isinstance(result, tuple) and len(result) >= 2:
        if isinstance(result[0], dict):
            extracted_q = result[0]
            raw_episodes = list(result[1]) if isinstance(result[1], (list, tuple)) else []
        elif isinstance(result[1], dict):
            extracted_q = result[1]
            raw_episodes = list(result[0]) if isinstance(result[0], (list, tuple)) else []
    elif isinstance(result, dict):
        if isinstance(result.get("q_table"), dict):
            extracted_q = result["q_table"]
        raw_ep = result.get("episodes") or result.get("test_suite") or []
        if isinstance(raw_ep, (list, tuple)):
            raw_episodes = list(raw_ep)
    elif isinstance(result, list):
        # Trường hợp tương thích dự phòng (Surrogate Q-table reconstruction):
        # Nếu run_qlearn() của N2 chỉ trả về list[list[str]] (tức test_suite từ env.get_test_suite())
        # mà không xuất trực tiếp q_table đã huấn luyện, ta dựng một bảng Q đại diện (surrogate Q-table)
        # bằng cách mô phỏng tĩnh công thức Bellman dọc theo các chuỗi trong test_suite trên
        # env.transition_map (với phần thưởng giả định +1.0 cho lần đầu gặp cạnh trong tập chuỗi
        # và -0.05 cho lần lặp lại, khớp với thang thưởng của Environment).
        # Lưu ý: Bảng Q đại diện này chỉ là ước lượng hậu nghiệm từ test_suite để đảm bảo tính
        # liên tục của pipeline (không làm mất seed_budget đã tiêu tốn), KHÔNG phải là bảng Q
        # thực sự được Q-Learning cập nhật qua từng bước khám phá của Pha 1.
        raw_episodes = list(result)
        surrogate_q: dict[tuple[str, str], float] = {}
        seen_trans: set[tuple[str, str, str]] = set()
        for seq in raw_episodes:
            if not isinstance(seq, list):
                continue
            cur = env.initial
            for act in seq[: env.max_steps_per_ep]:
                if not isinstance(act, str):
                    break
                nxt = env.transition_map.get((cur, act))
                if nxt is None:
                    break
                tr = (cur, act, nxt)
                r = 1.0 if tr not in seen_trans else -0.05
                seen_trans.add(tr)
                nxt_valid = env.get_valid_actions(nxt)
                max_nxt_q = max(
                    (_get_q(surrogate_q, nxt, a, default=q_init) for a in nxt_valid),
                    default=0.0,
                )
                old_q = _get_q(surrogate_q, cur, act, default=q_init)
                _set_q(surrogate_q, cur, act, old_q + alpha * (r + gamma * max_nxt_q - old_q))
                cur = nxt
        extracted_q = surrogate_q

    if extracted_q is None:
        raise RuntimeError(
            "Hàm run_qlearn() đã thực thi nhưng không trả về định dạng (q_table, episodes), "
            "dict chứa 'q_table', hoặc list[list[str]] tương thích với Q-GA."
        )

    collected: list[tuple[float, int, list[str]]] = []
    for item in raw_episodes:
        if isinstance(item, list) and all(isinstance(x, str) for x in item):
            num_u = _count_unique_transitions(env, item)
            collected.append((0.0, num_u, list(item)))
        elif (
            isinstance(item, tuple)
            and len(item) == 3
            and isinstance(item[2], list)
        ):
            collected.append((float(item[0]), int(item[1]), list(item[2])))

    return True, extracted_q, collected


def _run_q_seeding_phase(
    env: Environment,
    seed_budget: int,
    target_budget: int,
    seed: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    q_init: float = 2.0,
) -> tuple[dict[tuple[str, str], float], list[tuple[float, int, list[str]]]]:
    """Thực thi Pha 1 (Q-Seeding) nội bộ khi `src/algos/qlearn.py` chưa được triển khai.

    Args:
        env: Đối tượng môi trường FSM.
        seed_budget: Số bước `env.step()` tối đa cấp cho Pha 1.
        target_budget: Trần tổng số bước chạy của toàn bộ thuật toán `Q-GA`.
        seed: Hạt giống ngẫu nhiên độc lập cho Pha 1.
        alpha: Hệ số học (learning rate) của Q-Learning.
        gamma: Hệ số chiết khấu (discount factor) của Q-Learning.
        epsilon: Xác suất khám phá ngẫu nhiên trong chiến lược epsilon-greedy.

    Returns:
        Bộ 2 phần tử `(q_table, collected_episodes)` trong đó:
        - `q_table`: Bảng Q dạng `dict[(state, action), float]`.
        - `collected_episodes`: Danh sách các bộ `(ep_reward, num_unique_transitions, actions)`.
    """
    rng = random.Random(seed)
    q_table: dict[tuple[str, str], float] = {}
    collected_episodes: list[tuple[float, int, list[str]]] = []

    phase1_target = min(target_budget, env.total_steps + seed_budget)

    while env.total_steps < phase1_target:
        state = env.reset()
        ep_actions: list[str] = []
        ep_reward = 0.0
        unique_trans: set[tuple[str, str, str]] = set()
        steps_before_ep = env.total_steps

        for _ in range(env.max_steps_per_ep):
            if env.total_steps >= phase1_target:
                break

            valid_actions = env.get_valid_actions(state)
            if not valid_actions:
                break

            # Chiến lược chọn hành động epsilon-greedy:
            # - Với xác suất epsilon: chọn ngẫu nhiên 1 hành động hợp lệ.
            # - Với xác suất (1 - epsilon): chọn hành động có Q-value lớn nhất (phá hòa ngẫu nhiên).
            if rng.random() < epsilon:
                action = rng.choice(valid_actions)
            else:
                max_q = max(_get_q(q_table, state, a, default=q_init) for a in valid_actions)
                best_actions = [
                    a
                    for a in valid_actions
                    if abs(_get_q(q_table, state, a, default=q_init) - max_q) < 1e-9
                ]
                action = rng.choice(best_actions)

            next_state, reward, done, info = env.step(action)

            # Cập nhật bảng Q theo phương trình Bellman thông qua _get_q() và _set_q()
            next_valid = env.get_valid_actions(next_state)
            max_next_q = max(
                (_get_q(q_table, next_state, a, default=q_init) for a in next_valid),
                default=0.0,
            )
            old_q = _get_q(q_table, state, action, default=q_init)
            new_q = old_q + alpha * (reward + gamma * max_next_q - old_q)
            _set_q(q_table, state, action, new_q)

            ep_actions.append(action)
            ep_reward += reward
            unique_trans.add((state, action, next_state))
            state = next_state

            if done or info.get("budget_exhausted", False) or env.total_steps >= phase1_target:
                break

        if ep_actions:
            collected_episodes.append((ep_reward, len(unique_trans), ep_actions))

        # Chống vòng lặp vô hạn nếu trạng thái khởi tạo không có hành động hợp lệ
        # hoặc không thể thực hiện bất kỳ bước env.step() nào trong cả episode.
        if env.total_steps == steps_before_ep:
            break

    return q_table, collected_episodes


def _select_seeded_episodes(
    env: Environment,
    new_suite_cases: list[list[str]],
    collected_episodes: list[tuple[float, int, list[str]]],
    pop_size: int,
) -> list[list[str]]:
    """Chọn lọc và xếp hạng tối đa `pop_size` chuỗi hành động tốt nhất từ Pha 1 làm quần thể đầu.

    Kết hợp hai nguồn dữ liệu thu được trong Pha 1:
    1. Các test case mới được `Environment` tự động lưu vào `env.get_test_suite()` trong Pha 1.
    2. Toàn bộ các episode thực thi trong `collected_episodes`.

    Các chuỗi trùng lặp hoàn toàn được hợp nhất (giữ mức `ep_reward` cao nhất đã ghi nhận,
    hoặc `0.0` nếu chuỗi chỉ xuất hiện trong `new_suite_cases`). Sau đó xếp hạng giảm dần
    theo bộ tiêu chí `(num_unique_transitions, ep_reward, len(actions))` và trích xuất tối đa
    `pop_size` chuỗi tốt nhất mà không tốn thêm bất kỳ lời gọi `env.step()` nào.
    """
    best_by_seq: dict[tuple[str, ...], tuple[int, float, int, list[str]]] = {}

    for ep_reward, num_unique, actions in collected_episodes:
        if not actions:
            continue
        key = tuple(actions)
        num_u = num_unique if num_unique > 0 else _count_unique_transitions(env, actions)
        if num_u <= 0:
            continue
        candidate_rank = (num_u, float(ep_reward), len(actions), list(actions))
        existing = best_by_seq.get(key)
        if existing is None or candidate_rank[:3] > existing[:3]:
            best_by_seq[key] = candidate_rank

    for tc in new_suite_cases:
        if not tc:
            continue
        key = tuple(tc)
        if key not in best_by_seq:
            num_u = _count_unique_transitions(env, tc)
            if num_u > 0:
                best_by_seq[key] = (num_u, 0.0, len(tc), list(tc))

    ranked = sorted(
        best_by_seq.values(),
        key=lambda item: (item[0], item[1], item[2]),
        reverse=True,
    )
    return [item[3] for item in ranked[: max(0, pop_size)]]


def run_q_ga(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    use_q_seeding: bool = True,
    use_q_mutation: bool = True,
    seeding_ratio: float = 0.5,
    pop_size: int = 12,
    tournament_k: int = 3,
    crossover_rate: float = 0.8,
    mutation_rate: float = 1.0,
    elite_size: int = 2,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    q_init: float = 2.0,
    *,
    adaptive_handover: bool = False,
    min_phase1_ratio: float = 0.20,
    max_phase1_ratio: float = 0.80,
    window_size: int = 200,
    min_discovery_rate: float = 0.085,
    patience_episodes: int = 2,
    reset_threshold: float = 0.02,
) -> list[list[str]]:
    """Chạy thuật toán lai ghép `Q-GA` (Q-Learning Guided Genetic Algorithm) trên môi trường FSM.

    Hàm điều phối chặt chẽ ngân sách giữa Pha 1 (`Q-Seeding`) và Pha 2 (`GA + Q-Guided Mutation`)
    thông qua hai cờ `use_q_seeding` và `use_q_mutation`:
    - `Q-GA Full` (`use_q_seeding=True`, `use_q_mutation=True`): Chạy Pha 1 trong `seeding_ratio`
      ngân sách để lấy `seeded_episodes` và `q_table`, sau đó chạy Pha 2 truyền cả hai vào `run_ga()`.
    - `Q-GA-Seed` (`use_q_seeding=True`, `use_q_mutation=False`): Chạy Pha 1 để lấy
      `seeded_episodes`, nhưng truyền `q_table=None` sang `run_ga()` ở Pha 2 để tách biệt hoàn toàn
      hiệu quả của khởi tạo quần thể (không dùng bảng Q để đột biến hay cập nhật trực tuyến ở Pha 2).
    - `Q-GA-Mut` (`use_q_seeding=False`, `use_q_mutation=True`): Bỏ qua Pha 1 (`seeded_episodes=None`),
      dành 100% ngân sách cho Pha 2 với `q_table={}` được học trực tuyến và dùng cho Q-Guided Mutation.

    Args:
        env: Đối tượng `Environment` của máy trạng thái cần sinh kiểm thử.
        budget: Ngân sách bước `env.step()` cấp cho lần chạy này (mặc định `None` lấy theo `env.budget`).
        seed: Hạt giống ngẫu nhiên phục vụ tái lập kết quả thực nghiệm.
        use_q_seeding: Bật/tắt Pha 1 khởi tạo quần thể bằng Q-Learning (`Q-Seeding`).
        use_q_mutation: Bật/tắt cơ chế đột biến và sửa lỗi động định hướng bởi bảng Q ở Pha 2.
        seeding_ratio: Tỷ lệ ngân sách dành cho Pha 1 khi `use_q_seeding=True` (thuộc khoảng `(0, 1)`, mặc định 0.5).
        pop_size: Kích thước quần thể GA trong mỗi thế hệ (mặc định 12).
        tournament_k: Kích thước đấu loại Tournament Selection (mặc định 3).
        crossover_rate: Xác suất lai ghép một điểm cắt (mặc định 0.8).
        mutation_rate: Xác suất đột biến trên mỗi cá thể con trong GA (mặc định 1.0).
        elite_size: Số cá thể ưu tú giữ lại qua mỗi thế hệ (mặc định 2).
        alpha: Hệ số học (learning rate) cho cập nhật Q-Learning.
        gamma: Hệ số chiết khấu (discount factor) cho cập nhật Q-Learning.
        epsilon: Xác suất khám phá ngẫu nhiên của Q-Learning trong Pha 1 (mặc định 0.2).

    Returns:
        Danh sách các ca kiểm thử (`list[list[str]]`) thu thập được trong `env.get_test_suite()`.

    Raises:
        ValueError: Nếu `use_q_seeding=True` nhưng `seeding_ratio` không nằm trong khoảng `(0, 1)`.
    """
    if not math.isfinite(q_init):
        raise ValueError(f"Tham số q_init phải là số thực hữu hạn, nhận được: {q_init}.")

    if budget is not None and budget <= 0:
        return env.get_test_suite()

    if use_q_seeding:
        if adaptive_handover:
            if not (0.0 < min_phase1_ratio <= max_phase1_ratio < 1.0):
                raise ValueError(
                    "Khi adaptive_handover=True, cần thỏa 0 < min_phase1_ratio <= "
                    f"max_phase1_ratio < 1, nhận được: ({min_phase1_ratio}, {max_phase1_ratio})."
                )
            if window_size < 1:
                raise ValueError(f"window_size phải >= 1, nhận được: {window_size}.")
            if not math.isfinite(min_discovery_rate) or min_discovery_rate < 0.0:
                raise ValueError(
                    f"min_discovery_rate phải >= 0, nhận được: {min_discovery_rate}."
                )
            if patience_episodes < 1:
                raise ValueError(f"patience_episodes phải >= 1, nhận được: {patience_episodes}.")
            if not (0.0 <= reset_threshold <= 1.0):
                raise ValueError(
                    f"reset_threshold phải thuộc [0, 1], nhận được: {reset_threshold}."
                )
        elif not (0.0 < seeding_ratio < 1.0):
            raise ValueError(
                f"Tham số seeding_ratio phải nằm trong khoảng mở (0, 1) khi use_q_seeding=True, "
                f"nhận được: {seeding_ratio}."
            )

    target_budget = env.budget if budget is None else min(env.budget, env.total_steps + budget)
    available_steps = target_budget - env.total_steps
    if available_steps <= 0:
        return env.get_test_suite()

    seeded_episodes: list[list[str]] | None = None
    q_table: dict[Any, Any] | None = None

    # -------------------------------------------------------------------------
    # Pha 1: Q-Seeding (chỉ chạy khi use_q_seeding=True)
    # -------------------------------------------------------------------------
    if use_q_seeding:
        if adaptive_handover:
            min_seed_budget = min(
                available_steps,
                max(1, int(min_phase1_ratio * available_steps)),
            )
            seed_budget = min(
                available_steps,
                max(min_seed_budget, int(max_phase1_ratio * available_steps)),
            )
        else:
            min_seed_budget = None
            seed_budget = min(
                available_steps,
                max(1, int(seeding_ratio * available_steps)),
            )
        phase1_target = min(target_budget, env.total_steps + seed_budget)

        # Lưu snapshot số lượng test case đã có trước khi chạy Pha 1 để chỉ trích xuất
        # những test case mới được sinh ra trong Pha 1.
        suite_before_len = len(env.get_test_suite())

        used_external, ext_q_table, ext_episodes = _try_external_qlearn(
            env=env,
            seed_budget=seed_budget,
            phase1_target=phase1_target,
            seed=seed,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            q_init=q_init,
            adaptive_handover=adaptive_handover,
            min_seed_budget=min_seed_budget,
            window_size=window_size,
            min_discovery_rate=min_discovery_rate,
            patience_episodes=patience_episodes,
            reset_threshold=reset_threshold,
        )

        if used_external:
            q_table = ext_q_table
            collected_episodes = ext_episodes
        else:
            q_table, collected_episodes = _run_q_seeding_phase(
                env=env,
                seed_budget=seed_budget,
                target_budget=target_budget,
                seed=seed,
                alpha=alpha,
                gamma=gamma,
                epsilon=epsilon,
                q_init=q_init,
            )

        current_suite = env.get_test_suite()
        new_suite_cases = current_suite[suite_before_len:]

        seeded_episodes = _select_seeded_episodes(
            env=env,
            new_suite_cases=new_suite_cases,
            collected_episodes=collected_episodes,
            pop_size=pop_size,
        )
    else:
        # Không sử dụng Q-Seeding (Q-GA-Mut hoặc Pure GA):
        # Nếu bật use_q_mutation, khởi tạo q_table rỗng {} để học trực tuyến trong Pha 2;
        # ngược lại để q_table = None.
        seeded_episodes = None
        q_table = {} if use_q_mutation else None

    # -------------------------------------------------------------------------
    # Pha 2: Tiến hóa GA & Q-Guided Mutation với phần ngân sách còn lại
    # -------------------------------------------------------------------------
    remaining_budget = target_budget - env.total_steps
    if remaining_budget <= 0:
        return env.get_test_suite()

    # Lưu ý quan trọng cho Ablation Study (RQ3):
    # Khi chạy Q-GA-Seed (use_q_seeding=True, use_q_mutation=False), truyền `q_table=None`
    # vào `run_ga()` để Pha 2 không tiếp tục cập nhật trực tuyến hay dùng bảng Q.
    run_ga(
        env=env,
        budget=remaining_budget,
        seed=seed + 10000,
        pop_size=pop_size,
        tournament_k=tournament_k,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        elite_size=elite_size,
        initial_population=seeded_episodes if use_q_seeding else None,
        q_table=q_table if use_q_mutation else None,
        use_q_mutation=use_q_mutation,
        alpha=alpha,
        gamma=gamma,
        q_init=q_init,
    )

    return env.get_test_suite()


def run_q_ga_seed(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    **kwargs: Any,
) -> list[list[str]]:
    """Q-GA-Seed: dùng Q-Learning để khởi tạo quần thể,
    sau đó chạy GA với Mutation ngẫu nhiên truyền thống.
    """
    kwargs.pop("use_q_seeding", None)
    kwargs.pop("use_q_mutation", None)

    return run_q_ga(
        env,
        budget=budget,
        seed=seed,
        use_q_seeding=True,
        use_q_mutation=False,
        **kwargs,
    )


def run_q_ga_mut(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    **kwargs: Any,
) -> list[list[str]]:
    """Q-GA-Mut: khởi tạo quần thể ngẫu nhiên,
    học Q-table trực tuyến và sử dụng Q-Guided Mutation.
    """
    kwargs.pop("use_q_seeding", None)
    kwargs.pop("use_q_mutation", None)

    return run_q_ga(
        env,
        budget=budget,
        seed=seed,
        use_q_seeding=False,
        use_q_mutation=True,
        **kwargs,
    )


def run_q_ga_adap(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    **kwargs: Any,
) -> list[list[str]]:
    """Q-GA-Adap (v2): biến thể Q-GA chuyển pha thích nghi từ Pha 1 sang Pha 2.

    Theo dõi tốc độ phần thưởng khám phá dương trên cửa sổ trượt (`window_size = 200` bước)
    kết hợp tỷ lệ reset về `s0` quan sát trực tuyến:
    - Trên đồ thị sâu nhiều bẫy self-loop/sink (như `GnuTLS`, `OpenSSH`, `BitVise2`), khi tốc độ
      khám phá mức bước trong cửa sổ trượt tụt dưới `min_discovery_rate = 0.085` trong
      `patience_episodes = 2` episode liên tiếp (sau mốc sàn `min_phase1_ratio = 0.20`), thuật toán
      bàn giao sớm sang Pha 2 để dồn ngân sách cho `Q-Guided Frontier Mutation`.
    - Trên đồ thị nông hoặc nhiều cạnh reset về `s0` (như `ActiveMQ`, `TCP`, `TCP_Linux_Server`),
      khi Q-Learning vẫn liên tục mở cạnh/cặp chuyển tiếp mới, Pha 1 được giữ tới trần
      `max_phase1_ratio = 0.80` trước khi tinh chỉnh biên bằng GA ở Pha 2.
    """
    kwargs.pop("use_q_seeding", None)
    kwargs.pop("use_q_mutation", None)
    kwargs.pop("adaptive_handover", None)

    return run_q_ga(
        env,
        budget=budget,
        seed=seed,
        use_q_seeding=True,
        use_q_mutation=True,
        adaptive_handover=True,
        **kwargs,
    )


def run_q_ga_nocross(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    **kwargs: Any,
) -> list[list[str]]:
    """Q-GA-NoCross (v2): biến thể ablation tắt hẳn single-point crossover (`crossover_rate = 0.0`)
    để tách bạch đóng góp thực sự của crossover so với riêng Q-Guided Frontier Mutation.
    """
    kwargs.pop("crossover_rate", None)

    return run_q_ga(
        env,
        budget=budget,
        seed=seed,
        crossover_rate=0.0,
        **kwargs,
    )
