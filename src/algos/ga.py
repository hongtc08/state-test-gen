"""[N3] Thuật toán di truyền (Genetic Algorithm - GA) cho sinh kiểm thử máy trạng thái.

Module này cung cấp hàm `run_ga()` được thiết kế tổng quát để phục vụ đồng thời:
1. Thuật toán di truyền thuần túy (Pure GA): `initial_population=None`, `q_table=None`,
   `use_q_mutation=False`.
2. Pha 2 của thuật toán lai `Q-GA` (Đầy đủ): nhận quần thể khởi tạo từ Q-Learning
   (`initial_population`) và bảng giá trị `q_table` để định hướng đột biến (`use_q_mutation=True`).
3. Các biến thể nghiên cứu cắt bỏ thành phần (Ablation Study - RQ3):
   - `Q-GA-Seed` (`initial_population` từ Q-Learning, `use_q_mutation=False`).
   - `Q-GA-Mut` (`initial_population=None`, cập nhật `q_table` trực tuyến và bật `use_q_mutation=True`).

Nguyên lý hoạt động của GA trên Máy trạng thái hữu hạn xác định (Deterministic FSM):
- Biểu diễn cá thể (Encoding): Mỗi cá thể (`Individual`) đại diện cho một ca kiểm thử
  (test case) là một chuỗi sự kiện `actions` có độ dài tối đa `env.max_steps_per_ep` (K=20),
  kèm theo vết trạng thái `states` (trong đó `states[i]` là trạng thái ngay trước `actions[i]`)
  và điểm thích nghi `fitness`.
- Khởi tạo & Đánh giá (Rollout & Dynamic Repair): Khi thực thi một chuỗi sự kiện ứng viên
  trên `Environment`, nếu một gen tại bước thứ `t` không hợp lệ ở trạng thái hiện tại (do
  lai ghép hoặc đột biến làm lệch đường đi) hoặc chuỗi ứng viên ngắn hơn K bước, cơ chế
  Sửa lỗi động (Dynamic Repair) sẽ tự động chọn một hành động hợp lệ từ `env.get_valid_actions(state)`
  để cá thể không bao giờ thực thi hành động lỗi và luôn đi hết khả năng khám phá.
- Hàm thích nghi (Fitness): Kết hợp phần thưởng khám phá trực tiếp từ môi trường (`ep_reward`),
  số lần phát hiện transition/pair mới (`0.5 * new_discoveries`) và độ đa dạng cấu trúc nội tại
  (`0.2 * len(unique_transitions)`). Thành phần cấu trúc giúp duy trì áp lực chọn lọc ở các
  thế hệ sau khi các nhánh nông đã bị mở hết và môi trường chỉ trả về phần thưởng phạt lặp (-0.05).
- Tiến hóa qua các thế hệ (Elitism, Tournament Selection, Single-point Crossover, Mutation):
  + Elitism giữ lại `elite_size` cá thể tốt nhất sang thế hệ kế tiếp mà không gọi lại `env.step()`
    để tiết kiệm ngân sách tương tác; đồng thời điều chỉnh `fitness` của Elite về mức
    Structural Fitness (`0.2 * len(unique_transitions)`) để tránh việc cá thể ở thế hệ đầu
    ôm điểm thưởng lịch sử cao vĩnh viễn và thống trị quần thể ở các thế hệ sau.
  + Sau khi lai ghép 1 điểm cắt (Single-point Crossover), thuật toán dùng `env.transition_map`
    để dò lại chính xác chuỗi trạng thái hợp lệ (`ref_states`) của cá thể con trước khi đột biến.
  + Sau khi đột biến tại vị trí `idx`, phần đuôi phía sau `idx` bị cắt bỏ (`child_actions[:idx + 1]`)
    để `evaluate_individual()` tự động điền tiếp các bước hợp lệ mới bằng Dynamic Repair.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

try:
    from src.env import Environment
except ImportError:
    from env import Environment


@dataclass
class Individual:
    """Biểu diễn một cá thể (một chuỗi ca kiểm thử) trong quần thể GA.

    Attributes:
        actions: Chuỗi sự kiện thực tế đã thực thi hợp lệ trên FSM (độ dài <= max_steps_per_ep).
        states: Chuỗi trạng thái tương ứng ngay trước mỗi hành động (`states[i]` là trạng thái
            trước khi thực hiện `actions[i]`), dùng để định vị chính xác trạng thái khi đột biến.
        fitness: Điểm thích nghi đánh giá chất lượng khám phá và độ đa dạng chuyển tiếp của cá thể.
    """

    actions: list[str]
    states: list[str]
    fitness: float


def _get_q(
    q_table: dict[Any, Any] | None,
    state: str,
    action: str,
    default: float = 0.0,
) -> float:
    """Đọc giá trị Q(state, action) từ bảng Q, hỗ trợ cả khóa tuple lẫn dict lồng nhau.

    Args:
        q_table: Bảng Q được truyền từ Q-Learning hoặc khởi tạo trực tuyến.
        state: Tên trạng thái hiện tại.
        action: Tên sự kiện hành động.
        default: Giá trị mặc định khi cặp `(state, action)` chưa có trong bảng Q.

    Returns:
        Giá trị Q tương ứng (kiểu float), mặc định trả về `default` nếu chưa có trong bảng.
    """
    if q_table is None:
        return default

    # Dạng 1: Khóa dạng tuple (state, action) -> float
    if (state, action) in q_table:
        return float(q_table[(state, action)])

    # Dạng 2: Từ điển lồng nhau state -> {action: float}
    state_dict = q_table.get(state)
    if isinstance(state_dict, dict):
        return float(state_dict.get(action, default))

    return default


def _set_q(q_table: dict[Any, Any] | None, state: str, action: str, value: float) -> None:
    """Cập nhật giá trị Q(state, action) vào bảng Q theo đúng định dạng hiện có.

    Nếu `q_table` đang sử dụng khóa chuỗi (dạng nested dict `q_table[state][action]`),
    hàm sẽ cập nhật theo cấu trúc lồng nhau. Trong mọi trường hợp còn lại (bao gồm cả
    khi `q_table` mới khởi tạo rỗng `{}`), hàm mặc định dùng khóa tuple `(state, action)`.

    Args:
        q_table: Bảng Q cần cập nhật (nếu là `None` thì bỏ qua).
        state: Tên trạng thái hiện tại.
        action: Tên sự kiện hành động.
        value: Giá trị Q mới cần ghi nhận.
    """
    if q_table is None:
        return

    # Kiểm tra nếu state đã tồn tại dưới dạng dict hoặc các khóa hiện có trong q_table là kiểu str
    if isinstance(q_table.get(state), dict) or (
        len(q_table) > 0 and isinstance(next(iter(q_table.keys())), str)
    ):
        q_table.setdefault(state, {})[action] = float(value)
    else:
        q_table[(state, action)] = float(value)


def run_ga(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    pop_size: int = 12,
    tournament_k: int = 3,
    crossover_rate: float = 0.8,
    mutation_rate: float = 1.0,
    elite_size: int = 2,
    initial_population: list[list[str]] | None = None,
    q_table: dict[Any, Any] | None = None,
    use_q_mutation: bool = False,
    alpha: float = 0.5,
    gamma: float = 0.9,
    q_init: float = 2.0,
) -> list[list[str]]:
    """Chạy thuật toán di truyền (GA / Q-GA) để sinh bộ kiểm thử trên môi trường FSM.

    Hàm có thể chạy độc lập như GA thuần túy hoặc đóng vai trò là Pha 2 trong kiến trúc
    lai ghép `Q-GA` khi nhận `initial_population` và/hoặc `q_table` từ Pha 1 Q-Learning.

    Args:
        env: Đối tượng `Environment` quản lý máy trạng thái, ngân sách và bộ thu thập test suite.
        budget: Ngân sách số bước `env.step()` tối đa cấp riêng cho lần gọi hàm này.
            Nếu là `None`, sử dụng toàn bộ ngân sách còn lại của `env` (`env.budget`).
        seed: Hạt giống ngẫu nhiên độc lập để đảm bảo tính tái lập qua 30 seeds.
        pop_size: Kích thước quần thể trong mỗi thế hệ (mặc định 12).
        tournament_k: Số lượng cá thể tham gia đấu loại trong Tournament Selection (mặc định 3).
        crossover_rate: Xác suất thực hiện lai ghép một điểm cắt giữa hai cha mẹ (mặc định 0.8).
        mutation_rate: Xác suất thực hiện đột biến trên mỗi cá thể con (mặc định 1.0).
        elite_size: Số lượng cá thể ưu tú nhất được giữ thẳng sang thế hệ sau (mặc định 2).
        initial_population: Danh sách các chuỗi hành động khởi tạo từ Pha 1 Q-Seeding (nếu có).
        q_table: Bảng giá trị Q(s, a) dùng để định hướng đột biến và sửa lỗi động (nếu có).
        use_q_mutation: Bật/tắt chế độ đột biến và sửa lỗi động có định hướng bảng Q.
        alpha: Hệ số học (learning rate) khi cập nhật trực tuyến bảng Q trong lúc chạy GA (mặc định 0.5).
        gamma: Hệ số chiết khấu (discount factor) khi cập nhật trực tuyến bảng Q (mặc định 0.9).
        q_init: Giá trị khởi tạo lạc quan (Optimistic Initial Value) cho cặp `(state, action)` chưa thăm (mặc định 2.0).

    Returns:
        Danh sách các ca kiểm thử (`list[list[str]]`) thu thập được từ `env.get_test_suite()`.
    """
    if not math.isfinite(q_init):
        raise ValueError(f"Tham số q_init phải là số thực hữu hạn, nhận được: {q_init}.")

    if budget is not None and budget <= 0:
        return env.get_test_suite()

    # Khởi tạo bộ sinh ngẫu nhiên cục bộ, tuyệt đối không dùng random.seed() toàn cục.
    rng = random.Random(seed)

    # Xác định trần tổng số bước chạy được phép sử dụng.
    target_budget = env.budget if budget is None else min(env.budget, env.total_steps + budget)

    def _select_q_guided_action(state: str, candidates: list[str], greedy_only: bool = False) -> str:
        """Chọn hành động dựa trên bảng Q (hoặc epsilon-greedy khi sửa lỗi động)."""
        if not greedy_only and rng.random() < 0.2:
            return rng.choice(candidates)
        max_q = max(_get_q(q_table, state, a, default=q_init) for a in candidates)
        best_acts = [
            a for a in candidates if abs(_get_q(q_table, state, a, default=q_init) - max_q) < 1e-9
        ]
        return rng.choice(best_acts)

    def _trace_valid_prefix(actions: list[str]) -> tuple[list[str], list[str], set[tuple[str, str, str]]]:
        """Mô phỏng tĩnh đường đi trên `env.transition_map` mà không tốn `env.step()`.

        Hàm kiểm tra từng hành động từ trạng thái `env.initial`. Nếu gặp hành động không
        hợp lệ tại trạng thái hiện tại (ví dụ sau khi ghép phần đuôi của parent2 sang parent1)
        hoặc chạm trạng thái kết thúc (sink state), hàm dừng lại và chỉ giữ phần prefix hợp lệ.
        """
        cur = env.initial
        valid_acts: list[str] = []
        trace_states: list[str] = []
        unique_trans: set[tuple[str, str, str]] = set()

        for act in actions[: env.max_steps_per_ep]:
            next_st = env.transition_map.get((cur, act))
            if next_st is None:
                break
            trace_states.append(cur)
            valid_acts.append(act)
            unique_trans.add((cur, act, next_st))
            cur = next_st
            if not env.get_valid_actions(cur):
                break

        return valid_acts, trace_states, unique_trans

    def _reconstruct_from_model(actions: list[str]) -> Individual:
        """Khôi phục cá thể từ chuỗi hành động đã chạy ở Pha 1 (Q-Seeding) mà không gọi `step()`.

        Các episode truyền từ Pha 1 Q-Learning đã được thực thi trên `Environment` trước đó.
        Do đó ta dùng bảng chuyển tiếp tĩnh `env.transition_map` để tái tạo `states` và gán
        điểm Structural Fitness nền (`0.2 * len(unique_transitions)`), giúp tiết kiệm 100%
        ngân sách Pha 2 cho việc đánh giá các thế hệ con mới.
        """
        valid_acts, trace_states, unique_trans = _trace_valid_prefix(actions)
        structural_fitness = 0.2 * len(unique_trans)
        return Individual(
            actions=valid_acts,
            states=trace_states,
            fitness=structural_fitness,
        )

    def _structural_fitness(ind: Individual) -> float:
        """Tính lại điểm đa dạng cấu trúc nền cho cá thể Elite khi chuyển sang thế hệ mới.

        Lưu ý thiết kế (Điều chỉnh Fitness của Elite):
        Trong môi trường FSM, phần thưởng khám phá (+1.0 cho transition mới, +0.5 cho pair mới)
        chỉ trao ở lần đầu tiên cạnh đó được mở. Nếu giữ nguyên `fitness` lịch sử của Elite
        từ thế hệ 1 sang các thế hệ sau, các cá thể thế hệ 1 sẽ giữ mức điểm rất cao và
        thống trị Tournament Selection mãi mãi dù chỉ đi quanh các nhánh nông. Vì vậy, khi
        bảo tồn Elite sang thế hệ kế tiếp (không gọi lại `env.step()`), ta cập nhật lại
        `fitness` của Elite về Structural Fitness (`0.2 * len(unique_transitions)`).
        """
        _, _, unique_trans = _trace_valid_prefix(ind.actions)
        return 0.2 * len(unique_trans)

    def evaluate_individual(candidate_actions: list[str]) -> Individual:
        """Thực thi (Rollout) và chấm điểm một cá thể trên `Environment` kết hợp Dynamic Repair.

        Trong quá trình chạy tối đa `env.max_steps_per_ep` bước:
        - Nếu hành động ứng viên ở vị trí `t` hợp lệ tại `state` hiện tại, giữ nguyên hành động đó.
        - Nếu hành động ứng viên không hợp lệ hoặc đã hết danh sách ứng viên (do bị cắt đuôi
          sau đột biến hoặc khởi tạo rỗng), Dynamic Repair sẽ chọn một hành động hợp lệ từ
          `env.get_valid_actions(state)` (ngẫu nhiên nếu GA thuần, hoặc epsilon-greedy theo
          bảng Q nếu bật `use_q_mutation`).
        - Nhờ cơ chế này, mọi cá thể đều chỉ thực thi 100% hành động hợp lệ và không vượt ngân sách.
        """
        if env.total_steps >= target_budget:
            return Individual([], [], -1e9)

        state = env.reset()
        executed_actions: list[str] = []
        visited_states: list[str] = []
        ep_reward = 0.0
        unique_transitions: set[tuple[str, str, str]] = set()
        new_discoveries = 0

        for t in range(env.max_steps_per_ep):
            if env.total_steps >= target_budget:
                break

            valid_actions = env.get_valid_actions(state)
            if not valid_actions:
                break

            # Dynamic Repair: giữ nguyên gen nếu hợp lệ, ngược lại sửa lỗi động sang hành động hợp lệ.
            if t < len(candidate_actions) and candidate_actions[t] in valid_actions:
                action = candidate_actions[t]
            else:
                if use_q_mutation and q_table is not None:
                    action = _select_q_guided_action(state, valid_actions, greedy_only=False)
                else:
                    action = rng.choice(valid_actions)

            visited_states.append(state)
            executed_actions.append(action)

            next_state, reward, done, info = env.step(action)
            ep_reward += reward
            unique_transitions.add((state, action, next_state))

            if info.get("is_new_transition", False) or info.get("is_new_pair", False):
                new_discoveries += 1

            # Cập nhật bảng Q trực tuyến (Online Q-update) nếu q_table được cung cấp.
            if q_table is not None:
                next_valid = env.get_valid_actions(next_state)
                max_next_q = max(
                    (_get_q(q_table, next_state, a, default=q_init) for a in next_valid),
                    default=0.0,
                )
                old_q = _get_q(q_table, state, action, default=q_init)
                new_q = old_q + alpha * (reward + gamma * max_next_q - old_q)
                _set_q(q_table, state, action, new_q)

            state = next_state

            if done or info.get("budget_exhausted", False) or env.total_steps >= target_budget:
                break

        # Ở các thế hệ sau, khi các nhánh nông đã được khám phá hết, nhiều cá thể chỉ nhận
        # reward âm (-0.05) mỗi bước. Thành phần `0.2 * len(unique_transitions)` giúp ưu tiên
        # những cá thể đi qua nhiều cạnh phân biệt thay vì lặp vòng cục bộ hoặc kết thúc sớm;
        # còn `0.5 * new_discoveries` thưởng đậm cho cá thể mở thêm được transition/pair mới.
        fitness = ep_reward + 0.2 * len(unique_transitions) + 0.5 * new_discoveries
        return Individual(
            actions=executed_actions,
            states=visited_states,
            fitness=fitness,
        )

    def tournament_selection(current_pop: list[Individual]) -> Individual:
        """Chọn một cá thể cha/mẹ thông qua đấu loại trực tiếp giữa `tournament_k` ứng viên."""
        k = min(max(1, tournament_k), len(current_pop))
        candidates = rng.sample(current_pop, k)
        return max(candidates, key=lambda ind: ind.fitness)

    # -------------------------------------------------------------------------
    # Bước 1: Khởi tạo quần thể ban đầu (Population Initialization)
    # -------------------------------------------------------------------------
    population: list[Individual] = []

    if initial_population is not None:
        # Trường hợp Q-Seeding: tái cấu trúc các chuỗi từ Pha 1 mà không tốn env.step().
        # Ưu tiên các chuỗi đi qua nhiều bước/cạnh hợp lệ nhất.
        reconstructed = [_reconstruct_from_model(seq) for seq in initial_population if seq]
        reconstructed = [ind for ind in reconstructed if len(ind.actions) > 0]
        reconstructed.sort(key=lambda ind: (ind.fitness, len(ind.actions)), reverse=True)
        population.extend(reconstructed[:pop_size])

        # Nếu số cá thể từ Pha 1 ít hơn pop_size, sinh bù bằng rollout thực tế.
        while len(population) < pop_size and env.total_steps < target_budget:
            ind = evaluate_individual([])
            if ind.actions:
                population.append(ind)
    else:
        # Trường hợp GA thuần hoặc Q-GA-Mut: khởi tạo hoàn toàn bằng rollout thực tế.
        while len(population) < pop_size and env.total_steps < target_budget:
            ind = evaluate_individual([])
            if ind.actions:
                population.append(ind)

    # -------------------------------------------------------------------------
    # Bước 2: Vòng lặp tiến hóa qua các thế hệ (Evolutionary Loop)
    # -------------------------------------------------------------------------
    while env.total_steps < target_budget and len(population) > 0:
        # Sắp xếp quần thể theo điểm thích nghi giảm dần.
        population.sort(key=lambda ind: ind.fitness, reverse=True)

        # Elitism: Giữ lại các cá thể tốt nhất sang thế hệ tiếp theo mà không gọi lại env.step(),
        # nhưng điều chỉnh fitness về Structural Fitness nền để tránh đóng băng điểm thưởng lịch sử.
        num_elites = min(max(0, elite_size), len(population), pop_size)
        next_population: list[Individual] = [
            Individual(
                actions=list(elite.actions),
                states=list(elite.states),
                fitness=_structural_fitness(elite),
            )
            for elite in population[:num_elites]
        ]

        # Sinh các cá thể con cho đến khi đủ quy mô quần thể pop_size hoặc cạn ngân sách.
        while len(next_population) < pop_size and env.total_steps < target_budget:
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)

            # Single-point Crossover: ghép phần đầu của parent1 với phần đuôi của parent2.
            if (
                len(parent1.actions) >= 2
                and len(parent2.actions) >= 2
                and rng.random() < crossover_rate
            ):
                max_cut = min(len(parent1.actions), len(parent2.actions)) - 1
                cut = rng.randint(1, max_cut)
                raw_child_actions = (parent1.actions[:cut] + parent2.actions[cut:])[
                    : env.max_steps_per_ep
                ]
            else:
                raw_child_actions = list(parent1.actions)

            # Dò lại chuỗi trạng thái thực tế (ref_states) của child_actions bằng bảng chuyển
            # tiếp tĩnh `env.transition_map` và chỉ giữ phần prefix hợp lệ trước khi đột biến.
            child_actions, ref_states, _ = _trace_valid_prefix(raw_child_actions)

            # Mutation: Đột biến trên prefix hợp lệ và cắt bỏ phần đuôi phía sau vị trí đột biến.
            if rng.random() < mutation_rate and len(child_actions) > 0:
                if use_q_mutation and q_table is not None:
                    # Q-Guided Frontier Mutation: chọn vị trí đột biến tại trạng thái có
                    # tiềm năng bảng Q cao nhất (còn cạnh chưa thăm gần mức q_init) thay vì
                    # chọn vị trí ngẫu nhiên mù, giúp giảm lãng phí chạy lại tiền tố cũ.
                    best_frontier_q = float("-inf")
                    frontier_positions: list[int] = []
                    for pos in range(len(child_actions)):
                        st = ref_states[pos] if pos < len(ref_states) else env.initial
                        st_valid = env.get_valid_actions(st)
                        if not st_valid:
                            continue
                        st_cands = [a for a in st_valid if a != child_actions[pos]] or st_valid
                        pos_max_q = max(
                            _get_q(q_table, st, a, default=q_init) for a in st_cands
                        )
                        if pos_max_q > best_frontier_q + 1e-9:
                            best_frontier_q = pos_max_q
                            frontier_positions = [pos]
                        elif abs(pos_max_q - best_frontier_q) <= 1e-9:
                            frontier_positions.append(pos)
                    idx = (
                        rng.choice(frontier_positions)
                        if frontier_positions
                        else rng.randrange(len(child_actions))
                    )
                else:
                    idx = rng.randrange(len(child_actions))

                s = ref_states[idx] if idx < len(ref_states) else env.initial
                valid = env.get_valid_actions(s)

                if valid:
                    candidates = [a for a in valid if a != child_actions[idx]] or valid
                    if use_q_mutation and q_table is not None:
                        new_act = _select_q_guided_action(s, candidates, greedy_only=True)
                    else:
                        new_act = rng.choice(candidates)

                    child_actions[idx] = new_act
                    # Bắt buộc cắt bỏ phần đuôi sau vị trí đột biến idx vì trạng thái tại
                    # bước idx + 1 đã thay đổi; evaluate_individual() sẽ tự động điền tiếp
                    # các bước hợp lệ mới thông qua cơ chế Dynamic Repair.
                    child_actions = child_actions[: idx + 1]

            # Đánh giá cá thể con trên môi trường thật (tốn ngân sách step).
            if env.total_steps >= target_budget:
                break

            child = evaluate_individual(child_actions)
            if child.actions:
                next_population.append(child)

        population = next_population

    return env.get_test_suite()


GA_TUNED_MUTATION_RATE: float = 1.0


def run_ga_tuned(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    **kwargs: Any,
) -> list[list[str]]:
    """Pure GA với `mutation_rate` tinh chỉnh riêng trên `seeds 1–5` (v2).

    Kết quả lưới tinh chỉnh `p_m ∈ {0.1, 0.2, 0.3, 0.5, 0.8, 1.0}` trên đủ 7 benchmark v2
    (`results/tuning_n3_ga_pm.csv`, `seeds 1–5`) xác nhận `p_m = 1.0` cho hiệu năng cao nhất
    và ổn định nhất (`MeanTC_7 = 43.22%`, `MeanTPC_7 = 22.59%`, đứng đầu 7/7 mô hình về TPC),
    phản bác nghi ngại rằng việc đặt `p_m = 1.0` gây bất lợi cho baseline `Pure GA`.
    """
    kwargs.pop("mutation_rate", None)
    return run_ga(
        env,
        budget=budget,
        seed=seed,
        mutation_rate=GA_TUNED_MUTATION_RATE,
        **kwargs,
    )


def compact_test_suite(
    model_or_env: dict[str, Any] | Environment,
    test_suite: list[list[str]],
    preserve_pairs: bool = True,
) -> list[list[str]]:
    """Nén bộ kiểm thử hậu xử lý offline bằng Greedy Set-Cover (0 `env.step()`).

    Mô phỏng tĩnh từng test case trên bảng chuyển tiếp `transition_map` để tính tập
    transitions (và transition-pairs nếu `preserve_pairs=True`), sau đó chọn tham lam
    từng test case phủ thêm nhiều phần tử chưa phủ nhất; phá hòa ưu tiên chuỗi ngắn hơn,
    rồi ưu tiên thứ tự xuất hiện để đảm bảo tất định.

    Args:
        model_or_env: Từ điển mô hình JSON (`{"initial", "transitions", ...}`) hoặc `Environment`.
        test_suite: Danh sách các ca kiểm thử gốc (`list[list[str]]`).
        preserve_pairs: Nếu `True`, bảo toàn cả 100% transition-pairs; nếu `False`, chỉ
            bảo toàn 100% transitions.

    Returns:
        Danh sách con các ca kiểm thử đã nén, bảo toàn 100% độ bao phủ mục tiêu.
    """
    if not test_suite:
        return []

    if isinstance(model_or_env, dict):
        initial: str = str(model_or_env["initial"])
        trans_map: dict[tuple[str, str], str] = {
            (str(t["from"]), str(t["event"])): str(t["to"])
            for t in model_or_env["transitions"]
        }
    else:
        initial = str(model_or_env.initial)
        trans_map = model_or_env.transition_map

    entries: list[
        tuple[
            int,
            int,
            list[str],
            set[tuple[str, str, str]],
            set[tuple[tuple[str, str, str], tuple[str, str, str]]],
        ]
    ] = []
    universe_trans: set[tuple[str, str, str]] = set()
    universe_pairs: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()

    for idx, tc in enumerate(test_suite):
        cur = initial
        covered_t: set[tuple[str, str, str]] = set()
        covered_p: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()
        prev_edge: tuple[str, str, str] | None = None

        for event in tc:
            next_st = trans_map.get((cur, event))
            if next_st is None:
                break
            edge = (cur, event, next_st)
            covered_t.add(edge)
            if preserve_pairs and prev_edge is not None:
                covered_p.add((prev_edge, edge))
            prev_edge = edge
            cur = next_st

        universe_trans.update(covered_t)
        if preserve_pairs:
            universe_pairs.update(covered_p)
        entries.append((idx, len(tc), list(tc), covered_t, covered_p))

    if not universe_trans and not universe_pairs:
        return []

    remaining_trans = set(universe_trans)
    remaining_pairs = set(universe_pairs) if preserve_pairs else set()
    selected: list[list[str]] = []
    used_indices: set[int] = set()

    while remaining_trans or remaining_pairs:
        best_entry = None
        best_key: tuple[int, int, int] | None = None

        for entry in entries:
            idx, tc_len, _tc, c_t, c_p = entry
            if idx in used_indices:
                continue
            gain = len(c_t & remaining_trans) + (
                len(c_p & remaining_pairs) if preserve_pairs else 0
            )
            if gain <= 0:
                continue
            cand_key = (gain, -tc_len, -idx)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_entry = entry

        if best_entry is None:
            break

        idx, _tc_len, tc, c_t, c_p = best_entry
        used_indices.add(idx)
        selected.append(tc)
        remaining_trans -= c_t
        if preserve_pairs:
            remaining_pairs -= c_p

    return selected
