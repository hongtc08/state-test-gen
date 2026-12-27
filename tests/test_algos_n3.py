"""[N3] Bộ kiểm thử tự động (Unit Tests) cho các thuật toán của thành viên N3.

Bao gồm 5 kịch bản kiểm thử toàn diện cho:
- `run_random_walk` (`src/algos/random_walk.py`)
- `run_ga` (`src/algos/ga.py`)
- `run_q_ga`, `run_q_ga_seed`, `run_q_ga_mut` (`src/algos/q_ga.py`)
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algos.ga import (
    GA_TUNED_MUTATION_RATE,
    compact_test_suite,
    run_ga,
    run_ga_tuned,
)
from src.algos.q_ga import (
    run_q_ga,
    run_q_ga_mut,
    run_q_ga_nocross,
    run_q_ga_seed,
)
from src.algos.random_walk import run_random_walk
from src.env import Environment
from src.mutation import generate_all_mutants, mutation_score
from src.sut import INVALID_MARKER, SUT, load_model


LOGIN_MODEL_PATH = str(ROOT_DIR / "models" / "login.json")


ALGO_RUNNERS: list[tuple[str, Callable[[Environment, int, int], list[list[str]]]]] = [
    ("random_walk", lambda env, b, s: run_random_walk(env, budget=b, seed=s)),
    ("ga", lambda env, b, s: run_ga(env, budget=b, seed=s)),
    ("q_ga", lambda env, b, s: run_q_ga(env, budget=b, seed=s)),
    ("q_ga_seed", lambda env, b, s: run_q_ga_seed(env, budget=b, seed=s)),
    ("q_ga_mut", lambda env, b, s: run_q_ga_mut(env, budget=b, seed=s)),
]


def test_budget_compliance_all_algos() -> None:
    """Kịch bản 1: Cả 5 thuật toán phải tuân thủ đúng ngân sách budget=300 và sinh được test suite."""
    budget = 300
    seed = 7

    for algo_name, runner in ALGO_RUNNERS:
        env = Environment(LOGIN_MODEL_PATH, budget=budget)
        suite = runner(env, budget, seed)

        assert env.total_steps == budget, (
            f"Thuật toán {algo_name} không tiêu thụ đúng budget={budget}: "
            f"total_steps={env.total_steps}"
        )
        assert isinstance(suite, list) and len(suite) >= 1, (
            f"Thuật toán {algo_name} không thu thập được test case nào."
        )


def test_reproducibility_same_seed() -> None:
    """Kịch bản 2: Chạy 2 lần độc lập với cùng seed=42 phải cho kết quả giống hệt nhau 100%."""
    budget = 250
    seed = 42

    for algo_name, runner in ALGO_RUNNERS:
        env1 = Environment(LOGIN_MODEL_PATH, budget=budget)
        suite1 = runner(env1, budget, seed)

        env2 = Environment(LOGIN_MODEL_PATH, budget=budget)
        suite2 = runner(env2, budget, seed)

        assert suite1 == suite2, f"Test suite không tái lập được ở thuật toán {algo_name}."
        assert env1.coverage() == env2.coverage(), (
            f"Coverage không tái lập được ở thuật toán {algo_name}."
        )
        assert env1.total_steps == env2.total_steps, (
            f"Số bước total_steps không tái lập được ở thuật toán {algo_name}."
        )


def test_integration_with_sut_and_mutation() -> None:
    """Kịch bản 3: Test suite từ run_q_ga chạy trên SUT gốc không có INVALID và tính được Mutation Score."""
    budget = 400
    seed = 1

    env = Environment(LOGIN_MODEL_PATH, budget=budget)
    suite = run_q_ga(env, budget=budget, seed=seed)

    model_data = load_model(LOGIN_MODEL_PATH)
    sut = SUT(model_data)

    assert len(suite) > 0
    for tc in suite:
        trace = sut.execute(tc)
        assert INVALID_MARKER not in trace, (
            f"Phát hiện hành động không hợp lệ trên máy gốc trong test case {tc}: trace={trace}"
        )

    mutants = generate_all_mutants(model_data)
    score = mutation_score(model_data, mutants, suite)
    assert 0.0 < score <= 100.0, f"Mutation score không hợp lệ: {score}"


def test_convergence_history_monotonic() -> None:
    """Kịch bản 4: Lịch sử hội tụ ghi đủ các mốc [50, 100, 150, 200, 250] và đơn điệu không giảm."""
    budget = 250
    expected_steps = [50, 100, 150, 200, 250]

    for runner in (run_ga, run_q_ga):
        env = Environment(LOGIN_MODEL_PATH, budget=budget, log_interval=50)
        runner(env, budget=budget, seed=1)

        history = env.get_convergence_history()
        assert [int(entry["step"]) for entry in history] == expected_steps

        for idx in range(1, len(history)):
            prev_entry = history[idx - 1]
            curr_entry = history[idx]
            assert curr_entry["state_coverage"] >= prev_entry["state_coverage"]
            assert curr_entry["transition_coverage"] >= prev_entry["transition_coverage"]
            assert curr_entry["transition_pair_coverage"] >= prev_entry["transition_pair_coverage"]


def test_edge_cases_budget_and_invalid_ratio() -> None:
    """Kịch bản 5: Kiểm tra trường hợp biên budget=0 và seeding_ratio ngoài khoảng (0, 1)."""
    for _, runner in ALGO_RUNNERS:
        env = Environment(LOGIN_MODEL_PATH, budget=100)
        suite = runner(env, 0, 1)
        assert suite == []
        assert env.total_steps == 0

    env_err = Environment(LOGIN_MODEL_PATH, budget=100)
    with pytest.raises(ValueError):
        run_q_ga(env_err, budget=100, seed=1, use_q_seeding=True, seeding_ratio=0.0)

    with pytest.raises(ValueError):
        run_q_ga(env_err, budget=100, seed=1, use_q_seeding=True, seeding_ratio=1.0)


def _static_coverage_sets(
    model_data: dict,
    test_suite: list[list[str]],
) -> tuple[set[tuple[str, str, str]], set[tuple[tuple[str, str, str], tuple[str, str, str]]]]:
    """Mô phỏng tĩnh tập transitions và transition-pairs phủ được bởi một test suite."""
    initial = str(model_data["initial"])
    trans_map = {
        (str(t["from"]), str(t["event"])): str(t["to"])
        for t in model_data["transitions"]
    }
    covered_t: set[tuple[str, str, str]] = set()
    covered_p: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()
    for tc in test_suite:
        cur = initial
        prev_edge: tuple[str, str, str] | None = None
        for event in tc:
            nxt = trans_map.get((cur, event))
            if nxt is None:
                break
            edge = (cur, event, nxt)
            covered_t.add(edge)
            if prev_edge is not None:
                covered_p.add((prev_edge, edge))
            prev_edge = edge
            cur = nxt
    return covered_t, covered_p


def test_compact_test_suite_preserves_coverage_and_zero_steps() -> None:
    """Kịch bản 6 (v2): compact_test_suite bảo toàn 100% transitions & pairs với 0 env.step()."""
    budget = 300
    env = Environment(LOGIN_MODEL_PATH, budget=budget)
    suite = run_q_ga(env, budget=budget, seed=3)
    steps_before = env.total_steps

    # Thêm các test case trùng lặp để chắc chắn có dư thừa cần nén.
    redundant_suite = suite + suite[:3]
    model_data = load_model(LOGIN_MODEL_PATH)

    compacted_from_env = compact_test_suite(env, redundant_suite, preserve_pairs=True)
    compacted_from_dict = compact_test_suite(model_data, redundant_suite, preserve_pairs=True)

    assert env.total_steps == steps_before, "compact_test_suite không được gọi env.step()."
    assert compacted_from_env == compacted_from_dict, "Kết quả nén phải nhất quán giữa env và dict."
    assert len(compacted_from_env) <= len(redundant_suite)
    assert len(compacted_from_env) <= len(suite)

    orig_t, orig_p = _static_coverage_sets(model_data, redundant_suite)
    comp_t, comp_p = _static_coverage_sets(model_data, compacted_from_env)
    assert comp_t == orig_t, "compact_test_suite phải bảo toàn 100% transitions."
    assert comp_p == orig_p, "compact_test_suite(preserve_pairs=True) phải bảo toàn 100% pairs."

    compacted_trans_only = compact_test_suite(model_data, redundant_suite, preserve_pairs=False)
    comp_t_only, _ = _static_coverage_sets(model_data, compacted_trans_only)
    assert comp_t_only == orig_t
    assert len(compacted_trans_only) <= len(compacted_from_env)


def test_run_q_ga_nocross_budget_repro_and_no_crossover(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kịch bản 7 (v2): run_q_ga_nocross đúng budget, tái lập theo seed và không gọi nhánh crossover."""
    budget = 250
    seed = 11

    env1 = Environment(LOGIN_MODEL_PATH, budget=budget)
    suite1 = run_q_ga_nocross(env1, budget=budget, seed=seed)
    assert env1.total_steps <= budget
    assert env1.total_steps == budget
    assert len(suite1) >= 1

    env2 = Environment(LOGIN_MODEL_PATH, budget=budget)
    suite2 = run_q_ga_nocross(env2, budget=budget, seed=seed)
    assert suite1 == suite2
    assert env1.coverage() == env2.coverage()

    # Xác nhận run_q_ga_nocross truyền crossover_rate=0.0 vào run_ga (tắt hẳn nhánh crossover).
    import src.algos.q_ga as q_ga_mod

    captured_rates: list[float] = []
    orig_run_ga = q_ga_mod.run_ga

    def spy_run_ga(*args, **kwargs):
        captured_rates.append(float(kwargs.get("crossover_rate", -1.0)))
        return orig_run_ga(*args, **kwargs)

    monkeypatch.setattr(q_ga_mod, "run_ga", spy_run_ga)
    env3 = Environment(LOGIN_MODEL_PATH, budget=budget)
    run_q_ga_nocross(env3, budget=budget, seed=seed, crossover_rate=0.9)
    assert captured_rates == [0.0], f"Kỳ vọng crossover_rate=0.0, nhận được {captured_rates}"


def test_run_ga_tuned_budget_repro_and_mutation_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kịch bản 8 (v2): run_ga_tuned đúng budget, tái lập theo seed và dùng đúng p_m đã chốt."""
    budget = 250
    seed = 17

    env1 = Environment(LOGIN_MODEL_PATH, budget=budget)
    suite1 = run_ga_tuned(env1, budget=budget, seed=seed)
    assert env1.total_steps <= budget
    assert env1.total_steps == budget
    assert len(suite1) >= 1

    env2 = Environment(LOGIN_MODEL_PATH, budget=budget)
    suite2 = run_ga_tuned(env2, budget=budget, seed=seed)
    assert suite1 == suite2
    assert env1.coverage() == env2.coverage()

    import src.algos.ga as ga_mod

    captured_pm: list[float] = []
    orig_run_ga = ga_mod.run_ga

    def spy_run_ga(*args, **kwargs):
        captured_pm.append(float(kwargs.get("mutation_rate", -1.0)))
        return orig_run_ga(*args, **kwargs)

    monkeypatch.setattr(ga_mod, "run_ga", spy_run_ga)
    env3 = Environment(LOGIN_MODEL_PATH, budget=budget)
    run_ga_tuned(env3, budget=budget, seed=seed, mutation_rate=0.1)
    assert captured_pm == [GA_TUNED_MUTATION_RATE]
