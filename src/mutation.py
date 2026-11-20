"""[N4] Sinh mutant từ máy trạng thái (4 toán tử đột biến) và tính Mutation Score.

Tối ưu hiệu năng cho đánh giá hàng loạt (multi-seed, mô hình lớn):
- Dùng shallow copy (chỉ tạo dict mới cho đúng 1 cạnh bị sửa) thay cho copy.deepcopy.
- Cache trace của mô hình gốc và lập chỉ mục cạnh (delta indexing) để chỉ kiểm tra
  các test case thực sự đi qua vùng bị đột biến.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

try:
    from src.sut import INVALID_MARKER, SUT, load_model
except ImportError:
    from sut import INVALID_MARKER, SUT, load_model

StepOutcome = Optional[tuple[str, str]]
MutantDelta = dict[tuple[str, str], StepOutcome]


def _make_mutant(
    model: dict[str, Any],
    operator: str,
    desc: str,
    transitions: list[dict[str, str]],
    delta: MutantDelta,
) -> dict[str, Any]:
    """Tạo bản sao nông của mô hình FSM kèm danh sách transitions và delta đột biến."""
    mutant = dict(model)
    mutant["transitions"] = transitions
    mutant["mutant_operator"] = operator
    mutant["mutant_desc"] = desc
    mutant["mutant_delta"] = delta
    return mutant


def mutate_change_target(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Toán tử 1: Đổi trạng thái đích `to` của từng transition sang các trạng thái khác."""
    mutants: list[dict[str, Any]] = []
    states: list[str] = model["states"]
    orig_trans: list[dict[str, str]] = model["transitions"]

    for i, t in enumerate(orig_trans):
        key = (t["from"], t["event"])
        has_explicit_output = "output" in t
        orig_output = t.get("output")
        for new_to in states:
            if new_to == t["to"]:
                continue
            new_trans = list(orig_trans)
            mutated_edge = dict(t)
            mutated_edge["to"] = new_to
            new_trans[i] = mutated_edge

            step_output = orig_output if has_explicit_output else new_to
            desc = f"({t['from']}, {t['event']}): {t['to']} -> {new_to}"
            mutants.append(
                _make_mutant(model, "change_target", desc, new_trans, {key: (new_to, step_output)})
            )
    return mutants


def mutate_delete_transition(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Toán tử 2: Xóa từng transition khỏi mô hình."""
    mutants: list[dict[str, Any]] = []
    orig_trans: list[dict[str, str]] = model["transitions"]

    for i, t in enumerate(orig_trans):
        key = (t["from"], t["event"])
        new_trans = orig_trans[:i] + orig_trans[i + 1 :]
        desc = f"delete ({t['from']}, {t['event']} -> {t['to']})"
        mutants.append(_make_mutant(model, "delete_transition", desc, new_trans, {key: None}))
    return mutants


def mutate_change_event(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Toán tử 3: Đổi sự kiện kích hoạt sang sự kiện khác chưa dùng tại trạng thái nguồn."""
    mutants: list[dict[str, Any]] = []
    orig_trans: list[dict[str, str]] = model["transitions"]
    all_events = sorted({t["event"] for t in orig_trans})
    defined_pairs = {(t["from"], t["event"]) for t in orig_trans}

    for i, t in enumerate(orig_trans):
        old_key = (t["from"], t["event"])
        outcome: tuple[str, str] = (t["to"], t.get("output", t["to"]))
        for new_event in all_events:
            if new_event == t["event"] or (t["from"], new_event) in defined_pairs:
                continue
            new_trans = list(orig_trans)
            mutated_edge = dict(t)
            mutated_edge["event"] = new_event
            new_trans[i] = mutated_edge

            new_key = (t["from"], new_event)
            desc = f"({t['from']}, {t['event']} -> {new_event}) -> {t['to']}"
            mutants.append(
                _make_mutant(
                    model,
                    "change_event",
                    desc,
                    new_trans,
                    {old_key: None, new_key: outcome},
                )
            )
    return mutants


def mutate_add_transition(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Toán tử 4: Thêm transition không hợp lệ dẫn về `initial` tại các cặp chưa có cạnh."""
    mutants: list[dict[str, Any]] = []
    orig_trans: list[dict[str, str]] = model["transitions"]
    all_events = sorted({t["event"] for t in orig_trans})
    defined_pairs = {(t["from"], t["event"]) for t in orig_trans}
    target = model["initial"]

    for state in model["states"]:
        for event in all_events:
            key = (state, event)
            if key in defined_pairs:
                continue
            new_trans = list(orig_trans)
            new_trans.append({"from": state, "event": event, "to": target})
            desc = f"add ({state}, {event} -> {target})"
            mutants.append(
                _make_mutant(
                    model,
                    "add_transition",
                    desc,
                    new_trans,
                    {key: (target, target)},
                )
            )
    return mutants


def generate_all_mutants(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Sinh toàn bộ danh sách mutant từ cả 4 toán tử đột biến."""
    return (
        mutate_change_target(model)
        + mutate_delete_transition(model)
        + mutate_change_event(model)
        + mutate_add_transition(model)
    )


def _build_base_outcome_map(model: dict[str, Any]) -> dict[tuple[str, str], tuple[str, str]]:
    return {
        (t["from"], t["event"]): (t["to"], t.get("output", t["to"]))
        for t in model["transitions"]
    }


def _execute_with_delta(
    initial: str,
    base_map: dict[tuple[str, str], tuple[str, str]],
    delta: MutantDelta,
    events: list[str],
) -> list[str]:
    """Mô phỏng nhanh SUT trên delta đột biến mà không cần dựng bảng transitions mới."""
    cur = initial
    trace = [cur]
    for event in events:
        key = (cur, event)
        outcome = delta[key] if key in delta else base_map.get(key)
        if outcome is not None:
            cur = outcome[0]
            trace.append(outcome[1])
        else:
            trace.append(INVALID_MARKER)
    return trace


def is_killed(
    original_model: dict[str, Any],
    mutant_model: dict[str, Any],
    test_suite: list[list[str]],
    orig_traces: list[list[str]] | None = None,
) -> bool:
    """Trả về True nếu ít nhất 1 test case cho trace khác nhau giữa bản gốc và mutant."""
    if not test_suite:
        return False
    if orig_traces is None:
        orig_sut = SUT(original_model)
        orig_traces = [orig_sut.execute(tc) for tc in test_suite]

    mut_sut = SUT(mutant_model)
    return any(orig_traces[idx] != mut_sut.execute(tc) for idx, tc in enumerate(test_suite))


def mutation_score(
    original_model: dict[str, Any],
    mutants: list[dict[str, Any]],
    test_suite: list[list[str]],
    as_percentage: bool = True,
) -> float:
    """Tính tỷ lệ mutant bị giết bởi test_suite (có cache trace gốc và delta indexing)."""
    if not mutants or not test_suite:
        return 0.0

    initial: str = original_model["initial"]
    base_map = _build_base_outcome_map(original_model)

    orig_traces: list[list[str]] = []
    edge_to_tcs: dict[tuple[str, str], list[int]] = {}

    for idx, tc in enumerate(test_suite):
        cur = initial
        trace = [cur]
        seen_keys: set[tuple[str, str]] = set()
        for event in tc:
            key = (cur, event)
            if key not in seen_keys:
                seen_keys.add(key)
                edge_to_tcs.setdefault(key, []).append(idx)
            outcome = base_map.get(key)
            if outcome is not None:
                cur = outcome[0]
                trace.append(outcome[1])
            else:
                trace.append(INVALID_MARKER)
        orig_traces.append(trace)

    killed = 0
    for mutant in mutants:
        delta: MutantDelta | None = mutant.get("mutant_delta")
        if delta is None:
            if is_killed(original_model, mutant, test_suite, orig_traces=orig_traces):
                killed += 1
            continue

        if len(delta) == 1:
            (only_key,) = delta.keys()
            cand_indices: list[int] = edge_to_tcs.get(only_key, [])
        else:
            seen_tc: set[int] = set()
            cand_indices = []
            for key in delta:
                for idx in edge_to_tcs.get(key, ()):
                    if idx not in seen_tc:
                        seen_tc.add(idx)
                        cand_indices.append(idx)

        if not cand_indices:
            continue

        mut_initial = mutant["initial"]
        for idx in cand_indices:
            if _execute_with_delta(mut_initial, base_map, delta, test_suite[idx]) != orig_traces[idx]:
                killed += 1
                break

    ratio = killed / len(mutants)
    return ratio * 100.0 if as_percentage else ratio


def _count_by_operator(mutants: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in mutants:
        op = m["mutant_operator"]
        counts[op] = counts.get(op, 0) + 1
    return counts


def main() -> None:
    """Chạy demo trên login_mini.json (state fallback) và coffeemachine.json (Mealy output)."""
    root = Path(__file__).resolve().parent.parent

    mini_model = load_model(root / "models" / "login_mini.json")
    mini_mutants = generate_all_mutants(mini_model)
    suite_empty: list[list[str]] = []
    suite_happy_only = [["input_user", "pass_ok", "logout"]]
    suite_positive_full = [
        ["input_user", "pass_ok", "logout"],
        ["input_user", "pass_bad", "pass_ok", "logout"],
        ["input_user", "pass_bad", "pass_bad", "pass_ok"],
        ["input_user", "pass_bad", "pass_bad", "pass_bad"],
    ]

    print(
        f"Mo hinh 1: {mini_model['name']} "
        f"({len(mini_model['states'])} states, {len(mini_model['transitions'])} transitions)"
    )
    print(f"  Mutants: {len(mini_mutants)} -> {_count_by_operator(mini_mutants)}")
    for label, suite in [
        ("1. Suite rong (0 test)", suite_empty),
        ("2. Happy path (1 test)", suite_happy_only),
        ("3. Du nhanh hop le (4 tests)", suite_positive_full),
    ]:
        t0 = time.perf_counter()
        score = mutation_score(mini_model, mini_mutants, suite)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        killed = round(score * len(mini_mutants) / 100.0)
        print(
            f"  {label:<30} | Killed: {killed:>3}/{len(mini_mutants)} "
            f"| Mutation Score: {score:6.2f}% ({dt_ms:.2f} ms)"
        )

    coffee_path = root / "models" / "coffeemachine.json"
    if coffee_path.is_file():
        coffee = load_model(coffee_path)
        coffee_mutants = generate_all_mutants(coffee)
        coffee_shallow = [["WATER", "POD", "BUTTON", "CLEAN"]]
        coffee_deep = [
            ["WATER", "POD", "BUTTON", "CLEAN"],
            ["POD", "WATER", "BUTTON", "BUTTON", "CLEAN"],
            ["BUTTON", "WATER", "POD", "CLEAN"],
        ]
        print(
            f"\nMo hinh 2 (Mealy output): {coffee['name']} "
            f"({len(coffee['states'])} states, {len(coffee['transitions'])} transitions)"
        )
        print(f"  Mutants: {len(coffee_mutants)} -> {_count_by_operator(coffee_mutants)}")
        for label, suite in [
            ("1. 1 test ngan", coffee_shallow),
            ("2. 3 test sau (propagation)", coffee_deep),
        ]:
            t0 = time.perf_counter()
            score = mutation_score(coffee, coffee_mutants, suite)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            killed = round(score * len(coffee_mutants) / 100.0)
            print(
                f"  {label:<30} | Killed: {killed:>3}/{len(coffee_mutants)} "
                f"| Mutation Score: {score:6.2f}% ({dt_ms:.2f} ms)"
            )


if __name__ == "__main__":
    main()
