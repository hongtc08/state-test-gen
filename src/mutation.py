"""[N4] Sinh mutant từ máy trạng thái (5 toán tử đột biến) và tính Mutation Score.

Tối ưu hiệu năng cho đánh giá hàng loạt (multi-seed, mô hình lớn):
- Dùng shallow copy (chỉ tạo dict mới cho đúng 1 cạnh bị sửa) thay cho copy.deepcopy.
- Cache trace của mô hình gốc và lập chỉ mục cạnh (delta indexing) để chỉ kiểm tra
  các test case thực sự đi qua vùng bị đột biến.
- Tăng tốc kiểm toán tương đương bằng BFS trên máy tích rút gọn cho mutant đơn cạnh.
"""

from __future__ import annotations

import random
import time
from collections import deque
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


def mutate_change_output(
    model: dict[str, Any],
    max_per_edge: int | None = None,
    max_total: int | None = None,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Toán tử 5: Đổi nhãn đầu ra Mealy `output` của từng transition sang nhãn khác trong O."""
    if (max_per_edge is not None and max_per_edge <= 0) or (
        max_total is not None and max_total <= 0
    ):
        return []

    orig_trans: list[dict[str, str]] = model["transitions"]
    all_outputs = sorted({t["output"] for t in orig_trans if "output" in t})
    if len(all_outputs) <= 1:
        return []

    rng = random.Random(seed)
    mutants: list[dict[str, Any]] = []

    for i, t in enumerate(orig_trans):
        if "output" not in t:
            continue
        orig_out = t["output"]
        candidates = [out for out in all_outputs if out != orig_out]
        if max_per_edge is not None and max_per_edge < len(candidates):
            candidates = sorted(rng.sample(candidates, max_per_edge))
        key = (t["from"], t["event"])
        for new_out in candidates:
            new_trans = list(orig_trans)
            mutated_edge = dict(t)
            mutated_edge["output"] = new_out
            new_trans[i] = mutated_edge

            desc = f"({t['from']}, {t['event']}) output: {orig_out} -> {new_out}"
            mutants.append(
                _make_mutant(
                    model,
                    "change_output",
                    desc,
                    new_trans,
                    {key: (t["to"], new_out)},
                )
            )

    if max_total is not None and max_total < len(mutants):
        indices = sorted(rng.sample(range(len(mutants)), max_total))
        return [mutants[idx] for idx in indices]

    return mutants


def generate_all_mutants(
    model: dict[str, Any],
    include_change_output: bool = False,
    max_output_mutants_per_edge: int | None = None,
    max_change_output_mutants: int | None = None,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Sinh danh sách mutant từ 4 toán tử gốc (và tùy chọn thêm toán tử `change_output`)."""
    mutants = (
        mutate_change_target(model)
        + mutate_delete_transition(model)
        + mutate_change_event(model)
        + mutate_add_transition(model)
    )
    if include_change_output:
        mutants.extend(
            mutate_change_output(
                model,
                max_per_edge=max_output_mutants_per_edge,
                max_total=max_change_output_mutants,
                seed=seed,
            )
        )
    return mutants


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
        mut_initial = mutant.get("initial", initial)
        if mut_initial != initial:
            killed += 1
            continue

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


def _build_valid_events_map(model: dict[str, Any]) -> dict[str, list[str]]:
    valid_map: dict[str, list[str]] = {}
    for t in model["transitions"]:
        valid_map.setdefault(t["from"], []).append(t["event"])
    return valid_map


def _compute_state_distances(
    init_orig: str,
    base_map: dict[tuple[str, str], tuple[str, str]],
    valid_by_state: dict[str, list[str]],
) -> dict[str, int]:
    """Tính khoảng cách BFS ngắn nhất từ `init_orig` tới các trạng thái theo cạnh hợp lệ."""
    dist: dict[str, int] = {init_orig: 0}
    queue: deque[str] = deque([init_orig])
    while queue:
        u = queue.popleft()
        du = dist[u]
        for event in valid_by_state.get(u, ()):
            outcome = base_map.get((u, event))
            if outcome is None:
                continue
            ns = outcome[0]
            if ns not in dist:
                dist[ns] = du + 1
                queue.append(ns)
    return dist


def _check_distinguishable(
    init_orig: str,
    base_map: dict[tuple[str, str], tuple[str, str]],
    valid_by_state: dict[str, list[str]],
    all_events: list[str],
    mutant_model: dict[str, Any],
    valid_only: bool = True,
    max_depth: int | None = 20,
    state_dist: dict[str, int] | None = None,
    use_fast_single_delta: bool = True,
) -> tuple[bool, int]:
    """BFS trên máy tích (s_orig, s_mut) để tìm chuỗi ngắn nhất phân biệt bản gốc và mutant."""
    init_mut: str = mutant_model.get("initial", init_orig)
    if init_orig != init_mut:
        return True, 0

    delta: MutantDelta | None = mutant_model.get("mutant_delta")
    if (
        use_fast_single_delta
        and state_dist is not None
        and delta is not None
        and len(delta) == 1
    ):
        ((u, e), o2) = next(iter(delta.items()))
        if valid_only and (u, e) not in base_map:
            return False, -1
        if not valid_only and e not in all_events:
            return False, -1
        du = state_dist.get(u)
        if du is None:
            return False, -1
        d0 = du + 1
        if max_depth is not None and d0 > max_depth:
            return False, -1

        o1 = base_map.get((u, e))
        out1 = o1[1] if o1 is not None else INVALID_MARKER
        out2 = o2[1] if o2 is not None else INVALID_MARKER
        if out1 != out2:
            return True, d0

        ns1 = o1[0] if o1 is not None else u
        ns2 = o2[0] if o2 is not None else u
        if ns1 == ns2 or (max_depth is not None and d0 >= max_depth):
            return False, -1

        queue: deque[tuple[str, str, int]] = deque([(ns1, ns2, d0)])
        visited: set[tuple[str, str]] = {(ns1, ns2)}
        while queue:
            s1, s2, depth = queue.popleft()
            events = valid_by_state.get(s1, ()) if valid_only else all_events
            for event in events:
                ev_o1 = base_map.get((s1, event))
                key2 = (s2, event)
                ev_o2 = delta[key2] if key2 in delta else base_map.get(key2)

                ev_out1 = ev_o1[1] if ev_o1 is not None else INVALID_MARKER
                ev_out2 = ev_o2[1] if ev_o2 is not None else INVALID_MARKER
                if ev_out1 != ev_out2:
                    return True, depth + 1

                next_s1 = ev_o1[0] if ev_o1 is not None else s1
                next_s2 = ev_o2[0] if ev_o2 is not None else s2
                if next_s1 == next_s2:
                    continue
                if max_depth is not None and depth + 1 >= max_depth:
                    continue
                pair = (next_s1, next_s2)
                if pair not in visited:
                    visited.add(pair)
                    queue.append((next_s1, next_s2, depth + 1))
        return False, -1

    mut_map = None if delta is not None else _build_base_outcome_map(mutant_model)

    queue = deque([(init_orig, init_mut, 0)])
    visited = {(init_orig, init_mut)}

    while queue:
        s1, s2, depth = queue.popleft()
        if max_depth is not None and depth >= max_depth:
            continue

        events = valid_by_state.get(s1, ()) if valid_only else all_events
        for event in events:
            o1 = base_map.get((s1, event))
            key2 = (s2, event)
            if delta is not None:
                o2 = delta[key2] if key2 in delta else base_map.get(key2)
            else:
                assert mut_map is not None
                o2 = mut_map.get(key2)

            out1 = o1[1] if o1 is not None else INVALID_MARKER
            out2 = o2[1] if o2 is not None else INVALID_MARKER
            if out1 != out2:
                return True, depth + 1

            ns1 = o1[0] if o1 is not None else s1
            ns2 = o2[0] if o2 is not None else s2
            pair = (ns1, ns2)
            if pair not in visited:
                visited.add(pair)
                queue.append((ns1, ns2, depth + 1))

    return False, -1


def is_distinguishable_mutant(
    original_model: dict[str, Any],
    mutant_model: dict[str, Any],
    valid_only: bool = True,
    max_depth: int | None = 20,
) -> tuple[bool, int]:
    """Kiểm tra mutant có thể bị giết hay tương đương ngữ nghĩa / bất khả giết.

    Dùng BFS trên máy tích `(s_orig, s_mut)` từ trạng thái khởi tạo:
    - Khi `valid_only=True` (mặc định): chỉ duyệt các sự kiện hợp lệ trên máy gốc tại
      trạng thái hiện tại trong tối đa `max_depth` bước (`K = 20`), phản ánh chính xác
      những mutant có thể bị giết bởi `Environment`.
    - Khi `valid_only=False`: duyệt toàn bộ bảng chữ cái sự kiện để kiểm định tương đương
      ngữ nghĩa thuần túy của ô-tô-mát.

    Returns:
        `(is_killable, min_steps_to_kill)`, với `min_steps_to_kill = -1` nếu không phân biệt được.
    """
    init_orig: str = original_model["initial"]
    base_map = _build_base_outcome_map(original_model)
    valid_by_state = _build_valid_events_map(original_model)
    all_events = sorted(
        {t["event"] for t in original_model["transitions"]}
        | {t["event"] for t in mutant_model["transitions"]}
    )
    return _check_distinguishable(
        init_orig=init_orig,
        base_map=base_map,
        valid_by_state=valid_by_state,
        all_events=all_events,
        mutant_model=mutant_model,
        valid_only=valid_only,
        max_depth=max_depth,
    )


def filter_non_equivalent_mutants(
    original_model: dict[str, Any],
    mutants: list[dict[str, Any]] | None = None,
    valid_only: bool = True,
    max_depth: int | None = 20,
    include_change_output: bool = False,
    max_output_mutants_per_edge: int | None = None,
    max_change_output_mutants: int | None = None,
    seed: int = 1,
    deep_min_depth: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lọc giữ các mutant phân biệt được (loại bỏ equivalent / unkillable mutants).

    Mỗi mutant hợp lệ trả về được gắn thêm trường `min_depth_to_kill` để hỗ trợ tính
    `deep_ms` (độ sâu phân biệt >= `deep_min_depth`).

    Returns:
        `(valid_mutants, stats)` trong đó `stats` ghi chi tiết tổng mutant, số mutant
        hợp lệ, số bị lọc theo từng toán tử, số mutant sâu và độ sâu tối thiểu lớn nhất.
    """
    all_mutants = (
        generate_all_mutants(
            original_model,
            include_change_output=include_change_output,
            max_output_mutants_per_edge=max_output_mutants_per_edge,
            max_change_output_mutants=max_change_output_mutants,
            seed=seed,
        )
        if mutants is None
        else list(mutants)
    )
    init_orig: str = original_model["initial"]
    base_map = _build_base_outcome_map(original_model)
    valid_by_state = _build_valid_events_map(original_model)
    all_events = sorted({t["event"] for t in original_model["transitions"]})
    state_dist = _compute_state_distances(init_orig, base_map, valid_by_state)

    valid_mutants: list[dict[str, Any]] = []
    filtered_mutants: list[dict[str, Any]] = []
    deep_mutants: list[dict[str, Any]] = []
    max_min_depth = 0

    for m in all_mutants:
        delta = m.get("mutant_delta")
        if not valid_only and delta is None:
            m_events = sorted(set(all_events) | {t["event"] for t in m["transitions"]})
        elif not valid_only and delta is not None:
            m_events = sorted(set(all_events) | {k[1] for k in delta})
        else:
            m_events = all_events

        killable, min_depth = _check_distinguishable(
            init_orig=init_orig,
            base_map=base_map,
            valid_by_state=valid_by_state,
            all_events=m_events,
            mutant_model=m,
            valid_only=valid_only,
            max_depth=max_depth,
            state_dist=state_dist if valid_only else None,
        )
        if killable:
            m_valid = dict(m)
            m_valid["min_depth_to_kill"] = min_depth
            valid_mutants.append(m_valid)
            if min_depth >= deep_min_depth:
                deep_mutants.append(m_valid)
            if min_depth > max_min_depth:
                max_min_depth = min_depth
        else:
            filtered_mutants.append(m)

    stats: dict[str, Any] = {
        "total": len(all_mutants),
        "valid_mutants": len(valid_mutants),
        "filtered_out": len(filtered_mutants),
        "equivalent_or_unkillable": len(filtered_mutants),
        "by_operator_total": _count_by_operator(all_mutants),
        "by_operator_valid": _count_by_operator(valid_mutants),
        "by_operator_filtered": _count_by_operator(filtered_mutants),
        "deep_min_depth_threshold": deep_min_depth,
        "deep_valid_mutants": len(deep_mutants),
        "by_operator_deep_valid": _count_by_operator(deep_mutants),
        "max_min_depth_to_kill": max_min_depth,
        "valid_only": valid_only,
        "max_depth": max_depth,
    }
    return valid_mutants, stats


def audit_model_mutants(
    model_or_path: dict[str, Any] | str | Path,
    valid_only: bool = True,
    max_depth: int | None = 20,
    include_change_output: bool = False,
    max_output_mutants_per_edge: int | None = None,
    max_change_output_mutants: int | None = None,
    seed: int = 1,
    deep_min_depth: int = 5,
) -> dict[str, Any]:
    """Kiểm toán toàn bộ tập mutant của một mô hình và trả về bảng thống kê chi tiết."""
    model = load_model(model_or_path)
    all_mutants = generate_all_mutants(
        model,
        include_change_output=include_change_output,
        max_output_mutants_per_edge=max_output_mutants_per_edge,
        max_change_output_mutants=max_change_output_mutants,
        seed=seed,
    )
    _, stats = filter_non_equivalent_mutants(
        model,
        mutants=all_mutants,
        valid_only=valid_only,
        max_depth=max_depth,
        deep_min_depth=deep_min_depth,
    )
    all_events = sorted({t["event"] for t in model["transitions"]})
    all_outputs = sorted({t["output"] for t in model["transitions"] if "output" in t})
    return {
        "name": model["name"],
        "states": len(model["states"]),
        "events": len(all_events),
        "outputs": len(all_outputs),
        "transitions": len(model["transitions"]),
        **stats,
    }


def deep_mutation_score(
    original_model: dict[str, Any],
    mutants: list[dict[str, Any]],
    test_suite: list[list[str]],
    min_depth_threshold: int = 5,
    max_depth: int | None = 20,
    as_percentage: bool = True,
) -> float | None:
    """Tính Mutation Score riêng trên tập mutant khó có `min_depth_to_kill >= min_depth_threshold`.

    Trả về `None` nếu không có mutant nào đạt ngưỡng độ sâu `min_depth_threshold`.
    """
    deep_muts: list[dict[str, Any]] = []
    for m in mutants:
        depth = m.get("min_depth_to_kill")
        if depth is None:
            killable, depth = is_distinguishable_mutant(
                original_model,
                m,
                valid_only=True,
                max_depth=max_depth,
            )
            if not killable:
                continue
        if int(depth) >= min_depth_threshold:
            deep_muts.append(m)

    if not deep_muts:
        return None
    if not test_suite:
        return 0.0
    return mutation_score(original_model, deep_muts, test_suite, as_percentage=as_percentage)


def evaluate_suite_mutation_breakdown(
    original_model: dict[str, Any],
    mutants: list[dict[str, Any]],
    test_suite: list[list[str]],
    deep_min_depth: int = 5,
    max_depth: int | None = 20,
) -> dict[str, float | None]:
    """Đánh giá đồng thời MS tổng, MS cấu trúc, MS `change_output` và Deep-MS trong 1 lượt duyệt."""
    initial: str = original_model["initial"]
    base_map = _build_base_outcome_map(original_model)
    valid_by_state = _build_valid_events_map(original_model)
    all_events = sorted({t["event"] for t in original_model["transitions"]})
    state_dist = _compute_state_distances(initial, base_map, valid_by_state)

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

    total_all = len(mutants)
    killed_all = 0
    total_struct = 0
    killed_struct = 0
    total_out = 0
    killed_out = 0
    total_deep = 0
    killed_deep = 0

    for mutant in mutants:
        is_change_out = mutant.get("mutant_operator") == "change_output"
        if is_change_out:
            total_out += 1
        else:
            total_struct += 1

        depth = mutant.get("min_depth_to_kill")
        if depth is None:
            killable, depth = _check_distinguishable(
                init_orig=initial,
                base_map=base_map,
                valid_by_state=valid_by_state,
                all_events=all_events,
                mutant_model=mutant,
                valid_only=True,
                max_depth=max_depth,
                state_dist=state_dist,
            )
            if not killable:
                depth = -1
        is_deep = int(depth) >= deep_min_depth
        if is_deep:
            total_deep += 1

        was_killed = False
        if test_suite:
            mut_initial = mutant.get("initial", initial)
            if mut_initial != initial:
                was_killed = True
            else:
                delta: MutantDelta | None = mutant.get("mutant_delta")
                if delta is None:
                    was_killed = is_killed(original_model, mutant, test_suite, orig_traces=orig_traces)
                else:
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
                    for idx in cand_indices:
                        if (
                            _execute_with_delta(mut_initial, base_map, delta, test_suite[idx])
                            != orig_traces[idx]
                        ):
                            was_killed = True
                            break

        if was_killed:
            killed_all += 1
            if is_change_out:
                killed_out += 1
            else:
                killed_struct += 1
            if is_deep:
                killed_deep += 1

    def _pct(k: int, n: int) -> float | None:
        if n <= 0:
            return None
        return (k / n) * 100.0

    return {
        "mutation_score": 0.0 if total_all == 0 else (killed_all / total_all) * 100.0,
        "ms_structural": _pct(killed_struct, total_struct),
        "ms_change_output": _pct(killed_out, total_out),
        "deep_ms": _pct(killed_deep, total_deep),
    }


def main() -> None:
    """Chạy demo mutation testing và kiểm toán mutant trên các mô hình chuẩn."""
    root = Path(__file__).resolve().parent.parent

    mini_model = load_model(root / "models" / "login_mini.json")
    mini_mutants, mini_stats = filter_non_equivalent_mutants(mini_model)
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
    print(
        f"  Mutants hop le: {len(mini_mutants)}/{mini_stats['total']} "
        f"(da loc {mini_stats['filtered_out']} -> {mini_stats['by_operator_filtered']})"
    )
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

    print("\nKiem toan Mutant (5 toan tu, gom change_output) tren cac mo hinh trong models/:")
    for name in [
        "login_mini.json",
        "login.json",
        "TCP_Windows8_Client.json",
        "GnuTLS_3.3.8_client_full.json",
        "ActiveMQ__two_client_will_retain.json",
        "Dropbear-v2020.81.json",
        "OpenSSH-8.8p1.json",
        "TCP_Linux_Server.json",
        "BitVise2.json",
    ]:
        p = root / "models" / name
        if not p.is_file():
            continue
        report = audit_model_mutants(p, include_change_output=True)
        n_out = report["by_operator_valid"].get("change_output", 0)
        print(
            f"  {report['name']:34s} | total={report['total']:5d} | valid={report['valid_mutants']:5d} "
            f"| change_out={n_out:5d} | deep(>=5)={report['deep_valid_mutants']:5d} "
            f"| filtered={report['filtered_out']:3d} | max_min_depth={report['max_min_depth_to_kill']}"
        )


if __name__ == "__main__":
    main()
