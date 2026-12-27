"""[N4] Runner điều phối thực nghiệm nhiều seed, tính Mutation Score (kèm change_output & Deep-MS),
nén bộ kiểm thử offline và xuất kết quả ra CSV.

Ví dụ chạy từ thư mục gốc repository:
    python src/run.py --system login --algo qlearn --seed 1 --budget 300
    python src/run.py --system official --algo all --seeds 101-130 --budget 3000
    python src/run.py --system official_v2 --algo all_v2 --seeds 101-130 --budget auto
"""

from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algos import (
    run_ga,
    run_q_ga,
    run_q_ga_mut,
    run_q_ga_seed,
    run_qlearn_suite,
    run_random_walk,
)
from src.env import Environment
from src.mutation import (
    evaluate_suite_mutation_breakdown,
    filter_non_equivalent_mutants,
    generate_all_mutants,
    mutation_score,
)
from src.sut import load_model

OFFICIAL_SYSTEMS: tuple[str, ...] = (
    "TCP_Windows8_Client",
    "GnuTLS_3.3.8_client_full",
    "ActiveMQ__two_client_will_retain",
    "Dropbear-v2020.81",
)

LARGE_V2_SYSTEMS: tuple[str, ...] = (
    "OpenSSH-8.8p1",
    "TCP_Linux_Server",
    "BitVise2",
)

OFFICIAL_V2_SYSTEMS: tuple[str, ...] = OFFICIAL_SYSTEMS + LARGE_V2_SYSTEMS

CANONICAL_ALGOS: tuple[str, ...] = (
    "random_walk",
    "ga",
    "qlearn",
    "q_ga",
    "q_ga_seed",
    "q_ga_mut",
)

V2_EXTRA_ALGOS: tuple[str, ...] = (
    "ga_tuned",
    "q_ga_nocross",
    "q_ga_adap",
)

CANONICAL_ALGOS_V2: tuple[str, ...] = CANONICAL_ALGOS + V2_EXTRA_ALGOS

ALGO_ALIASES: dict[str, str] = {
    "random_walk": "random_walk",
    "rw": "random_walk",
    "ga": "ga",
    "pure_ga": "ga",
    "ga_tuned": "ga_tuned",
    "ga-tuned": "ga_tuned",
    "pure_ga_tuned": "ga_tuned",
    "qlearn": "qlearn",
    "q_learning": "qlearn",
    "q-learning": "qlearn",
    "q_ga": "q_ga",
    "q-ga": "q_ga",
    "q_ga_full": "q_ga",
    "q_ga_seed": "q_ga_seed",
    "q-ga-seed": "q_ga_seed",
    "q_ga_mut": "q_ga_mut",
    "q-ga-mut": "q_ga_mut",
    "q_ga_nocross": "q_ga_nocross",
    "q-ga-nocross": "q_ga_nocross",
    "q_ga_no_cross": "q_ga_no_cross",
    "q_ga_adap": "q_ga_adap",
    "q-ga-adap": "q_ga_adap",
    "q_ga_adaptive": "q_ga_adap",
}


def _resolve_optional_callable(
    module_names: tuple[str, ...],
    attr_name: str,
) -> Callable[..., Any] | None:
    """Tìm hàm tùy chọn từ các module thuật toán (tránh xung đột merge với nhánh N2/N3)."""
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, attr_name, None)
        if callable(fn):
            return fn
    return None


def _run_ga_tuned(env: Environment, budget: int, seed: int) -> list[list[str]]:
    fn = _resolve_optional_callable(("src.algos", "src.algos.ga"), "run_ga_tuned")
    if fn is not None:
        return fn(env, budget=budget, seed=seed)
    return run_ga(env, budget=budget, seed=seed, mutation_rate=0.2)


def _run_q_ga_nocross(env: Environment, budget: int, seed: int) -> list[list[str]]:
    fn = _resolve_optional_callable(("src.algos", "src.algos.q_ga"), "run_q_ga_nocross")
    if fn is not None:
        return fn(env, budget=budget, seed=seed)
    return run_q_ga(env, budget=budget, seed=seed, crossover_rate=0.0)


def _run_q_ga_adap(env: Environment, budget: int, seed: int) -> list[list[str]]:
    fn = _resolve_optional_callable(
        ("src.algos", "src.algos.q_ga", "src.algos.qlearn"),
        "run_q_ga_adap",
    )
    if fn is not None:
        return fn(env, budget=budget, seed=seed)
    raise NotImplementedError(
        "Thuật toán 'q_ga_adap' đang chờ nhánh n2-qlearn merge hàm run_q_ga_adap()."
    )


def _fallback_compact_test_suite(
    model_data: dict[str, Any],
    test_suite: list[list[str]],
    max_steps_per_ep: int = 20,
) -> list[list[str]]:
    """Nén bộ kiểm thử offline bằng Greedy Set-Cover (0 `env.step()`), bảo toàn 100% TC & TPC."""
    if not test_suite:
        return []

    initial: str = model_data["initial"]
    trans_map: dict[tuple[str, str], str] = {
        (t["from"], t["event"]): t["to"] for t in model_data["transitions"]
    }

    entries: list[tuple[int, int, list[str], set[tuple[str, str, str]], set[tuple[tuple[str, str, str], tuple[str, str, str]]]]] = []
    universe_trans: set[tuple[str, str, str]] = set()
    universe_pairs: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()

    for idx, tc in enumerate(test_suite):
        cur = initial
        covered_t: set[tuple[str, str, str]] = set()
        covered_p: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()
        prev_t: tuple[str, str, str] | None = None
        for event in tc[:max_steps_per_ep]:
            next_st = trans_map.get((cur, event))
            if next_st is None:
                break
            edge = (cur, event, next_st)
            covered_t.add(edge)
            if prev_t is not None:
                covered_p.add((prev_t, edge))
            prev_t = edge
            cur = next_st
        universe_trans.update(covered_t)
        universe_pairs.update(covered_p)
        entries.append((idx, len(tc), list(tc), covered_t, covered_p))

    if not universe_trans and not universe_pairs:
        return []

    remaining_trans = set(universe_trans)
    remaining_pairs = set(universe_pairs)
    selected: list[list[str]] = []
    used_indices: set[int] = set()

    while remaining_trans or remaining_pairs:
        best_entry = None
        best_key: tuple[int, int, int, int] | None = None
        for entry in entries:
            idx, tc_len, _tc, c_t, c_p = entry
            if idx in used_indices:
                continue
            new_t = len(c_t & remaining_trans)
            new_p = len(c_p & remaining_pairs)
            gain = new_t + new_p
            if gain <= 0:
                continue
            cand_key = (gain, new_p, -tc_len, -idx)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_entry = entry
        if best_entry is None:
            break
        idx, _tc_len, tc, c_t, c_p = best_entry
        used_indices.add(idx)
        selected.append(tc)
        remaining_trans -= c_t
        remaining_pairs -= c_p

    return selected


def compact_suite_offline(
    loaded_model: dict[str, Any],
    env: Environment,
    test_suite: list[list[str]],
    max_steps_per_ep: int = 20,
) -> list[list[str]]:
    """Gọi `compact_test_suite` của N3 nếu đã merge; ngược lại dùng Greedy Set-Cover offline."""
    fn = _resolve_optional_callable(
        ("src.algos", "src.algos.q_ga", "src.algos.ga"),
        "compact_test_suite",
    )
    if fn is not None:
        try:
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            first_name = params[0].name.lower() if params else ""
            first_arg: Any = env if first_name == "env" else loaded_model
            return fn(first_arg, test_suite)
        except TypeError:
            try:
                return fn(env, test_suite)
            except TypeError:
                return fn(loaded_model, test_suite)
    return _fallback_compact_test_suite(loaded_model, test_suite, max_steps_per_ep=max_steps_per_ep)


AlgoRunner = Callable[[Environment, int, int], list[list[str]]]

ALGO_RUNNERS: dict[str, AlgoRunner] = {
    "random_walk": lambda env, budget, seed: run_random_walk(env, budget=budget, seed=seed),
    "ga": lambda env, budget, seed: run_ga(env, budget=budget, seed=seed),
    "ga_tuned": _run_ga_tuned,
    "qlearn": lambda env, budget, seed: run_qlearn_suite(env, budget=budget, seed=seed),
    "q_ga": lambda env, budget, seed: run_q_ga(env, budget=budget, seed=seed),
    "q_ga_seed": lambda env, budget, seed: run_q_ga_seed(env, budget=budget, seed=seed),
    "q_ga_mut": lambda env, budget, seed: run_q_ga_mut(env, budget=budget, seed=seed),
    "q_ga_nocross": _run_q_ga_nocross,
    "q_ga_adap": _run_q_ga_adap,
}

CONVERGENCE_HEADER: list[str] = [
    "system",
    "algo",
    "seed",
    "step",
    "state_coverage",
    "transition_coverage",
    "transition_pair_coverage",
]

SUMMARY_HEADER: list[str] = [
    "system",
    "algo",
    "seed",
    "budget",
    "final_state_cov",
    "final_trans_cov",
    "final_pair_cov",
    "steps_to_max_cov",
    "suite_size",
    "mutation_score",
    "ms_structural",
    "ms_change_output",
    "deep_ms",
    "compacted_suite_size",
    "compacted_ms",
    "runtime_sec",
]


def resolve_model_path(system_spec: str, models_dir: Path | None = None) -> tuple[str, Path]:
    """Chuẩn hóa tên hoặc đường dẫn mô hình JSON và trả về `(system_name, json_path)`."""
    models_root = models_dir or (ROOT_DIR / "models")
    raw = system_spec.strip()
    candidate = Path(raw)

    if candidate.is_file():
        data = load_model(candidate)
        return str(data["name"]), candidate.resolve()

    stem = raw[:-5] if raw.lower().endswith(".json") else raw
    direct = models_root / f"{stem}.json"
    if direct.is_file():
        data = load_model(direct)
        return str(data["name"]), direct.resolve()

    lower_stem = stem.lower()
    for p in sorted(models_root.glob("*.json")):
        if p.stem.lower() == lower_stem:
            data = load_model(p)
            return str(data["name"]), p.resolve()

    raise FileNotFoundError(
        f"Không tìm thấy mô hình '{system_spec}' trong '{models_root}'."
    )


def expand_systems(system_arg: str, models_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Giải mã tham số `--system` (tên đơn, danh sách dấu phẩy, `official`/`all`, `large`, `official_v2`/`all_v2`)."""
    tokens = [tok.strip() for tok in system_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("Tham số --system không được rỗng.")

    group_map: dict[str, tuple[str, ...]] = {
        "official": OFFICIAL_SYSTEMS,
        "all": OFFICIAL_SYSTEMS,
        "large": LARGE_V2_SYSTEMS,
        "large_v2": LARGE_V2_SYSTEMS,
        "official_v2": OFFICIAL_V2_SYSTEMS,
        "all_v2": OFFICIAL_V2_SYSTEMS,
    }

    resolved: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()
    for token in tokens:
        group = group_map.get(token.lower())
        if group is not None:
            for name in group:
                sys_name, path = resolve_model_path(name, models_dir=models_dir)
                if path not in seen_paths:
                    seen_paths.add(path)
                    resolved.append((sys_name, path))
        else:
            sys_name, path = resolve_model_path(token, models_dir=models_dir)
            if path not in seen_paths:
                seen_paths.add(path)
                resolved.append((sys_name, path))
    return resolved


def expand_algos(algo_arg: str) -> list[str]:
    """Giải mã tham số `--algo` (tên thuật toán, danh sách dấu phẩy, `all` hoặc `all_v2`)."""
    tokens = [tok.strip().lower() for tok in algo_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("Tham số --algo không được rỗng.")

    resolved: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token == "all":
            for algo in CANONICAL_ALGOS:
                if algo not in seen:
                    seen.add(algo)
                    resolved.append(algo)
            continue
        if token == "all_v2":
            for algo in CANONICAL_ALGOS_V2:
                if algo not in seen:
                    seen.add(algo)
                    resolved.append(algo)
            continue
        canonical = ALGO_ALIASES.get(token)
        if canonical is None:
            valid_list = ", ".join(CANONICAL_ALGOS_V2)
            raise ValueError(
                f"Thuật toán không hợp lệ: '{token}'. Hợp lệ: {valid_list}, all, all_v2."
            )
        if canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)
    return resolved


def parse_seeds(seeds_spec: str) -> list[int]:
    """Phân tích chuỗi seed dạng `'1-30'`, `'1,3,5'` hoặc kết hợp `'1-3,10'`."""
    seeds: list[int] = []
    seen: set[int] = set()
    for part in seeds_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Dải seed không hợp lệ: '{token}'.")
            start, end = int(bounds[0]), int(bounds[1])
            if start > end:
                raise ValueError(f"Dải seed phải tăng dần: '{token}'.")
            for s in range(start, end + 1):
                if s not in seen:
                    seen.add(s)
                    seeds.append(s)
        else:
            s = int(token)
            if s not in seen:
                seen.add(s)
                seeds.append(s)

    if not seeds:
        raise ValueError("Danh sách seeds không được rỗng.")
    return seeds


def resolve_system_budget(
    model_data: dict[str, Any],
    budget: int | str = 3000,
    scale_budget: bool = False,
) -> int:
    """Xác định ngân sách theo quy mô mô hình: >= 30 states dùng `10,000`, nhỏ hơn dùng `3,000`."""
    is_auto = isinstance(budget, str) and budget.strip().lower() == "auto"
    if is_auto or scale_budget:
        return 10000 if len(model_data["states"]) >= 30 else 3000
    val = int(budget)
    if val <= 0:
        raise ValueError(f"Tham số budget phải > 0, nhận được: {budget}.")
    return val


def _validate_run_params(budget: int | str, max_steps_per_ep: int, log_interval: int) -> None:
    if not (isinstance(budget, str) and budget.strip().lower() == "auto"):
        if int(budget) <= 0:
            raise ValueError(f"Tham số budget phải > 0 hoặc 'auto', nhận được: {budget}.")
    if max_steps_per_ep <= 0:
        raise ValueError(f"Tham số max_steps_per_ep phải > 0, nhận được: {max_steps_per_ep}.")
    if log_interval <= 0:
        raise ValueError(f"Tham số log_interval phải > 0, nhận được: {log_interval}.")


def _format_opt_metric(val: float | None) -> float | str:
    if val is None:
        return ""
    return round(float(val), 2)


def run_single_experiment(
    model_path: str | Path,
    algo: str,
    seed: int,
    budget: int | str = 3000,
    max_steps_per_ep: int = 20,
    log_interval: int = 50,
    system_name: str | None = None,
    model_data: dict[str, Any] | None = None,
    mutants: list[dict[str, Any]] | None = None,
    filter_equivalent: bool = True,
    include_change_output: bool = True,
    max_output_mutants_per_edge: int | None = None,
    max_change_output_mutants: int | None = None,
    mutant_sample_seed: int = 1,
    deep_min_depth: int = 5,
    scale_budget: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Chạy 1 cấu hình `(system, algo, seed)` trên `Environment` độc lập và trả về log."""
    _validate_run_params(budget, max_steps_per_ep, log_interval)
    canonical_algo = ALGO_ALIASES.get(algo.lower(), algo.lower())
    if canonical_algo not in ALGO_RUNNERS:
        raise ValueError(f"Thuật toán không hỗ trợ: '{algo}'.")

    path = Path(model_path)
    loaded_model = model_data if model_data is not None else load_model(path)
    sys_label = system_name or str(loaded_model["name"])
    sys_budget = resolve_system_budget(loaded_model, budget=budget, scale_budget=scale_budget)

    if mutants is None:
        if filter_equivalent:
            eval_mutants, _ = filter_non_equivalent_mutants(
                loaded_model,
                valid_only=True,
                max_depth=max_steps_per_ep,
                include_change_output=include_change_output,
                max_output_mutants_per_edge=max_output_mutants_per_edge,
                max_change_output_mutants=max_change_output_mutants,
                seed=mutant_sample_seed,
                deep_min_depth=deep_min_depth,
            )
        else:
            eval_mutants = generate_all_mutants(
                loaded_model,
                include_change_output=include_change_output,
                max_output_mutants_per_edge=max_output_mutants_per_edge,
                max_change_output_mutants=max_change_output_mutants,
                seed=mutant_sample_seed,
            )
    else:
        eval_mutants = mutants

    env = Environment(
        str(path),
        budget=sys_budget,
        max_steps_per_ep=max_steps_per_ep,
        log_interval=log_interval,
    )

    runner = ALGO_RUNNERS[canonical_algo]
    t0 = time.perf_counter()
    suite = runner(env, sys_budget, seed)
    runtime_sec = time.perf_counter() - t0

    if not suite:
        suite = env.get_test_suite()

    cov = env.coverage()
    breakdown = evaluate_suite_mutation_breakdown(
        loaded_model,
        eval_mutants,
        suite,
        deep_min_depth=deep_min_depth,
        max_depth=max_steps_per_ep,
    )

    steps_before_compact = env.total_steps
    compacted_suite = compact_suite_offline(
        loaded_model,
        env,
        suite,
        max_steps_per_ep=max_steps_per_ep,
    )
    if env.total_steps != steps_before_compact:
        raise RuntimeError(
            "compact_suite_offline() khong duoc goi env.step() "
            f"(truoc={steps_before_compact}, sau={env.total_steps})."
        )
    compacted_ms = mutation_score(loaded_model, eval_mutants, compacted_suite, as_percentage=True)

    summary_row: dict[str, Any] = {
        "system": sys_label,
        "algo": canonical_algo,
        "seed": seed,
        "budget": sys_budget,
        "final_state_cov": round(float(cov["state_coverage"]), 2),
        "final_trans_cov": round(float(cov["transition_coverage"]), 2),
        "final_pair_cov": round(float(cov["transition_pair_coverage"]), 2),
        "steps_to_max_cov": int(env.steps_to_max_cov),
        "suite_size": len(suite),
        "mutation_score": round(float(breakdown["mutation_score"] or 0.0), 2),
        "ms_structural": _format_opt_metric(breakdown["ms_structural"]),
        "ms_change_output": _format_opt_metric(breakdown["ms_change_output"]),
        "deep_ms": _format_opt_metric(breakdown["deep_ms"]),
        "compacted_suite_size": len(compacted_suite),
        "compacted_ms": round(float(compacted_ms), 2),
        "runtime_sec": round(float(runtime_sec), 4),
    }

    convergence_rows: list[dict[str, Any]] = [
        {
            "system": sys_label,
            "algo": canonical_algo,
            "seed": seed,
            "step": int(entry["step"]),
            "state_coverage": round(float(entry["state_coverage"]), 2),
            "transition_coverage": round(float(entry["transition_coverage"]), 2),
            "transition_pair_coverage": round(float(entry["transition_pair_coverage"]), 2),
        }
        for entry in env.get_convergence_history()
    ]

    return summary_row, convergence_rows


def _write_csv_rows(
    csv_path: Path,
    header: list[str],
    rows: list[dict[str, Any]],
    append: bool = False,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists_nonempty = append and csv_path.is_file() and csv_path.stat().st_size > 0
    fieldnames = list(header)
    if file_exists_nonempty:
        with csv_path.open("r", encoding="utf-8", newline="") as read_handle:
            existing_header = next(csv.reader(read_handle), None)
        if existing_header:
            fieldnames = existing_header
    mode = "a" if append else "w"
    with csv_path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            restval="",
        )
        if not file_exists_nonempty:
            writer.writeheader()
        writer.writerows(rows)


def run_experiments(
    systems: list[tuple[str, Path]],
    algos: list[str],
    seeds: list[int],
    budget: int | str = 3000,
    max_steps_per_ep: int = 20,
    log_interval: int = 50,
    convergence_csv: Path | None = None,
    summary_csv: Path | None = None,
    append: bool = False,
    filter_equivalent: bool = True,
    include_change_output: bool = True,
    max_output_mutants_per_edge: int | None = None,
    max_change_output_mutants: int | None = None,
    mutant_sample_seed: int = 1,
    deep_min_depth: int = 5,
    scale_budget: bool = False,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Điều phối chạy thực nghiệm hàng loạt và ghi ra 2 file CSV kết quả."""
    _validate_run_params(budget, max_steps_per_ep, log_interval)
    all_summary_rows: list[dict[str, Any]] = []
    all_convergence_rows: list[dict[str, Any]] = []

    if not append:
        if convergence_csv is not None:
            _write_csv_rows(convergence_csv, CONVERGENCE_HEADER, [], append=False)
        if summary_csv is not None:
            _write_csv_rows(summary_csv, SUMMARY_HEADER, [], append=False)

    total_runs = len(systems) * len(algos) * len(seeds)
    run_idx = 0

    for sys_name, model_path in systems:
        model_data = load_model(model_path)
        sys_budget = resolve_system_budget(model_data, budget=budget, scale_budget=scale_budget)
        if filter_equivalent:
            eval_mutants, mut_stats = filter_non_equivalent_mutants(
                model_data,
                valid_only=True,
                max_depth=max_steps_per_ep,
                include_change_output=include_change_output,
                max_output_mutants_per_edge=max_output_mutants_per_edge,
                max_change_output_mutants=max_change_output_mutants,
                seed=mutant_sample_seed,
                deep_min_depth=deep_min_depth,
            )
            if verbose:
                n_out = mut_stats["by_operator_valid"].get("change_output", 0)
                print(
                    f"[Model] {sys_name} (B={sys_budget}): "
                    f"{mut_stats['valid_mutants']}/{mut_stats['total']} valid mutants "
                    f"(change_output={n_out}, deep>={deep_min_depth}={mut_stats['deep_valid_mutants']}, "
                    f"filtered={mut_stats['filtered_out']})"
                )
        else:
            eval_mutants = generate_all_mutants(
                model_data,
                include_change_output=include_change_output,
                max_output_mutants_per_edge=max_output_mutants_per_edge,
                max_change_output_mutants=max_change_output_mutants,
                seed=mutant_sample_seed,
            )
            if verbose:
                print(
                    f"[Model] {sys_name} (B={sys_budget}): "
                    f"{len(eval_mutants)} total mutants (no filter)"
                )

        for algo in algos:
            for seed in seeds:
                run_idx += 1
                summary_row, conv_rows = run_single_experiment(
                    model_path=model_path,
                    algo=algo,
                    seed=seed,
                    budget=sys_budget,
                    max_steps_per_ep=max_steps_per_ep,
                    log_interval=log_interval,
                    system_name=sys_name,
                    model_data=model_data,
                    mutants=eval_mutants,
                    filter_equivalent=filter_equivalent,
                    include_change_output=include_change_output,
                    max_output_mutants_per_edge=max_output_mutants_per_edge,
                    max_change_output_mutants=max_change_output_mutants,
                    mutant_sample_seed=mutant_sample_seed,
                    deep_min_depth=deep_min_depth,
                    scale_budget=False,
                )
                all_summary_rows.append(summary_row)
                all_convergence_rows.extend(conv_rows)

                if convergence_csv is not None:
                    _write_csv_rows(convergence_csv, CONVERGENCE_HEADER, conv_rows, append=True)
                if summary_csv is not None:
                    _write_csv_rows(summary_csv, SUMMARY_HEADER, [summary_row], append=True)

                if verbose:
                    deep_lbl = "N/A" if summary_row["deep_ms"] == "" else f"{summary_row['deep_ms']:6.2f}%"
                    print(
                        f"  [{run_idx:>3}/{total_runs}] {sys_name} | {algo:<12} | seed={seed:<3} "
                        f"| trans={summary_row['final_trans_cov']:6.2f}% "
                        f"| pair={summary_row['final_pair_cov']:6.2f}% "
                        f"| mut={summary_row['mutation_score']:6.2f}% "
                        f"| deep={deep_lbl} "
                        f"| suite={summary_row['suite_size']}->{summary_row['compacted_suite_size']} "
                        f"| {summary_row['runtime_sec']:.3f}s"
                    )

    return all_summary_rows, all_convergence_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Runner thực nghiệm sinh ca kiểm thử FSM (Q-GA v1/v2 & Baselines)."
    )
    parser.add_argument(
        "--system",
        default="login",
        help=(
            "Tên hệ thống (vd: login, TCP_Windows8_Client), đường dẫn JSON, danh sách phân tách "
            "dấu phẩy, 'official'/'all' (4 benchmark v1), 'large' (3 mô hình lớn), hoặc "
            "'official_v2'/'all_v2' (đủ 7 benchmark)."
        ),
    )
    parser.add_argument(
        "--algo",
        default="all",
        help=(
            "Thuật toán cần chạy: random_walk, ga, ga_tuned, qlearn, q_ga, q_ga_seed, q_ga_mut, "
            "q_ga_nocross, q_ga_adap, danh sách dấu phẩy, 'all' (6 cấu hình v1), hoặc 'all_v2'."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Chạy 1 seed đơn lẻ (mặc định 1 nếu không truyền --seeds).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Dải/danh sách seeds (vd: '1-5' hoặc '101-130' hoặc '1,2,3').",
    )
    parser.add_argument(
        "--budget",
        type=str,
        default="3000",
        help="Ngân sách bước gọi env.step() tối đa hoặc 'auto' (3000 cho <30s, 10000 cho >=30s).",
    )
    parser.add_argument(
        "--scale-budget",
        action="store_true",
        help="Tự động dùng budget=10000 cho mô hình >=30 states và budget=3000 cho mô hình nhỏ hơn.",
    )
    parser.add_argument(
        "--max-steps-per-ep",
        type=int,
        default=20,
        help="Độ dài tối đa của 1 test case/episode (mặc định: 20).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Chu kỳ bước chạy ghi log hội tụ (mặc định: 50).",
    )
    parser.add_argument(
        "--convergence-csv",
        type=Path,
        default=ROOT_DIR / "results" / "convergence.csv",
        help="Đường dẫn xuất convergence.csv (mặc định: results/convergence.csv).",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=ROOT_DIR / "results" / "summary.csv",
        help="Đường dẫn xuất summary.csv (mặc định: results/summary.csv).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Ghi nối tiếp vào CSV hiện có thay vì ghi đè.",
    )
    parser.add_argument(
        "--include-equivalent",
        action="store_true",
        help="Không lọc equivalent/unkillable mutants trước khi tính mutation_score.",
    )
    parser.add_argument(
        "--no-change-output",
        action="store_true",
        help="Bỏ toán tử đột biến change_output (chỉ giữ 4 toán tử gốc v1).",
    )
    parser.add_argument(
        "--max-output-mutants-per-edge",
        type=int,
        default=None,
        help="Giới hạn số mutant change_output lấy mẫu trên mỗi cạnh (mặc định: không giới hạn).",
    )
    parser.add_argument(
        "--max-change-output-mutants",
        type=int,
        default=None,
        help="Giới hạn tổng số mutant change_output lấy mẫu xác định theo seed (mặc định: không giới hạn).",
    )
    parser.add_argument(
        "--mutant-sample-seed",
        type=int,
        default=1,
        help="Seed cố định khi lấy mẫu mutant change_output (mặc định: 1).",
    )
    parser.add_argument(
        "--deep-min-depth",
        type=int,
        default=5,
        help="Ngưỡng độ sâu phân biệt tối thiểu cho chỉ số deep_ms (mặc định: 5).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Ẩn log chi tiết từng lượt chạy.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.seeds is not None and args.seed is not None:
        parser.error("Chỉ truyền một trong hai cờ --seed hoặc --seeds.")

    if args.seeds is not None:
        seeds = parse_seeds(args.seeds)
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [1]

    budget_arg: int | str = args.budget
    if not (isinstance(budget_arg, str) and budget_arg.strip().lower() == "auto"):
        try:
            budget_arg = int(budget_arg)
        except ValueError:
            parser.error(f"Tham số --budget phải là số nguyên dương hoặc 'auto': {args.budget}")

    systems = expand_systems(args.system)
    algos = expand_algos(args.algo)

    run_experiments(
        systems=systems,
        algos=algos,
        seeds=seeds,
        budget=budget_arg,
        max_steps_per_ep=args.max_steps_per_ep,
        log_interval=args.log_interval,
        convergence_csv=args.convergence_csv,
        summary_csv=args.summary_csv,
        append=args.append,
        filter_equivalent=not args.include_equivalent,
        include_change_output=not args.no_change_output,
        max_output_mutants_per_edge=args.max_output_mutants_per_edge,
        max_change_output_mutants=args.max_change_output_mutants,
        mutant_sample_seed=args.mutant_sample_seed,
        deep_min_depth=args.deep_min_depth,
        scale_budget=args.scale_budget,
        verbose=not args.quiet,
    )
    if not args.quiet:
        print(f"Da xuat CSV:\n  - {args.convergence_csv}\n  - {args.summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
