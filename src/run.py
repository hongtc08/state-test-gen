"""[N4] Runner điều phối thực nghiệm nhiều seed, tính Mutation Score và xuất kết quả ra CSV.

Ví dụ chạy từ thư mục gốc repository:
    python src/run.py --system login --algo qlearn --seed 1 --budget 300
    python src/run.py --system official --algo all --seeds 1-30 --budget 3000
"""

from __future__ import annotations

import argparse
import csv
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
from src.mutation import filter_non_equivalent_mutants, generate_all_mutants, mutation_score
from src.sut import load_model

OFFICIAL_SYSTEMS: tuple[str, ...] = (
    "TCP_Windows8_Client",
    "GnuTLS_3.3.8_client_full",
    "ActiveMQ__two_client_will_retain",
    "Dropbear-v2020.81",
)

CANONICAL_ALGOS: tuple[str, ...] = (
    "random_walk",
    "ga",
    "qlearn",
    "q_ga",
    "q_ga_seed",
    "q_ga_mut",
)

ALGO_ALIASES: dict[str, str] = {
    "random_walk": "random_walk",
    "rw": "random_walk",
    "ga": "ga",
    "pure_ga": "ga",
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
}

AlgoRunner = Callable[[Environment, int, int], list[list[str]]]

ALGO_RUNNERS: dict[str, AlgoRunner] = {
    "random_walk": lambda env, budget, seed: run_random_walk(env, budget=budget, seed=seed),
    "ga": lambda env, budget, seed: run_ga(env, budget=budget, seed=seed),
    "qlearn": lambda env, budget, seed: run_qlearn_suite(env, budget=budget, seed=seed),
    "q_ga": lambda env, budget, seed: run_q_ga(env, budget=budget, seed=seed),
    "q_ga_seed": lambda env, budget, seed: run_q_ga_seed(env, budget=budget, seed=seed),
    "q_ga_mut": lambda env, budget, seed: run_q_ga_mut(env, budget=budget, seed=seed),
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
    """Giải mã tham số `--system` (tên đơn, danh sách dấu phẩy, `official` hoặc `all`)."""
    tokens = [tok.strip() for tok in system_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("Tham số --system không được rỗng.")

    resolved: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()
    for token in tokens:
        if token.lower() in {"official", "all"}:
            for name in OFFICIAL_SYSTEMS:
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
    """Giải mã tham số `--algo` (tên thuật toán, danh sách dấu phẩy hoặc `all`)."""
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
        canonical = ALGO_ALIASES.get(token)
        if canonical is None:
            valid_list = ", ".join(CANONICAL_ALGOS)
            raise ValueError(f"Thuật toán không hợp lệ: '{token}'. Hợp lệ: {valid_list}, all.")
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


def _validate_run_params(budget: int, max_steps_per_ep: int, log_interval: int) -> None:
    if budget <= 0:
        raise ValueError(f"Tham số budget phải > 0, nhận được: {budget}.")
    if max_steps_per_ep <= 0:
        raise ValueError(f"Tham số max_steps_per_ep phải > 0, nhận được: {max_steps_per_ep}.")
    if log_interval <= 0:
        raise ValueError(f"Tham số log_interval phải > 0, nhận được: {log_interval}.")


def run_single_experiment(
    model_path: str | Path,
    algo: str,
    seed: int,
    budget: int = 3000,
    max_steps_per_ep: int = 20,
    log_interval: int = 50,
    system_name: str | None = None,
    model_data: dict[str, Any] | None = None,
    mutants: list[dict[str, Any]] | None = None,
    filter_equivalent: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Chạy 1 cấu hình `(system, algo, seed)` trên `Environment` độc lập và trả về log."""
    _validate_run_params(budget, max_steps_per_ep, log_interval)
    canonical_algo = ALGO_ALIASES.get(algo.lower(), algo.lower())
    if canonical_algo not in ALGO_RUNNERS:
        raise ValueError(f"Thuật toán không hỗ trợ: '{algo}'.")

    path = Path(model_path)
    loaded_model = model_data if model_data is not None else load_model(path)
    sys_label = system_name or str(loaded_model["name"])

    if mutants is None:
        if filter_equivalent:
            eval_mutants, _ = filter_non_equivalent_mutants(
                loaded_model,
                valid_only=True,
                max_depth=max_steps_per_ep,
            )
        else:
            eval_mutants = generate_all_mutants(loaded_model)
    else:
        eval_mutants = mutants

    env = Environment(
        str(path),
        budget=budget,
        max_steps_per_ep=max_steps_per_ep,
        log_interval=log_interval,
    )

    runner = ALGO_RUNNERS[canonical_algo]
    t0 = time.perf_counter()
    suite = runner(env, budget, seed)
    runtime_sec = time.perf_counter() - t0

    if not suite:
        suite = env.get_test_suite()

    cov = env.coverage()
    m_score = mutation_score(loaded_model, eval_mutants, suite, as_percentage=True)

    summary_row: dict[str, Any] = {
        "system": sys_label,
        "algo": canonical_algo,
        "seed": seed,
        "budget": budget,
        "final_state_cov": round(float(cov["state_coverage"]), 2),
        "final_trans_cov": round(float(cov["transition_coverage"]), 2),
        "final_pair_cov": round(float(cov["transition_pair_coverage"]), 2),
        "steps_to_max_cov": int(env.steps_to_max_cov),
        "suite_size": len(suite),
        "mutation_score": round(float(m_score), 2),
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
    mode = "a" if append else "w"
    with csv_path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        if not file_exists_nonempty:
            writer.writeheader()
        writer.writerows(rows)


def run_experiments(
    systems: list[tuple[str, Path]],
    algos: list[str],
    seeds: list[int],
    budget: int = 3000,
    max_steps_per_ep: int = 20,
    log_interval: int = 50,
    convergence_csv: Path | None = None,
    summary_csv: Path | None = None,
    append: bool = False,
    filter_equivalent: bool = True,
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
        if filter_equivalent:
            eval_mutants, mut_stats = filter_non_equivalent_mutants(
                model_data,
                valid_only=True,
                max_depth=max_steps_per_ep,
            )
            if verbose:
                print(
                    f"[Model] {sys_name}: {mut_stats['valid_mutants']}/{mut_stats['total']} "
                    f"valid mutants (filtered={mut_stats['filtered_out']})"
                )
        else:
            eval_mutants = generate_all_mutants(model_data)
            if verbose:
                print(f"[Model] {sys_name}: {len(eval_mutants)} total mutants (no filter)")

        for algo in algos:
            for seed in seeds:
                run_idx += 1
                summary_row, conv_rows = run_single_experiment(
                    model_path=model_path,
                    algo=algo,
                    seed=seed,
                    budget=budget,
                    max_steps_per_ep=max_steps_per_ep,
                    log_interval=log_interval,
                    system_name=sys_name,
                    model_data=model_data,
                    mutants=eval_mutants,
                    filter_equivalent=filter_equivalent,
                )
                all_summary_rows.append(summary_row)
                all_convergence_rows.extend(conv_rows)

                if convergence_csv is not None:
                    _write_csv_rows(convergence_csv, CONVERGENCE_HEADER, conv_rows, append=True)
                if summary_csv is not None:
                    _write_csv_rows(summary_csv, SUMMARY_HEADER, [summary_row], append=True)

                if verbose:
                    print(
                        f"  [{run_idx:>3}/{total_runs}] {sys_name} | {algo:<11} | seed={seed:<2} "
                        f"| trans={summary_row['final_trans_cov']:6.2f}% "
                        f"| pair={summary_row['final_pair_cov']:6.2f}% "
                        f"| mut={summary_row['mutation_score']:6.2f}% "
                        f"| suite={summary_row['suite_size']:<4} "
                        f"| {summary_row['runtime_sec']:.3f}s"
                    )

    return all_summary_rows, all_convergence_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Runner thực nghiệm sinh ca kiểm thử FSM (Q-GA & Baselines)."
    )
    parser.add_argument(
        "--system",
        default="login",
        help=(
            "Tên hệ thống (vd: login, TCP_Windows8_Client), đường dẫn JSON, danh sách phân tách "
            "dấu phẩy, hoặc 'official' / 'all' cho 4 benchmark Automata Wiki."
        ),
    )
    parser.add_argument(
        "--algo",
        default="all",
        help=(
            "Thuật toán cần chạy: random_walk, ga, qlearn, q_ga, q_ga_seed, q_ga_mut, "
            "danh sách dấu phẩy, hoặc 'all' (mặc định)."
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
        help="Dải/danh sách seeds (vd: '1-5' hoặc '1-30' hoặc '1,2,3').",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=3000,
        help="Ngân sách bước gọi env.step() tối đa (mặc định: 3000).",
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

    systems = expand_systems(args.system)
    algos = expand_algos(args.algo)

    run_experiments(
        systems=systems,
        algos=algos,
        seeds=seeds,
        budget=args.budget,
        max_steps_per_ep=args.max_steps_per_ep,
        log_interval=args.log_interval,
        convergence_csv=args.convergence_csv,
        summary_csv=args.summary_csv,
        append=args.append,
        filter_equivalent=not args.include_equivalent,
        verbose=not args.quiet,
    )
    if not args.quiet:
        print(f"Da xuat CSV:\n  - {args.convergence_csv}\n  - {args.summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
