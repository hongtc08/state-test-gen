"""[N4] Phân tích thống kê (30 seeds, Mann-Whitney U) & Vẽ 2 biểu đồ chuẩn IEEE.

Đọc trực tiếp dữ liệu từ `results/convergence.csv` và `results/summary.csv`:
1. Xuất bảng tổng hợp `mean ± std` ra `results/stats_summary.csv`.
2. Chạy kiểm định phi tham số Mann-Whitney U hai phía (alpha = 0.05) cho các cặp
   đối chiếu RQ1, RQ2 và RQ3, xuất ra `results/mannwhitney_results.csv`.
3. Vẽ 2 biểu đồ chuẩn IEEE (300 DPI, nhãn trục đầy đủ kèm đơn vị) vào `results/plots/`:
   - `convergence_curve.png` & `convergence_curve.svg`
   - `mutation_score_boxplot.png` & `mutation_score_boxplot.svg`

Ưu tiên dùng `scipy` + `matplotlib` khi đã cài đặt; tự động fallback sang bộ tính
và xuất đồ họa SVG + PNG (300 DPI) bằng thư viện chuẩn Python nếu thiếu gói ngoài.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ALGO_ORDER: tuple[str, ...] = (
    "random_walk",
    "ga",
    "ga_tuned",
    "qlearn",
    "q_ga_seed",
    "q_ga_mut",
    "q_ga_nocross",
    "q_ga",
    "q_ga_adap",
)

ALGO_LABELS: dict[str, str] = {
    "random_walk": "Random Walk",
    "ga": "Pure GA",
    "ga_tuned": "Pure GA (tuned)",
    "qlearn": "Q-Learning",
    "q_ga_seed": "Q-GA-Seed",
    "q_ga_mut": "Q-GA-Mut",
    "q_ga_nocross": "Q-GA (no cross)",
    "q_ga": "Q-GA",
    "q_ga_adap": "Q-GA-Adap",
}

ALGO_COLORS: dict[str, tuple[int, int, int]] = {
    "random_walk": (120, 120, 120),
    "ga": (31, 119, 180),
    "ga_tuned": (23, 190, 207),
    "qlearn": (255, 127, 14),
    "q_ga_seed": (44, 160, 44),
    "q_ga_mut": (148, 103, 189),
    "q_ga_nocross": (140, 86, 75),
    "q_ga": (214, 39, 40),
    "q_ga_adap": (227, 119, 194),
}

SUMMARY_METRICS: tuple[str, ...] = (
    "final_state_cov",
    "final_trans_cov",
    "final_pair_cov",
    "norm_auc_tc",
    "steps_to_max_cov",
    "suite_size",
    "compacted_suite_size",
    "mutation_score",
    "ms_structural",
    "ms_change_output",
    "deep_ms",
    "compacted_ms",
    "runtime_sec",
)

STAT_TEST_METRICS: tuple[str, ...] = (
    "final_trans_cov",
    "final_pair_cov",
    "norm_auc_tc",
    "mutation_score",
    "ms_change_output",
    "deep_ms",
    "suite_size",
    "compacted_suite_size",
    "compacted_ms",
    "steps_to_max_cov",
)

PAPER_TABLE_METRICS: frozenset[str] = frozenset(
    {
        "final_trans_cov",
        "final_pair_cov",
        "norm_auc_tc",
        "mutation_score",
        "deep_ms",
        "suite_size",
        "compacted_suite_size",
        "compacted_ms",
    }
)

LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {"steps_to_max_cov", "suite_size", "compacted_suite_size"}
)

STAT_COMPARISON_PAIRS: tuple[tuple[str, str], ...] = (
    ("q_ga", "random_walk"),
    ("q_ga", "ga"),
    ("q_ga", "ga_tuned"),
    ("q_ga", "qlearn"),
    ("q_ga", "q_ga_seed"),
    ("q_ga", "q_ga_mut"),
    ("q_ga", "q_ga_nocross"),
    ("q_ga_seed", "ga"),
    ("q_ga_mut", "ga"),
    ("q_ga_adap", "q_ga"),
    ("q_ga_adap", "random_walk"),
    ("q_ga_adap", "ga"),
    ("q_ga_adap", "ga_tuned"),
    ("q_ga_adap", "qlearn"),
)

# Font bitmap 5x7 tối giản cho fallback PNG chuẩn 300 DPI (chữ cái, số và ký hiệu phổ biến)
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    ":": (0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08),
    "g": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11),
    "n": (0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
}


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return float(mean_v), float(std_v)


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def mannwhitney_u_test(x: list[float], y: list[float]) -> tuple[float, float]:
    """Kiểm định Mann-Whitney U hai phía (ưu tiên `scipy.stats.mannwhitneyu`)."""
    if not x or not y:
        return 0.0, 1.0
    try:
        from scipy.stats import mannwhitneyu  # type: ignore[import-not-found]

        res = mannwhitneyu(x, y, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        pass

    n1, n2 = len(x), len(y)
    combined = [(val, 0) for val in x] + [(val, 1) for val in y]
    combined.sort(key=lambda pair: pair[0])

    ranks_x = 0.0
    tie_correction = 0.0
    i = 0
    total_n = n1 + n2
    while i < total_n:
        j = i + 1
        while j < total_n and combined[j][0] == combined[i][0]:
            j += 1
        tie_size = j - i
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if combined[k][1] == 0:
                ranks_x += avg_rank
        if tie_size > 1:
            tie_correction += tie_size**3 - tie_size
        i = j

    u1 = ranks_x - n1 * (n1 + 1) / 2.0
    mean_u = n1 * n2 / 2.0
    denom = total_n * (total_n - 1)
    var_term = (total_n + 1) - (tie_correction / denom if denom > 0 else 0.0)
    sd_u = math.sqrt(max(0.0, (n1 * n2 / 12.0) * var_term))
    if sd_u == 0.0:
        return float(u1), 1.0
    z = max(0.0, abs(u1 - mean_u) - 0.5) / sd_u
    p_value = math.erfc(z / math.sqrt(2.0))
    return float(u1), float(p_value)


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file CSV đầu vào: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _ordered_algos(algos: set[str] | list[str]) -> list[str]:
    present = set(algos)
    ordered = [a for a in ALGO_ORDER if a in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _compute_norm_auc_tc_map(
    conv_rows: list[dict[str, str]],
) -> dict[tuple[str, str, int], float]:
    """Tính diện tích dưới đường cong Transition Coverage chuẩn hóa (0..100) cho từng (system, algo, seed)."""
    grouped: dict[tuple[str, str, int], list[tuple[int, float]]] = {}
    for row in conv_rows:
        key = (row["system"], row["algo"], int(row["seed"]))
        grouped.setdefault(key, []).append((int(row["step"]), float(row["transition_coverage"])))

    auc_map: dict[tuple[str, str, int], float] = {}
    for key, pts in grouped.items():
        pts_sorted = sorted(pts, key=lambda item: item[0])
        if pts_sorted[0][0] > 0:
            pts_sorted = [(0, 0.0)] + pts_sorted
        max_step = pts_sorted[-1][0]
        if max_step <= 0:
            auc_map[key] = 0.0
            continue
        area = sum(
            0.5 * (pts_sorted[i][1] + pts_sorted[i - 1][1]) * (pts_sorted[i][0] - pts_sorted[i - 1][0])
            for i in range(1, len(pts_sorted))
        )
        auc_map[key] = area / float(max_step)
    return auc_map


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Hiệu chỉnh kiểm định bội Holm–Bonferroni (step-down) cho danh sách p-value thô."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(indexed):
        val = min(1.0, p_values[orig_idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _attach_norm_auc_tc(
    summary_rows: list[dict[str, str]],
    conv_rows: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    """Tạo bản sao nông của summary_rows và gắn `norm_auc_tc` nếu có convergence_rows."""
    if not conv_rows:
        return summary_rows
    auc_map = _compute_norm_auc_tc_map(conv_rows)
    enriched: list[dict[str, str]] = []
    for row in summary_rows:
        copy_row = dict(row)
        key = (row["system"], row["algo"], int(row["seed"]))
        if key in auc_map:
            copy_row["norm_auc_tc"] = repr(auc_map[key])
        enriched.append(copy_row)
    return enriched


def _extract_metric_floats(rows: list[dict[str, str]], metric: str) -> list[float] | None:
    """Trích xuất danh sách float cho `metric`; trả về `None` nếu thiếu cột hoặc có giá trị rỗng/NaN."""
    if not rows:
        return None
    vals: list[float] = []
    for r in rows:
        if metric not in r:
            return None
        raw = r[metric]
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        try:
            v = float(text)
        except ValueError:
            return None
        if math.isnan(v) or not math.isfinite(v):
            return None
        vals.append(v)
    return vals


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[indexed[j]] == values[indexed[i]]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k]] = avg_r
        i = j
    return ranks


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def _spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson_r(_average_ranks(xs), _average_ranks(ys))


def compute_ms_tc_correlations(
    stats_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Tính tương quan Pearson r và Spearman rho giữa `final_trans_cov` và các chỉ số MS."""
    ms_metrics = (
        "mutation_score",
        "ms_structural",
        "ms_change_output",
        "deep_ms",
        "compacted_ms",
    )
    results: list[dict[str, Any]] = []

    for ms_metric in ms_metrics:
        # 1. Across (system, algo) group means
        mean_tc_col = "final_trans_cov_mean"
        mean_ms_col = f"{ms_metric}_mean"
        g_tc: list[float] = []
        g_ms: list[float] = []
        for r in stats_rows:
            v_tc = r.get(mean_tc_col)
            v_ms = r.get(mean_ms_col)
            if v_tc in (None, "") or v_ms in (None, ""):
                continue
            g_tc.append(float(v_tc))
            g_ms.append(float(v_ms))
        if len(g_tc) >= 2:
            p_r = _pearson_r(g_tc, g_ms)
            s_rho = _spearman_rho(g_tc, g_ms)
            results.append(
                {
                    "scope": "group_means",
                    "metric": ms_metric,
                    "n": len(g_tc),
                    "pearson_r": round(p_r, 4) if p_r is not None else None,
                    "spearman_rho": round(s_rho, 4) if s_rho is not None else None,
                }
            )

        # 2. Across individual runs
        r_tc: list[float] = []
        r_ms: list[float] = []
        for r in summary_rows:
            raw_tc = str(r.get("final_trans_cov", "")).strip()
            raw_ms = str(r.get(ms_metric, "")).strip()
            if not raw_tc or not raw_ms:
                continue
            try:
                v_tc_f = float(raw_tc)
                v_ms_f = float(raw_ms)
            except ValueError:
                continue
            if not (math.isfinite(v_tc_f) and math.isfinite(v_ms_f)):
                continue
            r_tc.append(v_tc_f)
            r_ms.append(v_ms_f)
        if len(r_tc) >= 2:
            p_r = _pearson_r(r_tc, r_ms)
            s_rho = _spearman_rho(r_tc, r_ms)
            results.append(
                {
                    "scope": "per_run",
                    "metric": ms_metric,
                    "n": len(r_tc),
                    "pearson_r": round(p_r, 4) if p_r is not None else None,
                    "spearman_rho": round(s_rho, 4) if s_rho is not None else None,
                }
            )

    return results


def compute_summary_stats(
    summary_rows: list[dict[str, str]],
    conv_rows: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Tổng hợp `mean` và `std` qua các seeds cho từng `(system, algo)`."""
    work_rows = _attach_norm_auc_tc(summary_rows, conv_rows)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    systems_order: list[str] = []
    for row in work_rows:
        sys_name = row["system"]
        algo = row["algo"]
        if sys_name not in systems_order:
            systems_order.append(sys_name)
        grouped.setdefault((sys_name, algo), []).append(row)

    stats_rows: list[dict[str, Any]] = []
    for sys_name in systems_order:
        sys_algos = _ordered_algos([a for (s, a) in grouped if s == sys_name])
        for algo in sys_algos:
            rows = grouped[(sys_name, algo)]
            rec: dict[str, Any] = {
                "system": sys_name,
                "algo": algo,
                "n_seeds": len(rows),
            }
            for metric in SUMMARY_METRICS:
                vals = _extract_metric_floats(rows, metric)
                if vals is None:
                    continue
                mean_v, std_v = _mean_std(vals)
                rec[f"{metric}_mean"] = round(mean_v, 4 if metric == "runtime_sec" else 2)
                rec[f"{metric}_std"] = round(std_v, 4 if metric == "runtime_sec" else 2)
            stats_rows.append(rec)

    return stats_rows


def compute_mannwhitney_table(
    summary_rows: list[dict[str, str]],
    alpha: float = 0.05,
    conv_rows: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Tính bảng kiểm định Mann-Whitney U kèm hiệu chỉnh bội Holm–Bonferroni cho RQ1–RQ3."""
    work_rows = _attach_norm_auc_tc(summary_rows, conv_rows)
    by_sys_algo: dict[tuple[str, str], list[dict[str, str]]] = {}
    systems_order: list[str] = []
    for row in work_rows:
        sys_name = row["system"]
        if sys_name not in systems_order:
            systems_order.append(sys_name)
        by_sys_algo.setdefault((sys_name, row["algo"]), []).append(row)

    raw_records: list[dict[str, Any]] = []
    for sys_name in systems_order:
        for algo_a, algo_b in STAT_COMPARISON_PAIRS:
            rows_a = by_sys_algo.get((sys_name, algo_a))
            rows_b = by_sys_algo.get((sys_name, algo_b))
            if not rows_a or not rows_b:
                continue

            for metric in STAT_TEST_METRICS:
                vals_a = _extract_metric_floats(rows_a, metric)
                vals_b = _extract_metric_floats(rows_b, metric)
                if vals_a is None or vals_b is None:
                    continue
                mean_a, std_a = _mean_std(vals_a)
                mean_b, std_b = _mean_std(vals_b)
                u_stat, p_val = mannwhitney_u_test(vals_a, vals_b)
                a12 = u_stat / (len(vals_a) * len(vals_b))
                raw_records.append(
                    {
                        "system": sys_name,
                        "algo_a": algo_a,
                        "algo_b": algo_b,
                        "metric": metric,
                        "n_a": len(vals_a),
                        "n_b": len(vals_b),
                        "mean_a": mean_a,
                        "std_a": std_a,
                        "mean_b": mean_b,
                        "std_b": std_b,
                        "u_stat": u_stat,
                        "p_raw": p_val,
                        "a12": a12,
                    }
                )

    # Hiệu chỉnh Holm–Bonferroni toàn cục trên nhóm chỉ số báo cáo chính
    # (trên dữ liệu v1 giữ nguyên đúng m = 140), và tách riêng nhóm chỉ số phụ.
    paper_indices = [i for i, rec in enumerate(raw_records) if rec["metric"] in PAPER_TABLE_METRICS]
    legacy_indices = [i for i, rec in enumerate(raw_records) if rec["metric"] not in PAPER_TABLE_METRICS]

    p_holm_all = [1.0] * len(raw_records)
    holm_m_all = [0] * len(raw_records)
    for idx_group in (paper_indices, legacy_indices):
        if not idx_group:
            continue
        adj_vals = _holm_bonferroni([raw_records[i]["p_raw"] for i in idx_group])
        group_m = len(idx_group)
        for i, adj_p in zip(idx_group, adj_vals):
            p_holm_all[i] = adj_p
            holm_m_all[i] = group_m

    results: list[dict[str, Any]] = []
    for i, rec in enumerate(raw_records):
        metric = rec["metric"]
        mean_a = rec["mean_a"]
        mean_b = rec["mean_b"]
        a12 = rec["a12"]
        p_raw = rec["p_raw"]
        p_holm = p_holm_all[i]
        sig = p_holm < alpha
        if not sig:
            winner = "tie"
        elif metric in LOWER_IS_BETTER_METRICS:
            if a12 < 0.5 - 1e-12:
                winner = rec["algo_a"]
            elif a12 > 0.5 + 1e-12:
                winner = rec["algo_b"]
            elif mean_a < mean_b:
                winner = rec["algo_a"]
            elif mean_a > mean_b:
                winner = rec["algo_b"]
            else:
                winner = "tie"
        else:
            if a12 > 0.5 + 1e-12:
                winner = rec["algo_a"]
            elif a12 < 0.5 - 1e-12:
                winner = rec["algo_b"]
            elif mean_a > mean_b:
                winner = rec["algo_a"]
            elif mean_a < mean_b:
                winner = rec["algo_b"]
            else:
                winner = "tie"

        results.append(
            {
                "system": rec["system"],
                "algo_a": rec["algo_a"],
                "algo_b": rec["algo_b"],
                "metric": metric,
                "n_a": rec["n_a"],
                "n_b": rec["n_b"],
                "mean_a": round(mean_a, 2),
                "std_a": round(rec["std_a"], 2),
                "mean_b": round(mean_b, 2),
                "std_b": round(rec["std_b"], 2),
                "diff_mean": round(mean_a - mean_b, 2),
                "u_stat": round(rec["u_stat"], 2),
                "p_value": round(p_raw, 6),
                "p_holm": round(p_holm, 6),
                "holm_m": holm_m_all[i],
                "a12": round(a12, 4),
                "significant": str(sig),
                "winner": winner,
            }
        )
    return results


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                headers.append(k)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, restval="")
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_convergence(
    conv_rows: list[dict[str, str]],
) -> tuple[list[str], dict[tuple[str, str], list[tuple[int, float, float, float, float]]]]:
    """Tổng hợp đường trung bình và độ lệch chuẩn theo `(system, algo, step)`."""
    systems_order: list[str] = []
    bucket: dict[tuple[str, str, int], list[tuple[float, float]]] = {}
    for row in conv_rows:
        sys_name = row["system"]
        if sys_name not in systems_order:
            systems_order.append(sys_name)
        key = (sys_name, row["algo"], int(row["step"]))
        bucket.setdefault(key, []).append(
            (float(row["transition_coverage"]), float(row["transition_pair_coverage"]))
        )

    series: dict[tuple[str, str], list[tuple[int, float, float, float, float]]] = {}
    for (sys_name, algo, step), pairs in sorted(bucket.items()):
        t_vals = [p[0] for p in pairs]
        p_vals = [p[1] for p in pairs]
        t_mean, t_std = _mean_std(t_vals)
        p_mean, p_std = _mean_std(p_vals)
        series.setdefault((sys_name, algo), []).append(
            (step, t_mean, t_std, p_mean, p_std)
        )
    return systems_order, series


# ---------------------------------------------------------------------------
# Bộ vẽ fallback thuần Python (SVG vector + PNG raster 300 DPI không cần thư viện ngoài)
# ---------------------------------------------------------------------------
class _RasterCanvas:
    """Canvas RGB đơn giản hỗ trợ xuất PNG kèm chunk pHYs chuẩn 300 DPI."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.buf = bytearray([255] * (width * height * 3))

    def _blend_pixel(self, x: int, y: int, color: tuple[int, int, int], alpha: float = 1.0) -> None:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return
        idx = (y * self.width + x) * 3
        if alpha >= 0.999:
            self.buf[idx] = color[0]
            self.buf[idx + 1] = color[1]
            self.buf[idx + 2] = color[2]
        else:
            inv = 1.0 - alpha
            self.buf[idx] = int(self.buf[idx] * inv + color[0] * alpha)
            self.buf[idx + 1] = int(self.buf[idx + 1] * inv + color[1] * alpha)
            self.buf[idx + 2] = int(self.buf[idx + 2] * inv + color[2] * alpha)

    def fill_rect(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
        alpha: float = 1.0,
    ) -> None:
        xa, xb = max(0, min(x0, x1)), min(self.width - 1, max(x0, x1))
        ya, yb = max(0, min(y0, y1)), min(self.height - 1, max(y0, y1))
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                self._blend_pixel(x, y, color, alpha)

    def draw_rect(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        self.draw_line(x0, y0, x1, y0, color, thickness)
        self.draw_line(x1, y0, x1, y1, color, thickness)
        self.draw_line(x1, y1, x0, y1, color, thickness)
        self.draw_line(x0, y1, x0, y0, color, thickness)

    def draw_line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        ix0, iy0, ix1, iy1 = round(x0), round(y0), round(x1), round(y1)
        dx = abs(ix1 - ix0)
        dy = abs(iy1 - iy0)
        sx = 1 if ix0 < ix1 else -1
        sy = 1 if iy0 < iy1 else -1
        err = dx - dy
        r = max(0, thickness // 2)
        while True:
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    self._blend_pixel(ix0 + ox, iy0 + oy, color)
            if ix0 == ix1 and iy0 == iy1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                ix0 += sx
            if e2 < dx:
                err += dx
                iy0 += sy

    def fill_band(
        self,
        xs: list[float],
        y_tops: list[float],
        y_bots: list[float],
        color: tuple[int, int, int],
        alpha: float = 0.16,
    ) -> None:
        if len(xs) < 2:
            return
        for i in range(len(xs) - 1):
            x_start = max(0, min(round(xs[i]), round(xs[i + 1])))
            x_end = min(self.width - 1, max(round(xs[i]), round(xs[i + 1])))
            span = max(1, x_end - x_start)
            for x in range(x_start, x_end + 1):
                t = (x - x_start) / span
                yt = y_tops[i] * (1.0 - t) + y_tops[i + 1] * t
                yb = y_bots[i] * (1.0 - t) + y_bots[i + 1] * t
                ya, yb_i = max(0, round(min(yt, yb))), min(self.height - 1, round(max(yt, yb)))
                for y in range(ya, yb_i + 1):
                    self._blend_pixel(x, y, color, alpha)

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        color: tuple[int, int, int] = (20, 20, 20),
        scale: int = 2,
        anchor: str = "tl",
        vertical: bool = False,
    ) -> None:
        char_w = 6 * scale
        char_h = 7 * scale
        total_w = max(0, len(text) * char_w - scale)
        if vertical:
            # Vẽ chữ xoay 90 độ ngược chiều kim đồng hồ quanh tâm (x, y)
            ox = round(x - char_h / 2)
            oy = round(y + total_w / 2)
            for idx, ch in enumerate(text):
                glyph = _FONT_5X7.get(ch, _FONT_5X7.get(ch.upper(), _FONT_5X7[" "]))
                base_y = oy - idx * char_w
                for row_i, bits in enumerate(glyph):
                    for col_i in range(5):
                        if (bits >> (4 - col_i)) & 1:
                            px = ox + row_i * scale
                            py = base_y - col_i * scale
                            self.fill_rect(px, py, px + scale - 1, py + scale - 1, color)
            return

        if anchor == "tc":
            ox = round(x - total_w / 2)
            oy = round(y)
        elif anchor == "tr":
            ox = round(x - total_w)
            oy = round(y)
        elif anchor == "mr":
            ox = round(x - total_w)
            oy = round(y - char_h / 2)
        elif anchor == "ml":
            ox = round(x)
            oy = round(y - char_h / 2)
        else:
            ox = round(x)
            oy = round(y)

        for idx, ch in enumerate(text):
            glyph = _FONT_5X7.get(ch, _FONT_5X7.get(ch.upper(), _FONT_5X7[" "]))
            bx = ox + idx * char_w
            for row_i, bits in enumerate(glyph):
                for col_i in range(5):
                    if (bits >> (4 - col_i)) & 1:
                        px = bx + col_i * scale
                        py = oy + row_i * scale
                        self.fill_rect(px, py, px + scale - 1, py + scale - 1, color)

    def save_png(self, path: Path, dpi: int = 300) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        stride = self.width * 3
        raw = bytearray((stride + 1) * self.height)
        for y in range(self.height):
            dst = y * (stride + 1)
            src = y * stride
            raw[dst] = 0  # Filter type None
            raw[dst + 1 : dst + 1 + stride] = self.buf[src : src + stride]

        def chunk(tag: bytes, data: bytes) -> bytes:
            body = tag + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        ppm = round(dpi / 0.0254)
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        phys = struct.pack(">IIB", ppm, ppm, 1)
        idat = zlib.compress(bytes(raw), level=6)
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"pHYs", phys)
            + chunk(b"IDAT", idat)
            + chunk(b"IEND", b"")
        )
        path.write_bytes(png_bytes)


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _render_convergence_fallback(
    systems: list[str],
    series: dict[tuple[str, str], list[tuple[int, float, float, float, float]]],
    png_path: Path,
    svg_path: Path,
) -> None:
    n_cols = max(1, len(systems))
    panel_w = 560
    panel_h = 340
    margin_l, margin_r, margin_t, margin_b = 110, 40, 85, 95
    gap_x, gap_y = 65, 65
    width = margin_l + n_cols * panel_w + (n_cols - 1) * gap_x + margin_r
    height = margin_t + 2 * panel_h + gap_y + margin_b

    canvas = _RasterCanvas(width, height)
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;'
        f'font-family:Times New Roman,serif;">'
    ]

    all_algos = _ordered_algos([a for (_, a) in series])
    row_specs = [
        ("Transition Coverage (%)", 1, 2),
        ("Transition-Pair Coverage (%)", 3, 4),
    ]

    # Tính trước tọa độ legend có tự động xuống dòng để không bị tràn lề phải khi ít cột
    legend_entries: list[tuple[int, int, str, tuple[int, int, int], str]] = []
    leg_x = margin_l
    leg_y = 24
    max_leg_x = width - margin_r
    for algo in all_algos:
        col = ALGO_COLORS.get(algo, (50, 50, 50))
        hex_c = f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}"
        label = ALGO_LABELS.get(algo, algo)
        item_w = 36 + len(label) * 12 + 22
        if leg_x > margin_l and leg_x + item_w > max_leg_x:
            leg_x = margin_l
            leg_y += 28
        legend_entries.append((leg_x, leg_y, label, col, hex_c))
        leg_x += item_w

    if legend_entries:
        margin_t = max(margin_t, legend_entries[-1][1] + 55)
        height = margin_t + 2 * panel_h + gap_y + margin_b
        canvas = _RasterCanvas(width, height)
        svg[0] = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" style="background:#ffffff;'
            f'font-family:Times New Roman,serif;">'
        )

    for lx, ly, label, col, hex_c in legend_entries:
        canvas.draw_line(lx, ly, lx + 28, ly, col, thickness=3)
        canvas.draw_text(lx + 36, ly, label, color=(25, 25, 25), scale=2, anchor="ml")
        svg.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 28}" y2="{ly}" '
            f'stroke="{hex_c}" stroke-width="2.5"/>'
        )
        svg.append(
            f'<text x="{lx + 35}" y="{ly + 5}" font-size="14" fill="#191919">'
            f"{_xml_escape(label)}</text>"
        )

    for col_idx, sys_name in enumerate(systems):
        px = margin_l + col_idx * (panel_w + gap_x)
        max_step = max(
            (pt[0] for (s, _), pts in series.items() if s == sys_name for pt in pts),
            default=3000,
        )
        max_step = max(1, max_step)

        for row_idx, (y_label, mean_i, std_i) in enumerate(row_specs):
            py = margin_t + row_idx * (panel_h + gap_y)
            if row_idx == 0:
                canvas.draw_text(px + panel_w / 2, py - 24, sys_name, scale=2, anchor="tc")
                svg.append(
                    f'<text x="{px + panel_w / 2}" y="{py - 12}" text-anchor="middle" '
                    f'font-size="16" font-weight="bold">{_xml_escape(sys_name)}</text>'
                )

            # Lưới ngang 0..100%
            for pct in (0, 25, 50, 75, 100):
                gy = py + panel_h - (pct / 100.0) * panel_h
                canvas.draw_line(px, gy, px + panel_w, gy, (228, 228, 228), 1)
                svg.append(
                    f'<line x1="{px}" y1="{gy:.1f}" x2="{px + panel_w}" y2="{gy:.1f}" '
                    f'stroke="#e4e4e4" stroke-width="1"/>'
                )
                if col_idx == 0:
                    canvas.draw_text(px - 10, gy, f"{pct}", color=(40, 40, 40), scale=2, anchor="mr")
                    svg.append(
                        f'<text x="{px - 8}" y="{gy + 5:.1f}" text-anchor="end" '
                        f'font-size="13">{pct}</text>'
                    )

            # Lưới dọc 5 mốc bước
            for k in range(5):
                step_v = round(max_step * k / 4)
                gx = px + (step_v / max_step) * panel_w
                canvas.draw_line(gx, py, gx, py + panel_h, (235, 235, 235), 1)
                svg.append(
                    f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + panel_h}" '
                    f'stroke="#ebebeb" stroke-width="1"/>'
                )
                if row_idx == 1:
                    canvas.draw_text(gx, py + panel_h + 10, str(step_v), scale=2, anchor="tc")
                    svg.append(
                        f'<text x="{gx:.1f}" y="{py + panel_h + 20}" text-anchor="middle" '
                        f'font-size="13">{step_v}</text>'
                    )

            if col_idx == 0:
                canvas.draw_text(px - 68, py + panel_h / 2, y_label, scale=2, vertical=True)
                svg.append(
                    f'<text x="{px - 52}" y="{py + panel_h / 2}" text-anchor="middle" '
                    f'font-size="14" transform="rotate(-90 {px - 52} {py + panel_h / 2})">'
                    f"{_xml_escape(y_label)}</text>"
                )
            if row_idx == 1:
                canvas.draw_text(px + panel_w / 2, py + panel_h + 38, "Step Budget (steps)", scale=2, anchor="tc")
                svg.append(
                    f'<text x="{px + panel_w / 2}" y="{py + panel_h + 44}" text-anchor="middle" '
                    f'font-size="14">Step Budget (steps)</text>'
                )

            # Vẽ dải +/- std và đường trung bình từng thuật toán
            for algo in all_algos:
                pts = series.get((sys_name, algo))
                if not pts:
                    continue
                col = ALGO_COLORS.get(algo, (40, 40, 40))
                hex_c = f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}"
                xs = [px + (pt[0] / max_step) * panel_w for pt in pts]
                ys = [py + panel_h - (max(0.0, min(100.0, pt[mean_i])) / 100.0) * panel_h for pt in pts]
                y_hi = [
                    py + panel_h - (max(0.0, min(100.0, pt[mean_i] + pt[std_i])) / 100.0) * panel_h
                    for pt in pts
                ]
                y_lo = [
                    py + panel_h - (max(0.0, min(100.0, pt[mean_i] - pt[std_i])) / 100.0) * panel_h
                    for pt in pts
                ]
                canvas.fill_band(xs, y_hi, y_lo, col, alpha=0.14)
                poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, y_hi)) + " " + " ".join(
                    f"{x:.1f},{y:.1f}" for x, y in zip(reversed(xs), reversed(y_lo))
                )
                svg.append(f'<polygon points="{poly_pts}" fill="{hex_c}" fill-opacity="0.15"/>')

                for i in range(len(xs) - 1):
                    canvas.draw_line(xs[i], ys[i], xs[i + 1], ys[i + 1], col, thickness=3)
                line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
                svg.append(
                    f'<polyline points="{line_pts}" fill="none" stroke="{hex_c}" stroke-width="2.2"/>'
                )

            canvas.draw_rect(px, py, px + panel_w, py + panel_h, (40, 40, 40), thickness=2)
            svg.append(
                f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" '
                f'fill="none" stroke="#282828" stroke-width="1.5"/>'
            )

    svg.append("</svg>")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    canvas.save_png(png_path, dpi=300)


def _render_boxplot_fallback(
    systems: list[str],
    summary_rows: list[dict[str, str]],
    png_path: Path,
    svg_path: Path,
) -> None:
    grouped: dict[tuple[str, str], list[float]] = {}
    algos_set: set[str] = set()
    for row in summary_rows:
        algos_set.add(row["algo"])
        grouped.setdefault((row["system"], row["algo"]), []).append(float(row["mutation_score"]))

    algos = _ordered_algos(algos_set)
    n_cols = max(1, len(systems))
    panel_w = max(560, 110 * max(1, len(algos)) + 80)
    panel_h = 440
    margin_l, margin_r, margin_t, margin_b = 110, 40, 75, 115
    gap_x = 65
    width = margin_l + n_cols * panel_w + (n_cols - 1) * gap_x + margin_r
    height = margin_t + panel_h + margin_b

    canvas = _RasterCanvas(width, height)
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;'
        f'font-family:Times New Roman,serif;">'
    ]

    for col_idx, sys_name in enumerate(systems):
        px = margin_l + col_idx * (panel_w + gap_x)
        py = margin_t
        canvas.draw_text(px + panel_w / 2, py - 26, sys_name, scale=2, anchor="tc")
        svg.append(
            f'<text x="{px + panel_w / 2}" y="{py - 14}" text-anchor="middle" '
            f'font-size="16" font-weight="bold">{_xml_escape(sys_name)}</text>'
        )

        for pct in (0, 20, 40, 60, 80, 100):
            gy = py + panel_h - (pct / 100.0) * panel_h
            canvas.draw_line(px, gy, px + panel_w, gy, (228, 228, 228), 1)
            svg.append(
                f'<line x1="{px}" y1="{gy:.1f}" x2="{px + panel_w}" y2="{gy:.1f}" '
                f'stroke="#e4e4e4" stroke-width="1"/>'
            )
            if col_idx == 0:
                canvas.draw_text(px - 10, gy, f"{pct}", color=(40, 40, 40), scale=2, anchor="mr")
                svg.append(
                    f'<text x="{px - 8}" y="{gy + 5:.1f}" text-anchor="end" '
                    f'font-size="13">{pct}</text>'
                )

        if col_idx == 0:
            canvas.draw_text(px - 68, py + panel_h / 2, "Mutation Score (%)", scale=2, vertical=True)
            svg.append(
                f'<text x="{px - 52}" y="{py + panel_h / 2}" text-anchor="middle" '
                f'font-size="14" transform="rotate(-90 {px - 52} {py + panel_h / 2})">'
                f"Mutation Score (%)</text>"
            )

        slot_w = panel_w / max(1, len(algos))
        box_half = min(28.0, slot_w * 0.28)
        for a_idx, algo in enumerate(algos):
            cx = px + (a_idx + 0.5) * slot_w
            label = ALGO_LABELS.get(algo, algo)
            canvas.draw_text(cx, py + panel_h + 14, label, scale=2, anchor="tc")
            svg.append(
                f'<text x="{cx:.1f}" y="{py + panel_h + 24}" text-anchor="middle" '
                f'font-size="13">{_xml_escape(label)}</text>'
            )

            vals = sorted(grouped.get((sys_name, algo), []))
            if not vals:
                continue
            q1 = _quantile(vals, 0.25)
            med = _quantile(vals, 0.50)
            q3 = _quantile(vals, 0.75)
            iqr = q3 - q1
            lo_w = min([v for v in vals if v >= q1 - 1.5 * iqr], default=vals[0])
            hi_w = max([v for v in vals if v <= q3 + 1.5 * iqr], default=vals[-1])

            y_q1 = py + panel_h - (q1 / 100.0) * panel_h
            y_med = py + panel_h - (med / 100.0) * panel_h
            y_q3 = py + panel_h - (q3 / 100.0) * panel_h
            y_lo = py + panel_h - (lo_w / 100.0) * panel_h
            y_hi = py + panel_h - (hi_w / 100.0) * panel_h

            col = ALGO_COLORS.get(algo, (40, 40, 40))
            hex_c = f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}"

            # Whiskers
            canvas.draw_line(cx, y_hi, cx, y_q3, (40, 40, 40), 2)
            canvas.draw_line(cx, y_q1, cx, y_lo, (40, 40, 40), 2)
            canvas.draw_line(cx - box_half * 0.5, y_hi, cx + box_half * 0.5, y_hi, (40, 40, 40), 2)
            canvas.draw_line(cx - box_half * 0.5, y_lo, cx + box_half * 0.5, y_lo, (40, 40, 40), 2)
            svg.append(
                f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_q3:.1f}" stroke="#282828" stroke-width="1.5"/>'
            )
            svg.append(
                f'<line x1="{cx:.1f}" y1="{y_q1:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#282828" stroke-width="1.5"/>'
            )
            svg.append(
                f'<line x1="{cx - box_half * 0.5:.1f}" y1="{y_hi:.1f}" x2="{cx + box_half * 0.5:.1f}" y2="{y_hi:.1f}" stroke="#282828" stroke-width="1.5"/>'
            )
            svg.append(
                f'<line x1="{cx - box_half * 0.5:.1f}" y1="{y_lo:.1f}" x2="{cx + box_half * 0.5:.1f}" y2="{y_lo:.1f}" stroke="#282828" stroke-width="1.5"/>'
            )

            # Box (Q1..Q3) & Median
            canvas.fill_rect(
                round(cx - box_half),
                round(y_q3),
                round(cx + box_half),
                round(y_q1),
                col,
                alpha=0.35,
            )
            canvas.draw_rect(
                round(cx - box_half),
                round(y_q3),
                round(cx + box_half),
                round(y_q1),
                col,
                thickness=2,
            )
            canvas.draw_line(cx - box_half, y_med, cx + box_half, y_med, (20, 20, 20), thickness=3)

            box_h = max(1.0, y_q1 - y_q3)
            svg.append(
                f'<rect x="{cx - box_half:.1f}" y="{y_q3:.1f}" width="{2 * box_half:.1f}" '
                f'height="{box_h:.1f}" fill="{hex_c}" fill-opacity="0.35" stroke="{hex_c}" stroke-width="1.6"/>'
            )
            svg.append(
                f'<line x1="{cx - box_half:.1f}" y1="{y_med:.1f}" x2="{cx + box_half:.1f}" '
                f'y2="{y_med:.1f}" stroke="#111111" stroke-width="2.4"/>'
            )

            # Outliers (fliers beyond 1.5 * IQR whiskers)
            for out_v in vals:
                if out_v < lo_w or out_v > hi_w:
                    y_out = py + panel_h - (out_v / 100.0) * panel_h
                    canvas.fill_rect(
                        round(cx) - 2,
                        round(y_out) - 2,
                        round(cx) + 2,
                        round(y_out) + 2,
                        col,
                    )
                    svg.append(
                        f'<circle cx="{cx:.1f}" cy="{y_out:.1f}" r="2.8" '
                        f'fill="none" stroke="{hex_c}" stroke-width="1.3"/>'
                    )

        canvas.draw_text(px + panel_w / 2, py + panel_h + 52, "Test Generation Algorithm", scale=2, anchor="tc")
        svg.append(
            f'<text x="{px + panel_w / 2}" y="{py + panel_h + 58}" text-anchor="middle" '
            f'font-size="14">Test Generation Algorithm</text>'
        )
        canvas.draw_rect(px, py, px + panel_w, py + panel_h, (40, 40, 40), thickness=2)
        svg.append(
            f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" '
            f'fill="none" stroke="#282828" stroke-width="1.5"/>'
        )

    svg.append("</svg>")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    canvas.save_png(png_path, dpi=300)


def generate_plots(
    conv_rows: list[dict[str, str]],
    summary_rows: list[dict[str, str]],
    plots_dir: Path,
) -> dict[str, Path]:
    """Vẽ 2 biểu đồ chuẩn IEEE (300 DPI) bằng `matplotlib` hoặc fallback stdlib."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    systems, series = _aggregate_convergence(conv_rows)
    if not systems:
        systems = list(dict.fromkeys(r["system"] for r in summary_rows))

    conv_png = plots_dir / "convergence_curve.png"
    conv_svg = plots_dir / "convergence_curve.svg"
    box_png = plots_dir / "mutation_score_boxplot.png"
    box_svg = plots_dir / "mutation_score_boxplot.svg"

    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "DejaVu Serif"],
                "font.size": 7.5 if len(systems) > 4 else 8,
            }
        )

        # Nhãn ngắn gọn cho tiêu đề subplot (khi có > 4 hệ thống)
        short_sys_names: dict[str, str] = {
            "TCP_Windows8_Client": "TCP_Win8 (B=3k)",
            "GnuTLS_3.3.8_client_full": "GnuTLS (B=3k)",
            "ActiveMQ__two_client_will_retain": "ActiveMQ (B=3k)",
            "Dropbear-v2020.81": "Dropbear (B=3k)",
            "OpenSSH-8.8p1": "OpenSSH-8.8p1 (B=10k)",
            "TCP_Linux_Server": "TCP_Linux_Server (B=10k)",
            "BitVise2": "BitVise2 (B=10k)",
        }
        algo_linestyles: dict[str, str] = {
            "random_walk": "-",
            "ga": "-",
            "ga_tuned": "-.",
            "qlearn": "-",
            "q_ga_seed": "--",
            "q_ga_mut": ":",
            "q_ga_nocross": "-.",
            "q_ga": "-",
            "q_ga_adap": "-",
        }
        algo_short_codes: dict[str, str] = {
            "random_walk": "RW",
            "ga": "GA",
            "ga_tuned": "GA*",
            "qlearn": "QL",
            "q_ga_seed": "Seed",
            "q_ga_mut": "Mut",
            "q_ga_nocross": "NoC",
            "q_ga": "QGA",
            "q_ga_adap": "Adap",
        }

        all_algos = _ordered_algos([a for (_, a) in series])
        if len(systems) > 4:
            # 1. Convergence Curve — IEEE double-column 4+3 layout
            from matplotlib.gridspec import GridSpec  # type: ignore[import-not-found]
            from matplotlib.patches import Patch  # type: ignore[import-not-found]

            n_cols_grid = 4
            fig = plt.figure(figsize=(7.16, 6.2))
            gs = GridSpec(
                4,
                n_cols_grid,
                figure=fig,
                height_ratios=[1.0, 1.0, 1.0, 1.0],
                hspace=0.42,
                wspace=0.14,
                left=0.075,
                right=0.985,
                top=0.955,
                bottom=0.075,
            )
            legend_map: dict[str, Any] = {}
            metric_rows = [("TC (%)", 1, 2), ("TPC (%)", 3, 4)]

            for s_idx, sys_name in enumerate(systems):
                block_row = 0 if s_idx < 4 else 2
                col_idx = s_idx if s_idx < 4 else (s_idx - 4)
                max_step_sys = max(
                    (pt[0] for (s, _), pts in series.items() if s == sys_name for pt in pts),
                    default=3000,
                )
                title_txt = short_sys_names.get(sys_name, sys_name)
                for m_idx, (y_lbl, mean_i, std_i) in enumerate(metric_rows):
                    ax = fig.add_subplot(gs[block_row + m_idx, col_idx])
                    for algo in all_algos:
                        pts = series.get((sys_name, algo))
                        if not pts:
                            continue
                        xs = [p[0] for p in pts]
                        ys = [p[mean_i] for p in pts]
                        lo = [max(0.0, p[mean_i] - p[std_i]) for p in pts]
                        hi = [min(100.0, p[mean_i] + p[std_i]) for p in pts]
                        col = tuple(c / 255.0 for c in ALGO_COLORS.get(algo, (50, 50, 50)))
                        ls = algo_linestyles.get(algo, "-")
                        lw = 1.45 if algo in ("q_ga", "q_ga_adap", "qlearn") else 1.05
                        (line,) = ax.plot(xs, ys, color=col, linewidth=lw, linestyle=ls)
                        if algo not in legend_map:
                            legend_map[algo] = line
                        ax.fill_between(xs, lo, hi, color=col, alpha=0.10, linewidth=0)
                    if m_idx == 0:
                        ax.set_title(title_txt, fontsize=7.5, fontweight="bold", pad=3)
                    ax.set_ylim(0, 102)
                    ax.set_yticks([0, 25, 50, 75, 100])
                    ax.set_xlim(0, max_step_sys)
                    if max_step_sys == 3000:
                        ax.set_xticks([0, 1000, 2000, 3000])
                        ax.set_xticklabels(["0", "1k", "2k", "3k"], fontsize=6.5)
                    elif max_step_sys == 10000:
                        ax.set_xticks([0, 2500, 5000, 7500, 10000])
                        ax.set_xticklabels(["0", "2.5k", "5k", "7.5k", "10k"], fontsize=6.5)
                    else:
                        ax.tick_params(axis="x", labelsize=6.5)
                    if col_idx == 0:
                        ax.set_ylabel(y_lbl, fontsize=7.5)
                        ax.tick_params(axis="y", labelsize=6.5)
                    else:
                        ax.set_yticklabels([])
                    if m_idx == 0:
                        ax.set_xticklabels([])
                    else:
                        ax.set_xlabel("Step Budget", fontsize=7.0, labelpad=2)
                    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

            # Dedicated legend panel at bottom-right (rows 2-3, col 3)
            leg_ax = fig.add_subplot(gs[2:4, 3])
            leg_ax.axis("off")
            handles = [legend_map[a] for a in all_algos if a in legend_map]
            labels = [ALGO_LABELS.get(a, a) for a in all_algos if a in legend_map]
            if handles:
                leg_ax.legend(
                    handles,
                    labels,
                    loc="center left",
                    bbox_to_anchor=(0.02, 0.56),
                    frameon=True,
                    facecolor="#f9f9f9",
                    edgecolor="#cccccc",
                    fontsize=7.0,
                    title="Algorithms",
                    title_fontsize=7.5,
                    labelspacing=0.42,
                    handlelength=2.2,
                )
            leg_ax.text(
                0.04,
                0.09,
                "Top: B = 3,000 steps\nBottom: B = 10,000 steps\nShading: ±1 std (n = 30)",
                fontsize=6.5,
                color="#444444",
                va="bottom",
                ha="left",
                transform=leg_ax.transAxes,
                linespacing=1.35,
            )
            fig.savefig(conv_png, dpi=300)
            fig.savefig(conv_svg)
            plt.close(fig)

            # 2. Mutation Score Boxplot — IEEE double-column 4+3 layout
            grouped: dict[tuple[str, str], list[float]] = {}
            algos_set: set[str] = set()
            for row in summary_rows:
                algos_set.add(row["algo"])
                grouped.setdefault((row["system"], row["algo"]), []).append(
                    float(row["mutation_score"])
                )
            algos = _ordered_algos(algos_set)

            fig2 = plt.figure(figsize=(7.16, 4.15))
            gs2 = GridSpec(
                2,
                n_cols_grid,
                figure=fig2,
                hspace=0.38,
                wspace=0.14,
                left=0.075,
                right=0.985,
                top=0.93,
                bottom=0.10,
            )
            for s_idx, sys_name in enumerate(systems):
                r_idx = 0 if s_idx < 4 else 1
                c_idx = s_idx if s_idx < 4 else (s_idx - 4)
                ax = fig2.add_subplot(gs2[r_idx, c_idx])
                data = [grouped.get((sys_name, a), [0.0]) for a in algos]
                bp = ax.boxplot(
                    data,
                    patch_artist=True,
                    widths=0.62,
                    flierprops={"marker": "o", "markersize": 2.2, "markeredgewidth": 0.6},
                    medianprops={"color": "#111111", "linewidth": 1.1},
                    whiskerprops={"linewidth": 0.8},
                    capprops={"linewidth": 0.8},
                )
                ax.set_xticks(range(1, len(algos) + 1))
                ax.set_xticklabels(
                    [algo_short_codes.get(a, a) for a in algos],
                    rotation=35,
                    ha="right",
                    fontsize=6.3,
                )
                for patch, algo in zip(bp["boxes"], algos):
                    col = tuple(c / 255.0 for c in ALGO_COLORS.get(algo, (50, 50, 50)))
                    patch.set_facecolor((*col, 0.40))
                    patch.set_edgecolor(col)
                    patch.set_linewidth(0.85)
                ax.set_title(short_sys_names.get(sys_name, sys_name), fontsize=7.5, fontweight="bold", pad=3)
                ax.set_ylim(0, 105)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                if c_idx == 0:
                    ax.set_ylabel("Mutation Score (%)", fontsize=7.5)
                    ax.tick_params(axis="y", labelsize=6.5)
                else:
                    ax.set_yticklabels([])
                ax.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.45)

            leg_ax2 = fig2.add_subplot(gs2[1, 3])
            leg_ax2.axis("off")
            patches = [
                Patch(
                    facecolor=(*(c / 255.0 for c in ALGO_COLORS.get(a, (50, 50, 50))), 0.40),
                    edgecolor=tuple(c / 255.0 for c in ALGO_COLORS.get(a, (50, 50, 50))),
                    linewidth=0.85,
                    label=f"{algo_short_codes.get(a, a)}: {ALGO_LABELS.get(a, a)}",
                )
                for a in algos
            ]
            leg_ax2.legend(
                handles=patches,
                loc="center left",
                bbox_to_anchor=(0.0, 0.52),
                frameon=True,
                facecolor="#f9f9f9",
                edgecolor="#cccccc",
                fontsize=6.6,
                title="Algorithm Key",
                title_fontsize=7.3,
                labelspacing=0.38,
                handlelength=1.4,
            )
            fig2.savefig(box_png, dpi=300)
            fig2.savefig(box_svg)
            plt.close(fig2)
        else:
            # 1. Convergence Curve (2 hàng: Transition Coverage & Transition-Pair Coverage)
            n_cols = max(1, len(systems))
            fig, axes = plt.subplots(2, n_cols, figsize=(3.4 * n_cols, 4.6), squeeze=False, sharey=True)
            legend_map = {}
            for c_idx, sys_name in enumerate(systems):
                for r_idx, (y_lbl, mean_i, std_i) in enumerate(
                    [("Transition Coverage (%)", 1, 2), ("Transition-Pair Coverage (%)", 3, 4)]
                ):
                    ax = axes[r_idx][c_idx]
                    for algo in all_algos:
                        pts = series.get((sys_name, algo))
                        if not pts:
                            continue
                        xs = [p[0] for p in pts]
                        ys = [p[mean_i] for p in pts]
                        lo = [max(0.0, p[mean_i] - p[std_i]) for p in pts]
                        hi = [min(100.0, p[mean_i] + p[std_i]) for p in pts]
                        col = tuple(c / 255.0 for c in ALGO_COLORS.get(algo, (50, 50, 50)))
                        (line,) = ax.plot(xs, ys, color=col, linewidth=1.5)
                        if algo not in legend_map:
                            legend_map[algo] = line
                        ax.fill_between(xs, lo, hi, color=col, alpha=0.15)
                    if r_idx == 0:
                        ax.set_title(sys_name, fontsize=9, fontweight="bold")
                    if c_idx == 0:
                        ax.set_ylabel(y_lbl, fontsize=8)
                    if r_idx == 1:
                        ax.set_xlabel("Step Budget (steps)", fontsize=8)
                    ax.set_ylim(0, 102)
                    ax.grid(True, linestyle="--", alpha=0.4)

            handles = [legend_map[a] for a in all_algos if a in legend_map]
            labels = [ALGO_LABELS.get(a, a) for a in all_algos if a in legend_map]
            if handles:
                ncol = min(len(handles), 3 if n_cols == 1 else 6)
                fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, fontsize=8)
                top_rect = 0.88 if len(handles) > ncol else 0.92
            else:
                top_rect = 0.96
            fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))
            fig.savefig(conv_png, dpi=300)
            fig.savefig(conv_svg)
            plt.close(fig)

            # 2. Mutation Score Boxplot
            grouped = {}
            algos_set = set()
            for row in summary_rows:
                algos_set.add(row["algo"])
                grouped.setdefault((row["system"], row["algo"]), []).append(float(row["mutation_score"]))
            algos = _ordered_algos(algos_set)

            fig2, axes2 = plt.subplots(1, n_cols, figsize=(3.4 * n_cols, 3.0), squeeze=False, sharey=True)
            for c_idx, sys_name in enumerate(systems):
                ax = axes2[0][c_idx]
                data = [grouped.get((sys_name, a), [0.0]) for a in algos]
                bp = ax.boxplot(data, patch_artist=True)
                ax.set_xticks(range(1, len(algos) + 1))
                ax.set_xticklabels(
                    [ALGO_LABELS.get(a, a) for a in algos],
                    rotation=22,
                    ha="right",
                    fontsize=7,
                )
                for patch, algo in zip(bp["boxes"], algos):
                    col = tuple(c / 255.0 for c in ALGO_COLORS.get(algo, (50, 50, 50)))
                    patch.set_facecolor((*col, 0.35))
                    patch.set_edgecolor(col)
                ax.set_title(sys_name, fontsize=9, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel("Mutation Score (%)", fontsize=8)
                ax.set_xlabel("Test Generation Algorithm", fontsize=8)
                ax.set_ylim(0, 105)
                ax.grid(True, axis="y", linestyle="--", alpha=0.4)

            fig2.tight_layout()
            fig2.savefig(box_png, dpi=300)
            fig2.savefig(box_svg)
            plt.close(fig2)
    except ImportError:
        _render_convergence_fallback(systems, series, conv_png, conv_svg)
        _render_boxplot_fallback(systems, summary_rows, box_png, box_svg)

    return {
        "convergence_png": conv_png,
        "convergence_svg": conv_svg,
        "boxplot_png": box_png,
        "boxplot_svg": box_svg,
    }


def analyze_all(
    convergence_csv: Path,
    summary_csv: Path,
    stats_csv: Path,
    mannwhitney_csv: Path,
    plots_dir: Path,
    alpha: float = 0.05,
    verbose: bool = True,
) -> dict[str, Any]:
    """Đọc CSV kết quả, xuất bảng thống kê, Mann-Whitney U, tương quan MS-TC và 2 biểu đồ IEEE."""
    conv_rows = _read_csv_dicts(convergence_csv)
    summary_rows = _read_csv_dicts(summary_csv)

    stats_rows = compute_summary_stats(summary_rows, conv_rows=conv_rows)
    mw_rows = compute_mannwhitney_table(summary_rows, alpha=alpha, conv_rows=conv_rows)
    correlations = compute_ms_tc_correlations(stats_rows, summary_rows)

    _write_csv(stats_csv, stats_rows)
    _write_csv(mannwhitney_csv, mw_rows)
    plot_paths = generate_plots(conv_rows, summary_rows, plots_dir)

    if verbose:
        print(f"Da doc {len(summary_rows)} dong summary va {len(conv_rows)} dong convergence.")
        print("Tong hop mean +/- std:")
        for r in stats_rows:
            print(
                f"  {r['system']:<26} | {r['algo']:<12} | n={r['n_seeds']:<2} "
                f"| trans={r['final_trans_cov_mean']:6.2f}+/-{r['final_trans_cov_std']:5.2f}% "
                f"| pair={r['final_pair_cov_mean']:6.2f}+/-{r['final_pair_cov_std']:5.2f}% "
                f"| mut={r['mutation_score_mean']:6.2f}+/-{r['mutation_score_std']:5.2f}%"
            )
        if correlations:
            print("Tuong quan MS vs Transition Coverage (TC):")
            for c in correlations:
                print(
                    f"  [{c['scope']:<11}] {c['metric']:<17} (n={c['n']:<4}): "
                    f"Pearson r={c['pearson_r']}, Spearman rho={c['spearman_rho']}"
                )
        print(f"Da xuat bang thong ke: {stats_csv}")
        print(f"Da xuat kiem dinh Mann-Whitney U ({len(mw_rows)} dong): {mannwhitney_csv}")
        for key, p in plot_paths.items():
            print(f"  Bieu do [{key}]: {p}")

    return {
        "stats_rows": stats_rows,
        "mannwhitney_rows": mw_rows,
        "correlations": correlations,
        "plot_paths": plot_paths,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phân tích thống kê & vẽ 2 biểu đồ IEEE từ CSV kết quả thực nghiệm."
    )
    parser.add_argument(
        "--convergence-csv",
        type=Path,
        default=ROOT_DIR / "results" / "convergence.csv",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=ROOT_DIR / "results" / "summary.csv",
    )
    parser.add_argument(
        "--stats-csv",
        type=Path,
        default=ROOT_DIR / "results" / "stats_summary.csv",
    )
    parser.add_argument(
        "--mannwhitney-csv",
        type=Path,
        default=ROOT_DIR / "results" / "mannwhitney_results.csv",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=ROOT_DIR / "results" / "plots",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    analyze_all(
        convergence_csv=args.convergence_csv,
        summary_csv=args.summary_csv,
        stats_csv=args.stats_csv,
        mannwhitney_csv=args.mannwhitney_csv,
        plots_dir=args.plots_dir,
        alpha=args.alpha,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
