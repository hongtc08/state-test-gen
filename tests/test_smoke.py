"""Kiểm thử cơ bản (smoke test) cho cấu trúc repo, SUT (Mealy Output) và Mutation Testing."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from analysis.analyze_results import (
    PAPER_TABLE_METRICS,
    analyze_all,
    compute_mannwhitney_table,
)
from src.env import Environment
from src.mutation import (
    _build_base_outcome_map,
    _build_valid_events_map,
    _check_distinguishable,
    _compute_state_distances,
    audit_model_mutants,
    deep_mutation_score,
    evaluate_suite_mutation_breakdown,
    filter_non_equivalent_mutants,
    generate_all_mutants,
    is_distinguishable_mutant,
    is_killed,
    mutation_score,
    mutate_add_transition,
    mutate_change_event,
    mutate_change_output,
    mutate_change_target,
    mutate_delete_transition,
)
from src.run import (
    CANONICAL_ALGOS,
    CONVERGENCE_HEADER,
    SUMMARY_HEADER,
    compact_suite_offline,
    expand_systems,
    resolve_system_budget,
    run_experiments,
)
from src.sut import SUT, load_model


class TestRepoAndMutation(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parent.parent
        self.model = load_model(self.root / "models" / "login_mini.json")

    def test_repo_structure_exists(self) -> None:
        expected_paths = [
            self.root / "README.md",
            self.root / "decisions.md",
            self.root / "requirements.txt",
            self.root / "src" / "env.py",
            self.root / "src" / "sut.py",
            self.root / "src" / "mutation.py",
            self.root / "src" / "run.py",
            self.root / "src" / "algos" / "qlearn.py",
            self.root / "src" / "algos" / "ga.py",
            self.root / "src" / "algos" / "random_walk.py",
            self.root / "src" / "algos" / "q_ga.py",
            self.root / "models" / "login_mini.json",
            self.root / "models" / "login.json",
            self.root / "models" / "coffeemachine.json",
            self.root / "models" / "TCP_Windows8_Client.json",
            self.root / "models" / "GnuTLS_3.3.8_client_full.json",
            self.root / "models" / "ActiveMQ__two_client_will_retain.json",
            self.root / "models" / "Dropbear-v2020.81.json",
            self.root / "results",
            self.root / "analysis" / "stats_demo.py",
            self.root / "analysis" / "analyze_results.py",
            self.root / "paper" / "references.bib",
            self.root / "paper" / "glossary.md",
            self.root / "paper" / "evaluation_protocol_n4.md",
        ]
        for path in expected_paths:
            self.assertTrue(path.exists(), f"Thiếu đường dẫn bắt buộc trong repo: {path}")

    def test_sut_execute_valid_and_invalid(self) -> None:
        sut = SUT(self.model)
        trace = sut.execute(["input_user", "pass_bad", "unknown_evt", "pass_ok"])
        self.assertEqual(trace, ["Start", "EnterPass", "Fail1", "INVALID", "LoggedIn"])

    def test_mutation_operators_and_score(self) -> None:
        self.assertGreater(len(mutate_change_target(self.model)), 0)
        self.assertEqual(len(mutate_delete_transition(self.model)), len(self.model["transitions"]))
        self.assertGreater(len(mutate_change_event(self.model)), 0)
        self.assertGreater(len(mutate_add_transition(self.model)), 0)

        all_mutants = generate_all_mutants(self.model)
        self.assertEqual(mutation_score(self.model, all_mutants, []), 0.0)

        # Bộ test phủ toàn bộ transition hợp lệ + mọi sự kiện không hợp lệ tại mọi trạng thái
        all_events = sorted({t["event"] for t in self.model["transitions"]})
        prefixes = {
            "Start": [],
            "EnterPass": ["input_user"],
            "LoggedIn": ["input_user", "pass_ok"],
            "Fail1": ["input_user", "pass_bad"],
            "Fail2": ["input_user", "pass_bad", "pass_bad"],
            "Locked": ["input_user", "pass_bad", "pass_bad", "pass_bad"],
        }
        exhaustive_suite = [prefix + [evt] for prefix in prefixes.values() for evt in all_events]
        self.assertEqual(mutation_score(self.model, all_mutants, exhaustive_suite), 100.0)

    def test_mealy_output_oracle_and_fast_mutation(self) -> None:
        coffee = load_model(self.root / "models" / "coffeemachine.json")
        coffee_mutants = generate_all_mutants(coffee)
        coffee_target_mut = next(
            m
            for m in coffee_mutants
            if m["mutant_operator"] == "change_target"
            and m["mutant_desc"] == "(s0, WATER): s4 -> s2"
        )
        # Chỉ đi qua (s0, WATER) chưa đủ giết vì cả s4 và s2 đều trả về "ok"
        self.assertFalse(is_killed(coffee, coffee_target_mut, [["WATER"]]))
        # Nối chuỗi phân biệt phía sau (WATER -> BUTTON) mới làm lộ sai khác output ("error" vs "coffee!")
        self.assertTrue(is_killed(coffee, coffee_target_mut, [["WATER", "WATER", "BUTTON"]]))

        coffee_suite = [
            ["WATER", "WATER", "BUTTON", "CLEAN"],
            ["POD", "WATER", "BUTTON", "CLEAN"],
            ["BUTTON", "WATER"],
        ]
        fast_coffee = mutation_score(coffee, coffee_mutants, coffee_suite)
        slow_coffee = (
            sum(1 for m in coffee_mutants if is_killed(coffee, m, coffee_suite))
            / len(coffee_mutants)
            * 100.0
        )
        self.assertAlmostEqual(fast_coffee, slow_coffee, places=9)

        login = load_model(self.root / "models" / "login.json")
        login_mutants = generate_all_mutants(login)
        login_target_mut = next(
            m
            for m in login_mutants
            if m["mutant_operator"] == "change_target"
            and m["mutant_desc"] == "(EnterPass, pass_bad): Fail1 -> Fail2"
        )
        self.assertFalse(
            is_killed(login, login_target_mut, [["input_user", "user_ok", "pass_bad"]])
        )
        self.assertTrue(
            is_killed(login, login_target_mut, [["input_user", "user_ok", "pass_bad", "pass_bad"]])
        )

        login_suite = [
            ["input_user", "user_ok", "pass_ok", "otp_ok", "open_profile", "req_change_pass", "save_pass", "logout"],
            ["input_user", "user_ok", "pass_bad", "pass_bad", "pass_bad", "admin_unlock"],
            ["input_user", "cancel"],
            ["input_user", "timeout", "reconnect"],
        ]
        fast_login = mutation_score(login, login_mutants, login_suite)
        slow_login = (
            sum(1 for m in login_mutants if is_killed(login, m, login_suite))
            / len(login_mutants)
            * 100.0
        )
        self.assertAlmostEqual(fast_login, slow_login, places=9)

    def test_equivalent_mutant_filtering_and_audit(self) -> None:
        valid_mini, stats_mini = filter_non_equivalent_mutants(self.model, valid_only=True, max_depth=20)
        self.assertEqual(stats_mini["total"], 82)
        self.assertEqual(stats_mini["valid_mutants"], 66)
        self.assertEqual(stats_mini["filtered_out"], 16)
        self.assertEqual(stats_mini["by_operator_filtered"], {"add_transition": 16})
        self.assertEqual(len(valid_mini), 66)

        add_mut = next(m for m in generate_all_mutants(self.model) if m["mutant_operator"] == "add_transition")
        self.assertFalse(is_distinguishable_mutant(self.model, add_mut, valid_only=True, max_depth=20)[0])
        self.assertTrue(is_distinguishable_mutant(self.model, add_mut, valid_only=False, max_depth=20)[0])

        tcp_report = audit_model_mutants(self.root / "models" / "TCP_Windows8_Client.json")
        self.assertEqual(tcp_report["total"], 1690)
        self.assertEqual(tcp_report["valid_mutants"], 1690)
        self.assertEqual(tcp_report["filtered_out"], 0)
        self.assertGreaterEqual(tcp_report["max_min_depth_to_kill"], 1)

        mutated_init = dict(self.model)
        mutated_init["initial"] = "EnterPass"
        mutated_init["mutant_delta"] = {("Start", "input_user"): ("EnterPass", "EnterPass")}
        self.assertEqual(
            mutation_score(self.model, [mutated_init], [["logout"]]),
            100.0,
        )

    def test_mannwhitney_a12_and_winner_direction(self) -> None:
        rows: list[dict[str, str]] = []
        for idx in range(1, 16):
            rows.append(
                {
                    "system": "sys_test",
                    "algo": "q_ga",
                    "seed": str(idx),
                    "final_trans_cov": str(90.0 + idx * 0.1),
                    "final_pair_cov": str(80.0 + idx * 0.1),
                    "steps_to_max_cov": str(1000 + idx),
                    "suite_size": str(10 + (idx % 2)),
                    "mutation_score": str(92.0 + idx * 0.1),
                }
            )
            rows.append(
                {
                    "system": "sys_test",
                    "algo": "ga",
                    "seed": str(idx),
                    "final_trans_cov": str(70.0 + idx * 0.1),
                    "final_pair_cov": str(60.0 + idx * 0.1),
                    "steps_to_max_cov": str(2500 + idx),
                    "suite_size": str(25 + (idx % 2)),
                    "mutation_score": str(72.0 + idx * 0.1),
                }
            )

        mw_rows = compute_mannwhitney_table(rows, alpha=0.05)
        by_metric = {r["metric"]: r for r in mw_rows}
        for metric in (
            "final_trans_cov",
            "final_pair_cov",
            "steps_to_max_cov",
            "suite_size",
            "mutation_score",
        ):
            self.assertEqual(by_metric[metric]["significant"], "True")
            self.assertEqual(by_metric[metric]["winner"], "q_ga", msg=f"Sai winner cho {metric}")
        self.assertGreater(by_metric["mutation_score"]["a12"], 0.9)
        self.assertLess(by_metric["suite_size"]["a12"], 0.1)
        self.assertLess(by_metric["steps_to_max_cov"]["a12"], 0.1)

    def test_runner_and_analysis_pipeline(self) -> None:
        systems = expand_systems("login")
        algos = list(CANONICAL_ALGOS)
        seeds = [1, 2]

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            conv_csv = tmp / "convergence.csv"
            sum_csv = tmp / "summary.csv"
            stats_csv = tmp / "stats_summary.csv"
            mw_csv = tmp / "mannwhitney_results.csv"
            plots_dir = tmp / "plots"

            summary_rows, conv_rows = run_experiments(
                systems=systems,
                algos=algos,
                seeds=seeds,
                budget=200,
                max_steps_per_ep=20,
                log_interval=50,
                convergence_csv=conv_csv,
                summary_csv=sum_csv,
                verbose=False,
            )

            self.assertEqual(len(summary_rows), len(algos) * len(seeds))
            self.assertEqual(len(conv_rows), len(algos) * len(seeds) * 4)

            with sum_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, SUMMARY_HEADER)
                read_sum = list(reader)
                self.assertEqual(len(read_sum), len(algos) * len(seeds))
                for row in read_sum:
                    self.assertGreaterEqual(float(row["mutation_score"]), 0.0)
                    self.assertLessEqual(float(row["mutation_score"]), 100.0)

            with conv_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, CONVERGENCE_HEADER)

            analysis = analyze_all(
                convergence_csv=conv_csv,
                summary_csv=sum_csv,
                stats_csv=stats_csv,
                mannwhitney_csv=mw_csv,
                plots_dir=plots_dir,
                verbose=False,
            )
            self.assertEqual(len(analysis["stats_rows"]), len(algos))
            self.assertTrue(stats_csv.is_file() and stats_csv.stat().st_size > 0)
            self.assertTrue(mw_csv.is_file() and mw_csv.stat().st_size > 0)
            with mw_csv.open("r", encoding="utf-8", newline="") as f:
                mw_reader = csv.DictReader(f)
                self.assertIn("a12", mw_reader.fieldnames or [])
                for row in mw_reader:
                    a12_val = float(row["a12"])
                    self.assertGreaterEqual(a12_val, 0.0)
                    self.assertLessEqual(a12_val, 1.0)
            for key, plot_path in analysis["plot_paths"].items():
                self.assertTrue(plot_path.is_file() and plot_path.stat().st_size > 0, f"Thieu plot {key}")
            self.assertEqual(analysis["plot_paths"]["convergence_png"].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_change_output_sampling_and_fast_bfs_parity(self) -> None:
        self.assertEqual(len(mutate_change_output(self.model)), 0)

        coffee = load_model(self.root / "models" / "coffeemachine.json")
        self.assertEqual(len(mutate_change_output(coffee)), 48)

        tcp = load_model(self.root / "models" / "TCP_Windows8_Client.json")
        tcp_co = mutate_change_output(tcp)
        self.assertEqual(len(tcp_co), 1430)

        # Lấy mẫu xác định theo seed cho max_per_edge và max_total
        s1 = mutate_change_output(tcp, max_per_edge=2, seed=42)
        s2 = mutate_change_output(tcp, max_per_edge=2, seed=42)
        self.assertEqual(len(s1), len(tcp["transitions"]) * 2)
        self.assertEqual(
            [m["mutant_desc"] for m in s1],
            [m["mutant_desc"] for m in s2],
        )

        cap1 = mutate_change_output(tcp, max_total=100, seed=7)
        cap2 = mutate_change_output(tcp, max_total=100, seed=7)
        self.assertEqual(len(cap1), 100)
        self.assertEqual(
            [m["mutant_desc"] for m in cap1],
            [m["mutant_desc"] for m in cap2],
        )

        tcp_report_5op = audit_model_mutants(tcp, include_change_output=True)
        self.assertEqual(tcp_report_5op["total"], 3120)
        self.assertEqual(tcp_report_5op["valid_mutants"], 3120)
        self.assertEqual(tcp_report_5op["filtered_out"], 0)
        self.assertEqual(tcp_report_5op["by_operator_valid"]["change_output"], 1430)

        # Kiểm chứng tương đương tuyệt đối giữa fast single-delta BFS và general BFS
        for name in ("login.json", "coffeemachine.json"):
            m_data = load_model(self.root / "models" / name)
            init_orig = m_data["initial"]
            base_map = _build_base_outcome_map(m_data)
            valid_by_state = _build_valid_events_map(m_data)
            all_events = sorted({t["event"] for t in m_data["transitions"]})
            state_dist = _compute_state_distances(init_orig, base_map, valid_by_state)
            all_muts = generate_all_mutants(m_data, include_change_output=True)
            for mut in all_muts:
                fast_res = _check_distinguishable(
                    init_orig=init_orig,
                    base_map=base_map,
                    valid_by_state=valid_by_state,
                    all_events=all_events,
                    mutant_model=mut,
                    valid_only=True,
                    max_depth=20,
                    state_dist=state_dist,
                    use_fast_single_delta=True,
                )
                slow_res = _check_distinguishable(
                    init_orig=init_orig,
                    base_map=base_map,
                    valid_by_state=valid_by_state,
                    all_events=all_events,
                    mutant_model=mut,
                    valid_only=True,
                    max_depth=20,
                    state_dist=None,
                    use_fast_single_delta=False,
                )
                self.assertEqual(
                    fast_res,
                    slow_res,
                    msg=f"Sai lệch fast vs general BFS ở {name}: {mut['mutant_desc']}",
                )

    def test_deep_mutation_score_and_breakdown(self) -> None:
        mini_muts, _ = filter_non_equivalent_mutants(self.model, valid_only=True, max_depth=20)
        self.assertIsNone(
            deep_mutation_score(self.model, mini_muts, [["input_user", "pass_ok"]], min_depth_threshold=5)
        )

        tcp = load_model(self.root / "models" / "TCP_Windows8_Client.json")
        tcp_muts, tcp_stats = filter_non_equivalent_mutants(
            tcp,
            valid_only=True,
            max_depth=20,
            include_change_output=True,
            deep_min_depth=5,
        )
        self.assertEqual(tcp_stats["deep_valid_mutants"], 1203)

        env = Environment(str(self.root / "models" / "TCP_Windows8_Client.json"), budget=200)
        from src.algos import run_random_walk

        suite = run_random_walk(env, budget=200, seed=1)
        breakdown = evaluate_suite_mutation_breakdown(tcp, tcp_muts, suite, deep_min_depth=5)

        struct_muts = [m for m in tcp_muts if m["mutant_operator"] != "change_output"]
        out_muts = [m for m in tcp_muts if m["mutant_operator"] == "change_output"]
        deep_muts = [m for m in tcp_muts if m["min_depth_to_kill"] >= 5]

        self.assertAlmostEqual(
            float(breakdown["mutation_score"] or 0.0),
            mutation_score(tcp, tcp_muts, suite),
            places=9,
        )
        self.assertAlmostEqual(
            float(breakdown["ms_structural"] or 0.0),
            mutation_score(tcp, struct_muts, suite),
            places=9,
        )
        self.assertAlmostEqual(
            float(breakdown["ms_change_output"] or 0.0),
            mutation_score(tcp, out_muts, suite),
            places=9,
        )
        self.assertAlmostEqual(
            float(breakdown["deep_ms"] or 0.0),
            mutation_score(tcp, deep_muts, suite),
            places=9,
        )
        self.assertAlmostEqual(
            float(deep_mutation_score(tcp, tcp_muts, suite, min_depth_threshold=5) or 0.0),
            mutation_score(tcp, deep_muts, suite),
            places=9,
        )

    def test_v2_runner_compaction_and_analysis(self) -> None:
        self.assertEqual(len(expand_systems("large")), 3)
        self.assertEqual(len(expand_systems("official_v2")), 7)

        tcp = load_model(self.root / "models" / "TCP_Windows8_Client.json")
        ssh = load_model(self.root / "models" / "OpenSSH-8.8p1.json")
        self.assertEqual(resolve_system_budget(tcp, budget="auto"), 3000)
        self.assertEqual(resolve_system_budget(ssh, budget="auto"), 10000)
        self.assertEqual(resolve_system_budget(ssh, budget=3000, scale_budget=True), 10000)
        self.assertEqual(resolve_system_budget(tcp, budget=500, scale_budget=False), 500)

        # Kiểm tra compaction bảo toàn 100% transition & pair coverage và tốn 0 env.step()
        login_path = self.root / "models" / "login.json"
        login_data = load_model(login_path)
        env = Environment(str(login_path), budget=250)
        from src.algos import run_random_walk

        raw_suite = run_random_walk(env, budget=250, seed=1)
        steps_before = env.total_steps
        compacted = compact_suite_offline(login_data, env, raw_suite, max_steps_per_ep=20)
        self.assertEqual(env.total_steps, steps_before)
        self.assertLessEqual(len(compacted), len(raw_suite))

        def _covered_sets(suite_items: list[list[str]]) -> tuple[set, set]:
            t_map = {(t["from"], t["event"]): t["to"] for t in login_data["transitions"]}
            cov_t: set = set()
            cov_p: set = set()
            for tc in suite_items:
                cur = login_data["initial"]
                prev_e = None
                for ev in tc[:20]:
                    nxt = t_map.get((cur, ev))
                    if nxt is None:
                        break
                    e = (cur, ev, nxt)
                    cov_t.add(e)
                    if prev_e is not None:
                        cov_p.add((prev_e, e))
                    prev_e = e
                    cur = nxt
            return cov_t, cov_p

        self.assertEqual(_covered_sets(compacted), _covered_sets(raw_suite))

        # Chạy v2 runner trên login_mini (deep_ms & ms_change_output rỗng) + login (đủ chỉ số)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            conv_csv = tmp / "convergence.csv"
            sum_csv = tmp / "summary.csv"
            stats_csv = tmp / "stats_summary.csv"
            mw_csv = tmp / "mannwhitney_results.csv"
            plots_dir = tmp / "plots"

            summary_rows, _ = run_experiments(
                systems=expand_systems("login_mini,login"),
                algos=["ga", "ga_tuned", "q_ga", "q_ga_nocross"],
                seeds=[1, 2],
                budget=150,
                convergence_csv=conv_csv,
                summary_csv=sum_csv,
                verbose=False,
            )
            self.assertEqual(len(summary_rows), 16)
            mini_rows = [r for r in summary_rows if r["system"] == "login_mini"]
            self.assertTrue(all(r["deep_ms"] == "" and r["ms_change_output"] == "" for r in mini_rows))

            analysis = analyze_all(
                convergence_csv=conv_csv,
                summary_csv=sum_csv,
                stats_csv=stats_csv,
                mannwhitney_csv=mw_csv,
                plots_dir=plots_dir,
                verbose=False,
            )
            self.assertIn("correlations", analysis)
            self.assertGreater(len(analysis["correlations"]), 0)
            self.assertTrue(all("holm_m" in r for r in analysis["mannwhitney_rows"]))

        # Kiểm tra tương thích ngược trên kết quả v1 (giữ đúng Holm-Bonferroni m = 140)
        v1_sum = self.root / "results" / "summary.csv"
        v1_conv = self.root / "results" / "convergence.csv"
        if v1_sum.is_file() and v1_conv.is_file():
            with v1_sum.open("r", encoding="utf-8", newline="") as f:
                s_rows = list(csv.DictReader(f))
            with v1_conv.open("r", encoding="utf-8", newline="") as f:
                c_rows = list(csv.DictReader(f))
            mw_v1 = compute_mannwhitney_table(s_rows, alpha=0.05, conv_rows=c_rows)
            paper_mw = [r for r in mw_v1 if r["metric"] in PAPER_TABLE_METRICS]
            self.assertEqual(len(paper_mw), 140)
            self.assertTrue(all(r["holm_m"] == 140 for r in paper_mw))


if __name__ == "__main__":
    unittest.main()
