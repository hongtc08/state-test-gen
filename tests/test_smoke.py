"""Kiểm thử cơ bản (smoke test) cho cấu trúc repo, SUT (Mealy Output) và Mutation Testing."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from analysis.analyze_results import analyze_all, compute_mannwhitney_table
from src.mutation import (
    audit_model_mutants,
    filter_non_equivalent_mutants,
    generate_all_mutants,
    is_distinguishable_mutant,
    is_killed,
    mutation_score,
    mutate_add_transition,
    mutate_change_event,
    mutate_change_target,
    mutate_delete_transition,
)
from src.run import (
    CANONICAL_ALGOS,
    CONVERGENCE_HEADER,
    SUMMARY_HEADER,
    expand_systems,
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


if __name__ == "__main__":
    unittest.main()
