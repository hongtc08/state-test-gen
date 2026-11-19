"""Kiểm thử cơ bản (smoke test) cho cấu trúc repo, SUT (Mealy Output) và Mutation Testing."""

import unittest
from pathlib import Path

from src.mutation import (
    generate_all_mutants,
    is_killed,
    mutation_score,
    mutate_add_transition,
    mutate_change_event,
    mutate_change_target,
    mutate_delete_transition,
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
            self.root / "results",
            self.root / "analysis" / "stats_demo.py",
            self.root / "paper" / "references.bib",
            self.root / "paper" / "glossary.md",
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


if __name__ == "__main__":
    unittest.main()
