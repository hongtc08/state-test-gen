"""[N2] Bộ kiểm thử tự động (Unit Tests) cho thuật toán Q-Learning và tích hợp Q-GA."""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algos import run_q_ga_adap
from src.algos.ga import run_ga
from src.algos.q_ga import _try_external_qlearn, run_q_ga, run_q_ga_mut, run_q_ga_seed
from src.algos.qlearn import run_qlearn, run_qlearn_suite
from src.env import Environment
from src.mutation import filter_non_equivalent_mutants, mutation_score
from src.sut import INVALID_MARKER, SUT, load_model

LOGIN_MODEL_PATH = str(ROOT_DIR / "models" / "login.json")
OFFICIAL_BENCHMARKS = [
    "TCP_Windows8_Client.json",
    "GnuTLS_3.3.8_client_full.json",
    "ActiveMQ__two_client_will_retain.json",
    "Dropbear-v2020.81.json",
]
LARGE_V2_BENCHMARKS = [
    "OpenSSH-8.8p1.json",
    "TCP_Linux_Server.json",
    "BitVise2.json",
]


class TestQLearningAndIntegration(unittest.TestCase):
    def test_default_hyperparameters_and_budget_compliance(self) -> None:
        """Xác minh mặc định alpha=0.5, q_init=2.0 đồng bộ ở run_qlearn, run_ga, run_q_ga và đúng budget."""
        for fn in (run_qlearn, run_ga, run_q_ga):
            sig = inspect.signature(fn)
            self.assertEqual(sig.parameters["alpha"].default, 0.5)
            self.assertEqual(sig.parameters["gamma"].default, 0.9)
            self.assertEqual(sig.parameters["q_init"].default, 2.0)
        self.assertEqual(inspect.signature(run_qlearn).parameters["epsilon"].default, 0.2)
        self.assertEqual(inspect.signature(run_q_ga).parameters["epsilon"].default, 0.2)

        budget = 300
        env_data = Environment(LOGIN_MODEL_PATH, budget=budget)
        q_table, episodes = run_qlearn(env_data, budget=budget, seed=7, return_q_data=True)
        self.assertEqual(env_data.total_steps, budget)
        self.assertGreater(len(q_table), 0)
        self.assertGreater(len(episodes), 0)
        self.assertGreater(len(env_data.get_test_suite()), 0)

        env_suite = Environment(LOGIN_MODEL_PATH, budget=budget)
        suite = run_qlearn(env_suite, budget=budget, seed=7, return_q_data=False)
        self.assertEqual(env_suite.total_steps, budget)
        self.assertIsInstance(suite, list)
        self.assertEqual(suite, env_data.get_test_suite())

        env_wrap = Environment(LOGIN_MODEL_PATH, budget=budget)
        suite_wrap = run_qlearn_suite(env_wrap, budget=budget, seed=7)
        self.assertEqual(env_wrap.total_steps, budget)
        self.assertEqual(suite_wrap, suite)

    def test_optimistic_initialization_beats_zero_init(self) -> None:
        """Kiểm chứng Optimistic Initialization (q_init=2.0, alpha=0.5) nâng cấp cả Q-Learning và Q-GA."""
        tcp_path = str(ROOT_DIR / "models" / "TCP_Windows8_Client.json")

        env_ql_old = Environment(tcp_path, budget=1500)
        run_qlearn(env_ql_old, budget=1500, seed=1, alpha=0.1, q_init=0.0, return_q_data=False)
        env_ql_opt = Environment(tcp_path, budget=1500)
        run_qlearn(env_ql_opt, budget=1500, seed=1, alpha=0.5, q_init=2.0, return_q_data=False)
        self.assertGreater(
            env_ql_opt.coverage()["transition_coverage"],
            env_ql_old.coverage()["transition_coverage"],
        )

        env_qga_old = Environment(tcp_path, budget=1500)
        run_q_ga(env_qga_old, budget=1500, seed=1, alpha=0.1, q_init=0.0)
        env_qga_opt = Environment(tcp_path, budget=1500)
        run_q_ga(env_qga_opt, budget=1500, seed=1)
        self.assertGreater(
            env_qga_opt.coverage()["transition_coverage"],
            env_qga_old.coverage()["transition_coverage"],
        )

    def test_reproducibility_same_seed(self) -> None:
        """Chạy 2 lần độc lập với cùng seed=42 phải cho q_table, episodes, suite và coverage giống hệt."""
        budget = 250
        seed = 42

        env1 = Environment(LOGIN_MODEL_PATH, budget=budget)
        q1, eps1 = run_qlearn(env1, budget=budget, seed=seed, return_q_data=True)

        env2 = Environment(LOGIN_MODEL_PATH, budget=budget)
        q2, eps2 = run_qlearn(env2, budget=budget, seed=seed, return_q_data=True)

        self.assertEqual(q1, q2)
        self.assertEqual(eps1, eps2)
        self.assertEqual(env1.get_test_suite(), env2.get_test_suite())
        self.assertEqual(env1.coverage(), env2.coverage())
        self.assertEqual(env1.total_steps, env2.total_steps)

    def test_q_table_and_episode_structure(self) -> None:
        """Xác minh mọi khóa q_table là chuyển tiếp hợp lệ và cấu trúc episode khớp mô hình."""
        budget = 300
        env = Environment(LOGIN_MODEL_PATH, budget=budget)
        q_table, episodes = run_qlearn(env, budget=budget, seed=5, return_q_data=True)

        self.assertTrue(all(isinstance(k, tuple) and len(k) == 2 for k in q_table))
        self.assertTrue(all(key in env.transition_map for key in q_table))
        self.assertTrue(all(isinstance(v, float) for v in q_table.values()))
        self.assertTrue(any(abs(v - 2.0) > 1e-9 for v in q_table.values()))

        total_ep_steps = 0
        for ep_reward, num_unique, actions in episodes:
            self.assertIsInstance(ep_reward, float)
            self.assertIsInstance(num_unique, int)
            self.assertIsInstance(actions, list)
            self.assertGreater(len(actions), 0)
            self.assertLessEqual(len(actions), env.max_steps_per_ep)
            total_ep_steps += len(actions)

            cur = env.initial
            visited_trans = set()
            for act in actions:
                self.assertIn((cur, act), env.transition_map)
                nxt = env.transition_map[(cur, act)]
                visited_trans.add((cur, act, nxt))
                cur = nxt
            self.assertEqual(num_unique, len(visited_trans))

        self.assertEqual(total_ep_steps, budget)

    def test_q_ga_phase1_external_hook_integration(self) -> None:
        """Xác nhận _try_external_qlearn() trong q_ga.py gọi trực tiếp run_qlearn() của N2."""
        env_hook = Environment(LOGIN_MODEL_PATH, budget=300)
        used_external, ext_q_table, ext_episodes = _try_external_qlearn(
            env=env_hook,
            seed_budget=60,
            phase1_target=60,
            seed=1,
            alpha=0.5,
            gamma=0.9,
            epsilon=0.2,
        )
        self.assertTrue(used_external)
        self.assertEqual(env_hook.total_steps, 60)
        self.assertGreater(len(ext_q_table), 0)
        self.assertGreater(len(ext_episodes), 0)

        for runner in (run_q_ga, run_q_ga_seed, run_q_ga_mut):
            env = Environment(LOGIN_MODEL_PATH, budget=300)
            suite = runner(env, budget=300, seed=3)
            self.assertEqual(env.total_steps, 300)
            self.assertGreater(len(suite), 0)

    def test_sut_mutation_and_official_benchmarks(self) -> None:
        """Kiểm tra trên login.json (Mutation Score) và đủ 4 benchmark Automata Wiki (SUT & hội tụ)."""
        env_login = Environment(LOGIN_MODEL_PATH, budget=400)
        suite_login = run_qlearn_suite(env_login, budget=400, seed=1)
        model_login = load_model(LOGIN_MODEL_PATH)
        sut_login = SUT(model_login)
        for tc in suite_login:
            self.assertNotIn(INVALID_MARKER, sut_login.execute(tc))

        mutants_login, _ = filter_non_equivalent_mutants(model_login)
        score = mutation_score(model_login, mutants_login, suite_login)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 100.0)

        for model_name in OFFICIAL_BENCHMARKS:
            model_path = str(ROOT_DIR / "models" / model_name)
            model_data = load_model(model_path)
            sut = SUT(model_data)

            for runner in (run_qlearn_suite, run_q_ga):
                env = Environment(model_path, budget=250, log_interval=50)
                suite = runner(env, budget=250, seed=1)
                self.assertEqual(env.total_steps, 250)
                self.assertGreater(len(suite), 0)

                for tc in suite:
                    self.assertNotIn(INVALID_MARKER, sut.execute(tc))

                history = env.get_convergence_history()
                self.assertEqual([int(item["step"]) for item in history], [50, 100, 150, 200, 250])
                for i in range(1, len(history)):
                    self.assertGreaterEqual(
                        history[i]["state_coverage"], history[i - 1]["state_coverage"]
                    )
                    self.assertGreaterEqual(
                        history[i]["transition_coverage"], history[i - 1]["transition_coverage"]
                    )
                    self.assertGreaterEqual(
                        history[i]["transition_pair_coverage"],
                        history[i - 1]["transition_pair_coverage"],
                    )

    def test_edge_cases_and_invalid_hyperparameters(self) -> None:
        """Kiểm tra biên budget=0, ngân sách đã cạn và tham số alpha/gamma/epsilon/q_init không hợp lệ."""
        env_zero = Environment(LOGIN_MODEL_PATH, budget=100)
        q_empty, eps_empty = run_qlearn(env_zero, budget=0, seed=1, return_q_data=True)
        self.assertEqual(q_empty, {})
        self.assertEqual(eps_empty, [])
        self.assertEqual(env_zero.total_steps, 0)
        self.assertEqual(run_qlearn_suite(env_zero, budget=0, seed=1), [])

        env_exhausted = Environment(LOGIN_MODEL_PATH, budget=20)
        run_qlearn_suite(env_exhausted, budget=20, seed=1)
        self.assertEqual(env_exhausted.total_steps, 20)
        q_after, eps_after = run_qlearn(env_exhausted, budget=50, seed=1, return_q_data=True)
        self.assertEqual((q_after, eps_after), ({}, []))

        env_err = Environment(LOGIN_MODEL_PATH, budget=100)
        for bad_kwargs in (
            {"alpha": 0.0},
            {"alpha": 1.1},
            {"gamma": -0.1},
            {"gamma": 1.1},
            {"epsilon": -0.01},
            {"epsilon": 1.5},
            {"q_init": float("nan")},
            {"q_init": float("inf")},
        ):
            with self.assertRaises(ValueError):
                run_qlearn(env_err, budget=50, **bad_kwargs)


        for bad_q_init in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                run_ga(env_err, budget=50, q_init=bad_q_init)
            with self.assertRaises(ValueError):
                run_q_ga(env_err, budget=50, q_init=bad_q_init)

    def test_q_ga_adap_budget_compliance_and_all_v2_benchmarks(self) -> None:
        """Kiểm chứng run_q_ga_adap tuân thủ tuyệt đối trần budget trên cả 7 benchmark v2 và biên nhỏ."""
        for small_b in (0, 1, 5, 19):
            env_small = Environment(LOGIN_MODEL_PATH, budget=max(1, small_b))
            suite_small = run_q_ga_adap(env_small, budget=small_b, seed=3)
            self.assertEqual(env_small.total_steps, small_b)
            if small_b == 0:
                self.assertEqual(suite_small, [])

        for model_name in OFFICIAL_BENCHMARKS + LARGE_V2_BENCHMARKS:
            model_path = str(ROOT_DIR / "models" / model_name)
            model_data = load_model(model_path)
            sut = SUT(model_data)
            env = Environment(model_path, budget=300, log_interval=50)
            suite = run_q_ga_adap(env, budget=300, seed=1)
            self.assertLessEqual(env.total_steps, 300)
            self.assertEqual(env.total_steps, 300)
            self.assertGreater(len(suite), 0)
            for tc in suite:
                self.assertNotIn(INVALID_MARKER, sut.execute(tc))

    def test_q_ga_adap_reproducibility_and_backward_compatibility(self) -> None:
        """Xác minh run_q_ga_adap tái lập 100% theo seed và run_q_ga mặc định giữ nguyên hành vi v1."""
        gnutls_path = str(ROOT_DIR / "models" / "GnuTLS_3.3.8_client_full.json")
        env1 = Environment(gnutls_path, budget=1200)
        s1 = run_q_ga_adap(env1, budget=1200, seed=42)
        env2 = Environment(gnutls_path, budget=1200)
        s2 = run_q_ga_adap(env2, budget=1200, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(env1.coverage(), env2.coverage())
        self.assertEqual(env1.total_steps, env2.total_steps)

        # Kiểm chứng mặc định adaptive_handover=False không đổi hành vi run_q_ga
        env_def = Environment(gnutls_path, budget=600)
        s_def = run_q_ga(env_def, budget=600, seed=11)
        env_exp = Environment(gnutls_path, budget=600)
        s_exp = run_q_ga(env_exp, budget=600, seed=11, adaptive_handover=False)
        self.assertEqual(s_def, s_exp)
        self.assertEqual(env_def.coverage(), env_exp.coverage())

    def test_q_ga_adap_topology_sensitivity_and_param_validation(self) -> None:
        """Xác minh Pha 1 thích nghi dừng sớm trên GnuTLS và giữ lâu trên ActiveMQ; bắt lỗi tham số sai."""
        gnutls_path = str(ROOT_DIR / "models" / "GnuTLS_3.3.8_client_full.json")
        activemq_path = str(ROOT_DIR / "models" / "ActiveMQ__two_client_will_retain.json")

        env_g = Environment(gnutls_path, budget=3000)
        run_qlearn(
            env_g,
            budget=2400,
            seed=1,
            adaptive_handover=True,
            min_budget=600,
            window_size=200,
            min_discovery_rate=0.085,
            patience_episodes=2,
            reset_threshold=0.02,
        )
        env_a = Environment(activemq_path, budget=3000)
        run_qlearn(
            env_a,
            budget=2400,
            seed=1,
            adaptive_handover=True,
            min_budget=600,
            window_size=200,
            min_discovery_rate=0.085,
            patience_episodes=2,
            reset_threshold=0.02,
        )
        self.assertLess(env_g.total_steps, 1500)
        self.assertGreaterEqual(env_a.total_steps, 2100)

        env_err = Environment(LOGIN_MODEL_PATH, budget=200)
        for bad_kw in (
            {"min_phase1_ratio": 0.0},
            {"min_phase1_ratio": 0.9, "max_phase1_ratio": 0.5},
            {"max_phase1_ratio": 1.0},
            {"window_size": 0},
            {"min_discovery_rate": -0.1},
            {"patience_episodes": 0},
            {"reset_threshold": 1.2},
        ):
            with self.assertRaises(ValueError):
                run_q_ga_adap(env_err, budget=100, **bad_kw)


if __name__ == "__main__":
    unittest.main()
