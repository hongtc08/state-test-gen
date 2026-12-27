"""Các thuật toán sinh ca kiểm thử (Random Walk, Genetic Algorithm, Q-Learning, Q-GA, Q-GA-Adap)."""

from __future__ import annotations

try:
    from src.algos.ga import run_ga
    from src.algos.q_ga import run_q_ga, run_q_ga_adap, run_q_ga_mut, run_q_ga_seed
    from src.algos.qlearn import run_qlearn, run_qlearn_suite
    from src.algos.random_walk import run_random_walk
except ImportError:
    from algos.ga import run_ga
    from algos.q_ga import run_q_ga, run_q_ga_adap, run_q_ga_mut, run_q_ga_seed
    from algos.qlearn import run_qlearn, run_qlearn_suite
    from algos.random_walk import run_random_walk

__all__ = [
    "run_random_walk",
    "run_ga",
    "run_qlearn",
    "run_qlearn_suite",
    "run_q_ga",
    "run_q_ga_seed",
    "run_q_ga_mut",
    "run_q_ga_adap",
]
