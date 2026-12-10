# V. Experimental Setup

## A. Benchmark Systems and Experimental Environment

To evaluate external validity on realistic stateful software, we selected four learned Mealy machine benchmarks from Automata Wiki representing distinct industrial protocols: `TCP_Windows8_Client` (TCP) \cite{fiterau2016combining}, `GnuTLS_3.3.8_client_full` (TLS) \cite{deruiter2015protocol}, `ActiveMQ__two_client_will_retain` (MQTT) \cite{aichernig2021learning}, and `Dropbear-v2020.81` (SSH) \cite{fiterau2023automata}. Each Graphviz `.dot` model was parsed into a unified deterministic JSON representation that separates `input / output` Mealy labels, preserves explicit initial states (such as state `5` in `GnuTLS_3.3.8_client_full`), and enforces determinism. These four benchmarks span 13 to 21 states and 130 to 252 transitions, combining multi-step protocol flows with reset and session-closing traps so that algorithms differentiate clearly under $B = 3,000$ steps without saturating immediately or starving. Table I summarizes the structural properties and audited non-equivalent mutant counts for each benchmark.

**TABLE I: Structural Properties and Audited Mutant Counts of the Official Benchmarks**

| Benchmark System | Protocol | Source | States ($\|S\|$) | Inputs ($\|I\|$) | Transitions ($\|E\|$) | Pairs ($\|\mathcal{P}_{\text{pair}}\|$) | Valid Mutants ($\|\mathcal{M}_{\text{valid}}\|$) | Max Min-Depth |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `TCP_Windows8_Client` | TCP | \cite{fiterau2016combining} | 13 | 10 | 130 | 1,300 | 1,690 | 6 |
| `GnuTLS_3.3.8_client_full` | TLS | \cite{deruiter2015protocol} | 15 | 12 | 180 | 2,160 | 2,700 | 8 |
| `ActiveMQ__two_client_will_retain` | MQTT | \cite{aichernig2021learning} | 18 | 9 | 162 | 1,458 | 2,916 | 10 |
| `Dropbear-v2020.81` | SSH | \cite{fiterau2023automata} | 21 | 12 | 252 | 3,024 | 5,292 | 11 |

All experiments were executed in Python (3.9–3.12) using NumPy, Pandas, SciPy, and Matplotlib on standard Windows personal computers; because evaluation is budgeted strictly by deterministic interaction steps rather than wall-clock time, results are hardware-independent. Six configurations (Random Walk, Pure GA, Q-Learning, Q-GA, Q-GA-Seed, and Q-GA-Mut) are compared under an identical budget of $B = 3,000$ steps per run, a maximum episode length of $K = 20$ steps, and convergence logging every 50 steps. Following empirical guidelines for randomized software engineering algorithms \cite{arcuri2011practical}, each `(system, algorithm)` pair is executed across $n = 30$ independent seeds (101–130), kept strictly disjoint from the preliminary seeds (1–5) used for hyperparameter tuning.
