# VI. Results

This section presents the empirical evaluation of **Q-GA** and its adaptive-handover variant **Q-GA-Adap** against three standalone baselines (**Random Walk**, **Pure GA** with independently validated $p_m = 1.0$, and **Q-Learning**) and three component ablations (**Q-GA-Seed**, **Q-GA-Mut**, and **Q-GA-NoCross**) across all seven Automata Wiki protocol benchmarks (**1,680 independent runs**: 30 seeds `101–130` $\times$ 8 configurations $\times$ 7 systems). The four original benchmarks (13–21 states) run under $B = 3,000$, while the three large benchmarks (37–66 states) run under $B = 10,000$; all runs share episode cap $K = 20$ and five-operator BFS-audited mutation evaluation (3,120 to 69,498 non-equivalent mutants, including `change_output` and `Deep-MS` at `min_depth >= 5`).

All statistics are derived directly from `results/v2_summary.csv`, `results/v2_stats_summary.csv`, and `results/v2_mannwhitney_results.csv`. Tables II-A and II-B summarize the mean $\pm$ standard deviation across all 56 benchmark–algorithm pairs, and Table III reports key two-sided Mann–Whitney U tests with global **Holm–Bonferroni correction (`m = 672` primary tests, $\alpha_{\text{sig}} = 0.05$)** and **Vargha–Delaney $\hat{A}_{12}$** effect sizes. Across the 672 primary tests, **569** raw comparisons satisfy $p < 0.05$, of which **492** remain statistically significant after global correction ($p_{\text{adj}} < 0.05$, including **447** at $p_{\text{adj}} < 0.001$). Fig. 1 and Fig. 2 (`results/plots_v2/convergence_curve.png` and `results/plots_v2/mutation_score_boxplot.png`) visualize the 7-panel convergence trajectories and Mutation Score distributions.

**TABLE II-A: Structural Coverage, Convergence AUC, Five-Operator MS, Deep-MS, and Offline Compaction on the Four Original Benchmarks ($B = 3,000$, $K = 20$, $n = 30$ seeds)**

| System | Algorithm | SC (%) | TC (%) | TPC (%) | Norm. AUC-TC (%) | MS (%) | Deep-MS (%) | Suite $\to$ Comp. | Comp. MS (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TCP_Win8 | Random Walk | 88.72 $\pm$ 6.30 | 62.87 $\pm$ 4.19 | 33.52 $\pm$ 1.60 | 49.55 $\pm$ 3.68 | 58.25 $\pm$ 3.69 | 18.12 $\pm$ 6.20 | 88.6 $\to$ **70.5** | 58.25 |
| TCP_Win8 | Pure GA | 88.98 $\pm$ 7.19 | 66.15 $\pm$ 5.96 | 34.71 $\pm$ 1.75 | 49.88 $\pm$ 3.68 | 61.61 $\pm$ 5.46 | 25.30 $\pm$ 10.43 | 106.5 $\to$ 84.4 | 61.58 |
| TCP_Win8 | Q-Learning | **100.00 $\pm$ 0.00** | 98.00 $\pm$ 1.85 | **50.73 $\pm$ 1.35** | 61.90 $\pm$ 1.98 | **93.30 $\pm$ 1.81** | 84.89 $\pm$ 3.89 | 145.1 $\to$ 133.6 | 93.25 |
| TCP_Win8 | Q-GA-Seed | 93.08 $\pm$ 7.10 | 74.64 $\pm$ 4.71 | 39.90 $\pm$ 1.89 | 54.38 $\pm$ 2.83 | 70.34 $\pm$ 4.32 | 42.09 $\pm$ 9.64 | 119.3 $\to$ 101.4 | 70.31 |
| TCP_Win8 | Q-GA-Mut | 99.74 $\pm$ 1.40 | 94.97 $\pm$ 4.38 | 45.95 $\pm$ 2.25 | 56.51 $\pm$ 3.10 | 89.48 $\pm$ 4.32 | 77.79 $\pm$ 8.56 | 145.8 $\to$ 128.5 | 89.43 |
| TCP_Win8 | Q-GA-NoCross | 99.74 $\pm$ 1.40 | 97.92 $\pm$ 2.46 | 48.04 $\pm$ 1.78 | 61.65 $\pm$ 2.35 | 92.51 $\pm$ 2.95 | 83.77 $\pm$ 6.92 | 145.6 $\to$ 130.3 | 92.44 |
| TCP_Win8 | Q-GA | **100.00 $\pm$ 0.00** | **98.33 $\pm$ 1.68** | 49.24 $\pm$ 1.65 | **61.97 $\pm$ 2.00** | 93.04 $\pm$ 2.02 | **84.99 $\pm$ 4.42** | 146.1 $\to$ 131.2 | 92.98 |
| TCP_Win8 | Q-GA-Adap | **100.00 $\pm$ 0.00** | 97.87 $\pm$ 2.28 | 50.12 $\pm$ 1.33 | 61.92 $\pm$ 1.93 | 92.97 $\pm$ 2.02 | 84.28 $\pm$ 4.54 | 146.4 $\to$ 133.6 | 92.92 |
| GnuTLS | Random Walk | 54.89 $\pm$ 6.93 | 33.00 $\pm$ 2.45 | 13.88 $\pm$ 0.43 | 24.34 $\pm$ 1.41 | 30.74 $\pm$ 2.12 | 0.64 $\pm$ 0.76 | 109.8 $\to$ 106.4 | 30.74 |
| GnuTLS | Pure GA | 40.22 $\pm$ 8.30 | 20.70 $\pm$ 3.50 | 9.33 $\pm$ 0.62 | 16.29 $\pm$ 2.11 | 19.69 $\pm$ 3.33 | 0.45 $\pm$ 0.93 | 53.5 $\to$ **39.5** | 19.69 |
| GnuTLS | Q-Learning | 86.22 $\pm$ 8.01 | 63.76 $\pm$ 3.63 | 19.67 $\pm$ 0.44 | 35.18 $\pm$ 1.43 | 61.49 $\pm$ 3.43 | 22.74 $\pm$ 5.42 | 142.9 $\to$ 138.0 | 61.49 |
| GnuTLS | Q-GA-Seed | 62.67 $\pm$ 11.82 | 38.85 $\pm$ 3.16 | 13.71 $\pm$ 0.57 | 28.53 $\pm$ 1.77 | 36.95 $\pm$ 2.92 | 4.07 $\pm$ 4.12 | 90.3 $\to$ 85.0 | 36.95 |
| GnuTLS | Q-GA-Mut | **93.33 $\pm$ 6.78** | **81.50 $\pm$ 4.35** | **21.91 $\pm$ 0.39** | **42.08 $\pm$ 2.20** | **79.28 $\pm$ 4.07** | **65.81 $\pm$ 7.43** | 148.5 $\to$ 143.2 | 79.28 |
| GnuTLS | Q-GA-NoCross | 90.44 $\pm$ 7.15 | 76.61 $\pm$ 4.62 | 21.33 $\pm$ 0.48 | 38.29 $\pm$ 1.96 | 74.44 $\pm$ 4.40 | 57.93 $\pm$ 9.21 | 147.3 $\to$ 142.5 | 74.44 |
| GnuTLS | Q-GA | 90.22 $\pm$ 6.72 | 76.98 $\pm$ 4.21 | 21.44 $\pm$ 0.46 | 38.40 $\pm$ 1.77 | 74.89 $\pm$ 3.95 | 58.01 $\pm$ 8.35 | 147.2 $\to$ 142.4 | 74.89 |
| GnuTLS | Q-GA-Adap | 90.22 $\pm$ 6.72 | 78.67 $\pm$ 3.50 | 21.86 $\pm$ 0.29 | 40.61 $\pm$ 1.56 | 76.60 $\pm$ 3.22 | 61.03 $\pm$ 6.44 | 148.5 $\to$ 143.8 | 76.60 |
| ActiveMQ | Random Walk | **100.00 $\pm$ 0.00** | 95.68 $\pm$ 1.29 | 60.76 $\pm$ 1.61 | **82.24 $\pm$ 2.32** | 92.78 $\pm$ 1.29 | 82.93 $\pm$ 3.13 | 140.5 $\to$ 125.2 | 92.77 |
| ActiveMQ | Pure GA | **100.00 $\pm$ 0.00** | 94.34 $\pm$ 2.80 | 54.47 $\pm$ 2.35 | 79.48 $\pm$ 3.66 | 91.02 $\pm$ 2.86 | 79.33 $\pm$ 6.48 | 139.2 $\to$ 125.3 | 90.99 |
| ActiveMQ | Q-Learning | **100.00 $\pm$ 0.00** | **96.13 $\pm$ 1.49** | **61.07 $\pm$ 0.88** | 65.63 $\pm$ 1.78 | **94.50 $\pm$ 1.48** | **86.87 $\pm$ 3.63** | 149.9 $\to$ 138.4 | 94.46 |
| ActiveMQ | Q-GA-Seed | **100.00 $\pm$ 0.00** | 93.21 $\pm$ 2.89 | 55.38 $\pm$ 2.04 | 65.76 $\pm$ 2.58 | 90.42 $\pm$ 3.01 | 79.05 $\pm$ 6.68 | 144.0 $\to$ 128.8 | 90.36 |
| ActiveMQ | Q-GA-Mut | 99.26 $\pm$ 1.92 | 81.79 $\pm$ 2.82 | 44.46 $\pm$ 1.67 | 55.13 $\pm$ 2.63 | 79.76 $\pm$ 2.78 | 62.40 $\pm$ 8.19 | 140.7 $\to$ **117.9** | 79.69 |
| ActiveMQ | Q-GA-NoCross | **100.00 $\pm$ 0.00** | 89.71 $\pm$ 3.12 | 50.50 $\pm$ 2.22 | 63.15 $\pm$ 2.36 | 87.66 $\pm$ 3.18 | 73.51 $\pm$ 6.44 | 140.7 $\to$ 126.5 | 87.60 |
| ActiveMQ | Q-GA | **100.00 $\pm$ 0.00** | 91.17 $\pm$ 3.19 | 53.30 $\pm$ 1.80 | 63.62 $\pm$ 2.11 | 89.34 $\pm$ 3.07 | 76.96 $\pm$ 7.09 | 145.0 $\to$ 130.9 | 89.28 |
| ActiveMQ | Q-GA-Adap | **100.00 $\pm$ 0.00** | 94.57 $\pm$ 1.66 | 58.13 $\pm$ 0.98 | 65.42 $\pm$ 1.78 | 92.86 $\pm$ 1.67 | 83.30 $\pm$ 4.05 | 147.7 $\to$ 136.3 | 92.80 |
| Dropbear | Random Walk | 28.57 $\pm$ 5.16 | 23.16 $\pm$ 1.34 | 16.10 $\pm$ 0.30 | 20.56 $\pm$ 1.18 | 22.17 $\pm$ 1.25 | 0.67 $\pm$ 0.83 | 115.1 $\to$ 99.7 | 22.17 |
| Dropbear | Pure GA | 30.00 $\pm$ 9.20 | 22.58 $\pm$ 4.33 | 12.93 $\pm$ 1.19 | 18.79 $\pm$ 2.27 | 21.34 $\pm$ 3.96 | 1.71 $\pm$ 3.16 | 91.3 $\to$ **61.5** | 21.33 |
| Dropbear | Q-Learning | 70.32 $\pm$ 7.47 | 47.75 $\pm$ 2.62 | 22.10 $\pm$ 0.70 | 26.06 $\pm$ 1.14 | 44.54 $\pm$ 2.26 | 26.01 $\pm$ 3.01 | 145.9 $\to$ 129.2 | 44.52 |
| Dropbear | Q-GA-Seed | 37.62 $\pm$ 10.34 | 27.36 $\pm$ 4.70 | 15.81 $\pm$ 1.03 | 20.87 $\pm$ 1.61 | 26.08 $\pm$ 4.29 | 4.34 $\pm$ 4.67 | 106.7 $\to$ 86.0 | 26.07 |
| Dropbear | Q-GA-Mut | 68.41 $\pm$ 9.48 | 48.11 $\pm$ 3.32 | 20.98 $\pm$ 0.79 | 25.13 $\pm$ 1.57 | 44.39 $\pm$ 2.89 | 26.63 $\pm$ 3.94 | 146.2 $\to$ 123.3 | 44.37 |
| Dropbear | Q-GA-NoCross | 73.33 $\pm$ 8.72 | 52.30 $\pm$ 3.76 | 22.09 $\pm$ 0.78 | 27.42 $\pm$ 1.30 | 48.01 $\pm$ 3.30 | 31.27 $\pm$ 4.67 | 146.7 $\to$ 130.8 | 47.99 |
| Dropbear | Q-GA | **76.19 $\pm$ 9.10** | **53.70 $\pm$ 4.27** | **22.70 $\pm$ 0.91** | **27.73 $\pm$ 1.32** | **49.53 $\pm$ 3.84** | **33.36 $\pm$ 5.19** | 147.3 $\to$ 131.8 | 49.52 |
| Dropbear | Q-GA-Adap | 75.87 $\pm$ 9.18 | 51.76 $\pm$ 2.95 | 22.50 $\pm$ 0.52 | 27.04 $\pm$ 1.05 | 47.75 $\pm$ 2.50 | 30.76 $\pm$ 3.45 | 147.5 $\to$ 131.8 | 47.74 |

**TABLE II-B: Structural Coverage, Convergence AUC, Five-Operator MS, Deep-MS, and Offline Compaction on the Three Large Benchmarks ($B = 10,000$, $K = 20$, $n = 30$ seeds)**

| System | Algorithm | SC (%) | TC (%) | TPC (%) | Norm. AUC-TC (%) | MS (%) | Deep-MS (%) | Suite $\to$ Comp. | Comp. MS (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenSSH | Random Walk | 29.28 $\pm$ 4.82 | 20.83 $\pm$ 2.03 | 14.00 $\pm$ 0.46 | 17.68 $\pm$ 1.38 | 20.48 $\pm$ 1.92 | 7.15 $\pm$ 2.22 | 197.1 $\to$ **153.8** | 20.48 |
| OpenSSH | Pure GA | 50.36 $\pm$ 8.53 | 36.90 $\pm$ 5.19 | 19.96 $\pm$ 1.91 | 25.40 $\pm$ 3.69 | 35.23 $\pm$ 4.73 | 24.36 $\pm$ 5.52 | 303.5 $\to$ 227.6 | 35.23 |
| OpenSSH | Q-Learning | **88.29 $\pm$ 4.34** | **70.32 $\pm$ 2.05** | **36.48 $\pm$ 0.67** | **41.46 $\pm$ 1.13** | **68.22 $\pm$ 1.90** | **62.88 $\pm$ 2.22** | 455.2 $\to$ 406.1 | 68.21 |
| OpenSSH | Q-GA-Seed | 70.81 $\pm$ 8.79 | 51.36 $\pm$ 6.74 | 28.34 $\pm$ 2.40 | 36.45 $\pm$ 2.11 | 49.22 $\pm$ 6.00 | 40.69 $\pm$ 7.00 | 378.0 $\to$ 321.7 | 49.22 |
| OpenSSH | Q-GA-Mut | 80.00 $\pm$ 6.83 | 61.92 $\pm$ 4.81 | 29.89 $\pm$ 2.33 | 36.91 $\pm$ 2.16 | 59.72 $\pm$ 4.77 | 52.96 $\pm$ 5.57 | 455.5 $\to$ 368.6 | 59.70 |
| OpenSSH | Q-GA-NoCross | 86.94 $\pm$ 6.77 | 66.77 $\pm$ 4.46 | 32.34 $\pm$ 1.57 | 40.69 $\pm$ 1.58 | 64.23 $\pm$ 4.28 | 58.23 $\pm$ 5.00 | 449.8 $\to$ 382.2 | 64.21 |
| OpenSSH | Q-GA | 87.66 $\pm$ 5.71 | 68.53 $\pm$ 4.01 | 34.26 $\pm$ 1.51 | 41.28 $\pm$ 1.33 | 66.27 $\pm$ 3.75 | 60.60 $\pm$ 4.38 | 462.9 $\to$ 396.3 | 66.25 |
| OpenSSH | Q-GA-Adap | 85.95 $\pm$ 6.24 | 67.65 $\pm$ 5.45 | 32.85 $\pm$ 2.41 | 40.86 $\pm$ 2.03 | 65.23 $\pm$ 5.47 | 59.39 $\pm$ 6.39 | 460.7 $\to$ 388.4 | 65.21 |
| TCP_Linux | Random Walk | 50.17 $\pm$ 5.50 | 29.28 $\pm$ 1.94 | 11.48 $\pm$ 0.44 | 21.67 $\pm$ 1.56 | 23.70 $\pm$ 1.63 | 15.71 $\pm$ 1.77 | 184.4 $\to$ **137.9** | 23.69 |
| TCP_Linux | Pure GA | 73.04 $\pm$ 6.17 | 47.30 $\pm$ 5.09 | 18.91 $\pm$ 1.97 | 31.27 $\pm$ 3.94 | 38.76 $\pm$ 4.78 | 32.30 $\pm$ 5.26 | 365.2 $\to$ 293.1 | 38.74 |
| TCP_Linux | Q-Learning | **87.37 $\pm$ 3.49** | **65.66 $\pm$ 1.69** | **30.96 $\pm$ 0.47** | **38.89 $\pm$ 1.07** | **60.29 $\pm$ 1.55** | **56.08 $\pm$ 1.72** | 486.8 $\to$ 454.1 | 60.24 |
| TCP_Linux | Q-GA-Seed | 80.47 $\pm$ 5.41 | 55.53 $\pm$ 4.15 | 24.94 $\pm$ 1.13 | 36.12 $\pm$ 1.49 | 48.22 $\pm$ 3.68 | 42.74 $\pm$ 4.07 | 433.7 $\to$ 374.2 | 48.18 |
| TCP_Linux | Q-GA-Mut | 74.68 $\pm$ 7.38 | 50.03 $\pm$ 5.27 | 21.59 $\pm$ 2.21 | 28.86 $\pm$ 2.89 | 44.68 $\pm$ 5.12 | 39.12 $\pm$ 5.62 | 464.1 $\to$ 387.0 | 44.59 |
| TCP_Linux | Q-GA-NoCross | 83.57 $\pm$ 4.80 | 58.69 $\pm$ 2.69 | 25.68 $\pm$ 1.13 | 36.55 $\pm$ 1.03 | 52.65 $\pm$ 2.56 | 47.69 $\pm$ 2.81 | 466.3 $\to$ 414.2 | 52.54 |
| TCP_Linux | Q-GA | 82.57 $\pm$ 5.92 | 59.34 $\pm$ 3.47 | 26.54 $\pm$ 1.18 | 37.00 $\pm$ 1.51 | 53.51 $\pm$ 3.28 | 48.61 $\pm$ 3.64 | 474.0 $\to$ 423.5 | 53.44 |
| TCP_Linux | Q-GA-Adap | 85.44 $\pm$ 4.94 | 62.85 $\pm$ 3.25 | 28.84 $\pm$ 1.31 | 38.30 $\pm$ 1.56 | 57.27 $\pm$ 2.93 | 52.75 $\pm$ 3.22 | 481.0 $\to$ 442.5 | 57.22 |
| BitVise2 | Random Walk | 13.69 $\pm$ 2.20 | 11.68 $\pm$ 0.66 | 7.24 $\pm$ 0.38 | 10.06 $\pm$ 0.66 | 11.56 $\pm$ 0.61 | 1.53 $\pm$ 0.47 | 220.9 $\to$ 188.7 | 11.56 |
| BitVise2 | Pure GA | 19.44 $\pm$ 10.38 | 13.70 $\pm$ 4.32 | 8.16 $\pm$ 0.85 | 9.94 $\pm$ 1.87 | 13.44 $\pm$ 4.00 | 3.87 $\pm$ 4.05 | 263.6 $\to$ **178.2** | 13.43 |
| BitVise2 | Q-Learning | 65.10 $\pm$ 6.07 | 40.54 $\pm$ 1.68 | 16.57 $\pm$ 0.34 | 21.63 $\pm$ 0.94 | 39.14 $\pm$ 1.52 | 31.47 $\pm$ 1.71 | 452.7 $\to$ 414.2 | 39.14 |
| BitVise2 | Q-GA-Seed | 44.80 $\pm$ 12.71 | 26.86 $\pm$ 6.63 | 12.07 $\pm$ 1.35 | 18.02 $\pm$ 2.16 | 25.85 $\pm$ 6.07 | 16.50 $\pm$ 6.84 | 347.2 $\to$ 300.0 | 25.85 |
| BitVise2 | Q-GA-Mut | 70.00 $\pm$ 8.11 | 43.80 $\pm$ 3.58 | 15.81 $\pm$ 0.91 | 22.47 $\pm$ 1.77 | 41.68 $\pm$ 3.51 | 34.51 $\pm$ 4.07 | 472.5 $\to$ 392.4 | 41.66 |
| BitVise2 | Q-GA-NoCross | 70.56 $\pm$ 7.65 | 44.09 $\pm$ 3.40 | 16.06 $\pm$ 0.80 | 22.55 $\pm$ 1.28 | 41.77 $\pm$ 3.34 | 34.43 $\pm$ 3.75 | 461.3 $\to$ 406.5 | 41.75 |
| BitVise2 | Q-GA | 73.28 $\pm$ 7.35 | 45.63 $\pm$ 3.70 | **17.12 $\pm$ 0.74** | 22.96 $\pm$ 1.36 | **43.56 $\pm$ 3.50** | **36.46 $\pm$ 3.94** | 474.1 $\to$ 420.4 | 43.55 |
| BitVise2 | Q-GA-Adap | **73.74 $\pm$ 8.93** | **45.76 $\pm$ 4.29** | 16.53 $\pm$ 0.96 | **24.05 $\pm$ 1.78** | 43.52 $\pm$ 3.99 | 36.42 $\pm$ 4.49 | 472.9 $\to$ 410.4 | 43.50 |

*Note: Bold marks the best mean per system (lowest for compacted suite size, highest for all other metrics). Differences quoted in prose are computed from unrounded values and may differ by $\pm 0.01$ from rounded table cells.*

**TABLE III: Two-Sided Mann–Whitney U Test (Global Holm–Bonferroni Adjusted $p_{\text{adj}}$, $m = 672$) and Vargha–Delaney $\hat{A}_{12}$ ($\alpha_{\text{sig}} = 0.05$)**

| System | Comparison ($A$ vs. $B$) | TC: $p_{\text{adj}}$ ($\hat{A}_{12}$) | TPC: $p_{\text{adj}}$ ($\hat{A}_{12}$) | AUC-TC: $p_{\text{adj}}$ ($\hat{A}_{12}$) | MS: $p_{\text{adj}}$ ($\hat{A}_{12}$) | Deep-MS: $p_{\text{adj}}$ ($\hat{A}_{12}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TCP_Win8 | Q-GA vs. Random Walk | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| TCP_Win8 | Q-GA vs. Pure GA | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.992, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| TCP_Win8 | Q-GA vs. Q-Learning | 1.000 (0.548, tie) | 0.051 (0.227, tie) | 1.000 (0.498, tie) | 1.000 (0.464, tie) | 1.000 (0.519, tie) |
| TCP_Win8 | Q-GA vs. Q-GA-Seed | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.996, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| TCP_Win8 | Q-GA vs. Q-GA-Mut | 0.085 (0.760, tie) | $< 0.001$ (0.888, A) | $< 0.001$ (0.918, A) | 0.079 (0.764, tie) | 0.077 (0.764, tie) |
| TCP_Win8 | Q-GA vs. Q-GA-NoCross | 1.000 (0.523, tie) | 1.000 (0.697, tie) | 1.000 (0.526, tie) | 1.000 (0.512, tie) | 1.000 (0.514, tie) |
| TCP_Win8 | Q-GA-Adap vs. Q-Learning | 1.000 (0.502, tie) | 1.000 (0.376, tie) | 1.000 (0.499, tie) | 1.000 (0.470, tie) | 1.000 (0.477, tie) |
| TCP_Win8 | Q-GA-Adap vs. Q-GA | 1.000 (0.457, tie) | 1.000 (0.688, tie) | 1.000 (0.506, tie) | 1.000 (0.502, tie) | 1.000 (0.466, tie) |
| GnuTLS | Q-GA vs. Random Walk | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| GnuTLS | Q-GA vs. Pure GA | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| GnuTLS | Q-GA vs. Q-Learning | $< 0.001$ (0.999, A) | $< 0.001$ (0.998, A) | $< 0.001$ (0.923, A) | $< 0.001$ (0.999, A) | $< 0.001$ (1.000, A) |
| GnuTLS | Q-GA vs. Q-GA-Seed | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| GnuTLS | Q-GA vs. Q-GA-Mut | 0.030 (0.216, B) | 0.014 (0.201, B) | $< 0.001$ (0.100, B) | 0.020 (0.207, B) | 0.063 (0.231, tie) |
| GnuTLS | Q-GA vs. Q-GA-NoCross | 1.000 (0.523, tie) | 1.000 (0.569, tie) | 1.000 (0.521, tie) | 1.000 (0.524, tie) | 1.000 (0.491, tie) |
| GnuTLS | Q-GA-Adap vs. Q-Learning | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.991, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| GnuTLS | Q-GA-Adap vs. Q-GA | 1.000 (0.650, tie) | 0.025 (0.788, A) | 0.002 (0.832, A) | 1.000 (0.670, tie) | 1.000 (0.627, tie) |
| ActiveMQ | Q-GA vs. Random Walk | $< 0.001$ (0.088, B) | $< 0.001$ (0.000, B) | $< 0.001$ (0.000, B) | $< 0.001$ (0.142, B) | 0.035 (0.219, B) |
| ActiveMQ | Q-GA vs. Pure GA | 0.065 (0.233, tie) | 1.000 (0.354, tie) | $< 0.001$ (0.000, B) | 1.000 (0.347, tie) | 1.000 (0.406, tie) |
| ActiveMQ | Q-GA vs. Q-Learning | $< 0.001$ (0.071, B) | $< 0.001$ (0.000, B) | 0.085 (0.238, tie) | $< 0.001$ (0.050, B) | $< 0.001$ (0.094, B) |
| ActiveMQ | Q-GA vs. Q-GA-Seed | 1.000 (0.298, tie) | 0.015 (0.202, B) | 0.330 (0.269, tie) | 1.000 (0.383, tie) | 1.000 (0.392, tie) |
| ActiveMQ | Q-GA vs. Q-GA-Mut | $< 0.001$ (0.986, A) | $< 0.001$ (0.999, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.990, A) | $< 0.001$ (0.907, A) |
| ActiveMQ | Q-GA vs. Q-GA-NoCross | 1.000 (0.629, tie) | $< 0.001$ (0.849, A) | 1.000 (0.564, tie) | 1.000 (0.643, tie) | 1.000 (0.649, tie) |
| ActiveMQ | Q-GA-Adap vs. Q-Learning | 0.062 (0.233, tie) | $< 0.001$ (0.006, B) | 1.000 (0.453, tie) | 0.040 (0.222, B) | 0.165 (0.252, tie) |
| ActiveMQ | Q-GA-Adap vs. Q-GA | 0.002 (0.829, A) | $< 0.001$ (0.999, A) | 0.219 (0.741, tie) | $< 0.001$ (0.848, A) | 0.036 (0.781, A) |
| Dropbear | Q-GA vs. Random Walk | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| Dropbear | Q-GA vs. Pure GA | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.998, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| Dropbear | Q-GA vs. Q-Learning | $< 0.001$ (0.892, A) | 0.085 (0.762, tie) | 0.001 (0.843, A) | $< 0.001$ (0.882, A) | $< 0.001$ (0.889, A) |
| Dropbear | Q-GA vs. Q-GA-Seed | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.999, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| Dropbear | Q-GA vs. Q-GA-Mut | $< 0.001$ (0.876, A) | $< 0.001$ (0.918, A) | $< 0.001$ (0.902, A) | $< 0.001$ (0.879, A) | $< 0.001$ (0.858, A) |
| Dropbear | Q-GA vs. Q-GA-NoCross | 1.000 (0.621, tie) | 0.593 (0.717, tie) | 1.000 (0.563, tie) | 1.000 (0.656, tie) | 1.000 (0.646, tie) |
| Dropbear | Q-GA-Adap vs. Q-Learning | $< 0.001$ (0.872, A) | 0.214 (0.742, tie) | 0.219 (0.741, tie) | $< 0.001$ (0.852, A) | $< 0.001$ (0.876, A) |
| Dropbear | Q-GA-Adap vs. Q-GA | 0.663 (0.286, tie) | 1.000 (0.389, tie) | 1.000 (0.302, tie) | 0.593 (0.283, tie) | 0.545 (0.281, tie) |
| OpenSSH | Q-GA vs. Random Walk | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| OpenSSH | Q-GA vs. Pure GA | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| OpenSSH | Q-GA vs. Q-Learning | 1.000 (0.352, tie) | $< 0.001$ (0.077, B) | 1.000 (0.484, tie) | 1.000 (0.322, tie) | 1.000 (0.322, tie) |
| OpenSSH | Q-GA vs. Q-GA-Seed | $< 0.001$ (0.972, A) | $< 0.001$ (0.979, A) | $< 0.001$ (0.970, A) | $< 0.001$ (0.984, A) | $< 0.001$ (0.984, A) |
| OpenSSH | Q-GA vs. Q-GA-Mut | $< 0.001$ (0.857, A) | $< 0.001$ (0.962, A) | $< 0.001$ (0.967, A) | $< 0.001$ (0.866, A) | $< 0.001$ (0.866, A) |
| OpenSSH | Q-GA vs. Q-GA-NoCross | 1.000 (0.608, tie) | 0.009 (0.808, A) | 1.000 (0.598, tie) | 1.000 (0.624, tie) | 1.000 (0.624, tie) |
| OpenSSH | Q-GA-Adap vs. Q-Learning | 1.000 (0.381, tie) | $< 0.001$ (0.032, B) | 1.000 (0.416, tie) | 1.000 (0.373, tie) | 1.000 (0.372, tie) |
| OpenSSH | Q-GA-Adap vs. Q-GA | 1.000 (0.484, tie) | 1.000 (0.331, tie) | 1.000 (0.450, tie) | 1.000 (0.472, tie) | 1.000 (0.472, tie) |
| TCP_Linux | Q-GA vs. Random Walk | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| TCP_Linux | Q-GA vs. Pure GA | $< 0.001$ (0.979, A) | $< 0.001$ (0.999, A) | $< 0.001$ (0.930, A) | $< 0.001$ (0.990, A) | $< 0.001$ (0.990, A) |
| TCP_Linux | Q-GA vs. Q-Learning | $< 0.001$ (0.039, B) | $< 0.001$ (0.000, B) | 0.001 (0.157, B) | $< 0.001$ (0.027, B) | $< 0.001$ (0.030, B) |
| TCP_Linux | Q-GA vs. Q-GA-Seed | 0.058 (0.771, tie) | $< 0.001$ (0.848, A) | 1.000 (0.662, tie) | $< 0.001$ (0.857, A) | $< 0.001$ (0.859, A) |
| TCP_Linux | Q-GA vs. Q-GA-Mut | $< 0.001$ (0.946, A) | $< 0.001$ (0.987, A) | $< 0.001$ (0.987, A) | $< 0.001$ (0.939, A) | $< 0.001$ (0.936, A) |
| TCP_Linux | Q-GA vs. Q-GA-NoCross | 1.000 (0.566, tie) | 0.162 (0.748, tie) | 1.000 (0.588, tie) | 1.000 (0.593, tie) | 1.000 (0.592, tie) |
| TCP_Linux | Q-GA-Adap vs. Q-Learning | 0.035 (0.219, B) | $< 0.001$ (0.007, B) | 1.000 (0.361, tie) | 0.007 (0.188, B) | 0.007 (0.189, B) |
| TCP_Linux | Q-GA-Adap vs. Q-GA | 0.069 (0.767, tie) | $< 0.001$ (0.920, A) | 0.228 (0.740, tie) | 0.008 (0.811, A) | 0.009 (0.808, A) |
| BitVise2 | Q-GA vs. Random Walk | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| BitVise2 | Q-GA vs. Pure GA | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) | $< 0.001$ (1.000, A) |
| BitVise2 | Q-GA vs. Q-Learning | $< 0.001$ (0.919, A) | 0.008 (0.811, A) | 0.020 (0.792, A) | $< 0.001$ (0.912, A) | $< 0.001$ (0.911, A) |
| BitVise2 | Q-GA vs. Q-GA-Seed | $< 0.001$ (0.992, A) | $< 0.001$ (1.000, A) | $< 0.001$ (0.961, A) | $< 0.001$ (0.993, A) | $< 0.001$ (0.993, A) |
| BitVise2 | Q-GA vs. Q-GA-Mut | 1.000 (0.668, tie) | $< 0.001$ (0.878, A) | 1.000 (0.600, tie) | 1.000 (0.683, tie) | 1.000 (0.674, tie) |
| BitVise2 | Q-GA vs. Q-GA-NoCross | 1.000 (0.626, tie) | $< 0.001$ (0.862, A) | 1.000 (0.572, tie) | 1.000 (0.643, tie) | 1.000 (0.643, tie) |
| BitVise2 | Q-GA-Adap vs. Q-Learning | $< 0.001$ (0.876, A) | 1.000 (0.463, tie) | $< 0.001$ (0.908, A) | 0.002 (0.838, A) | 0.001 (0.839, A) |
| BitVise2 | Q-GA-Adap vs. Q-GA | 1.000 (0.484, tie) | 0.960 (0.296, tie) | 1.000 (0.662, tie) | 1.000 (0.471, tie) | 1.000 (0.472, tie) |

*Note: Letters in parentheses denote the statistically significant winner (`A` for the first method, `B` for the second, or `tie` when $p_{\text{adj}} \ge 0.05$). Higher values win for TC, TPC, AUC-TC, MS, and Deep-MS ($\hat{A}_{12} > 0.5$ favors `A`).*

---

## A. RQ1: Exploration Capability

Across all six non-saturating or trap-prone benchmarks (TCP_Win8, GnuTLS, Dropbear, OpenSSH, TCP_Linux, and BitVise2), both **Q-GA** and **Q-GA-Adap** decisively outperform **Random Walk** and **Pure GA** in TC, TPC, and Norm. AUC-TC ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.930, 1.000]$). On the largest benchmark (**BitVise2**, 66 states, 858 transitions), Q-GA and Q-GA-Adap reach **45.63%** and **45.76%** TC (73.28%–73.74% SC), over **3.3$\times$** Pure GA (13.70%) and **3.9$\times$** Random Walk (11.68%), while significantly outperforming standalone **Q-Learning** (+5.08 / +5.21 pp TC, $p_{\text{adj}} < 0.001$, $\hat{A}_{12} \ge 0.876$; Q-GA also leads TPC at 17.12% vs. 16.57%, $p_{\text{adj}} = 0.008$).

On the two hardest medium-scale protocols (**Dropbear** and **GnuTLS**), Q-GA leads Dropbear (53.70% TC, 22.70% TPC, 27.73% AUC-TC; +5.95 pp TC over Q-Learning, $p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.892$), while Q-GA-Adap leads both hybrids on GnuTLS (78.67% TC, 21.86% TPC, 40.61% AUC-TC; +14.91 pp TC over Q-Learning, $p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 1.000$). On **TCP_Win8**, Q-GA, Q-GA-Adap, and Q-Learning are statistically tied near saturation (97.87%–98.33% TC, 100.00% SC, $p_{\text{adj}} = 1.000$).

Two instructive patterns emerge on the remaining benchmarks. On shallow, reset-rich **ActiveMQ**, fixed $\rho = 0.5$ Q-GA trails Q-Learning (91.17% vs. 96.13% TC, $p_{\text{adj}} < 0.001$); however, **Q-GA-Adap** recovers +3.39 pp TC ($p_{\text{adj}} = 0.002$, $\hat{A}_{12} = 0.829$) and +4.83 pp TPC ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.999$) over Q-GA, becoming **statistically tied with Q-Learning in TC** ($p_{\text{adj}} = 0.062$) and AUC-TC ($p_{\text{adj}} = 1.000$). Conversely, on the two 0-reset large graphs (**OpenSSH-8.8p1** and **TCP_Linux_Server**), single-phase Q-Learning retains a slight lead (statistically tied with Q-GA/Q-GA-Adap in TC/AUC-TC on OpenSSH, $p_{\text{adj}} = 1.000$; ahead on TCP_Linux_Server, where Q-GA-Adap narrows the TC gap from -6.32 to -2.81 pp vs. Q-GA).

**Summary for RQ1:** Q-GA and Q-GA-Adap significantly outperform unguided baselines on 6/7 benchmarks ($p_{\text{adj}} < 0.001$), beat Q-Learning on the three deepest/largest trap-heavy benchmarks (**GnuTLS**, **Dropbear**, and **BitVise2**, +4.01 to +14.91 pp TC), tie Q-Learning on **TCP_Win8** and **OpenSSH** (TC), and eliminate Q-GA's fixed-handover deficit on **ActiveMQ** via adaptive handover (`Q-GA-Adap`).

---

## B. RQ2: Fault Revelation, Deep-MS, MS–TC Correlation, and Suite Compaction

**Five-operator MS and Deep-MS.** Under the expanded 5-operator mutant suite (3,120 to 69,498 valid mutants), Q-GA and Q-GA-Adap significantly outperform Random Walk and Pure GA in both overall MS and Deep-MS on 6/7 benchmarks ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.990, 1.000]$). The separation is sharpest on **Deep-MS (`min_depth >= 5`)**:
- On **GnuTLS**, Q-GA-Adap and Q-GA kill **61.03%** and **58.01%** of deep mutants versus **22.74%** for Q-Learning (**2.68$\times$ / 2.55$\times$**), **0.64%** for Random Walk, and **0.45%** for Pure GA ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 1.000$).
- On **Dropbear**, Q-GA reaches **33.36%** Deep-MS versus **26.01%** for Q-Learning (+7.35 pp, $p_{\text{adj}} < 0.001$), **1.71%** for Pure GA, and **0.67%** for Random Walk.
- On **BitVise2** (61,716 deep mutants), Q-GA and Q-GA-Adap attain **36.46%** and **36.42%** Deep-MS versus **31.47%** for Q-Learning (+4.98 / +4.95 pp, $p_{\text{adj}} < 0.001$ for Q-GA and $p_{\text{adj}} = 0.001$ for Q-GA-Adap), **3.87%** for Pure GA (**9.4$\times$**), and **1.53%** for Random Walk (**23.8$\times$**).

**MS–TC Correlation Analysis.** Across `n = 56` group means (`n = 1,680` runs):
- Overall 5-operator `mutation_score` vs. TC: Pearson **$r = 0.9974$** (`0.9972`), Spearman **$\rho = 0.9959$** (`0.9963`).
- Structural 4-operator `ms_structural` vs. TC: Pearson **$r = 0.9955$** (`0.9948`), Spearman **$\rho = 0.9914$** (`0.9923`).
- Output-label `ms_change_output` vs. TC: Pearson **$r = 1.0000$**, Spearman **$\rho = 1.0000$** — confirming mathematically that on deterministic Mealy machines, changing a transition's output label is detected immediately whenever that transition is executed.
- **Deep-MS (`min_depth >= 5`) vs. TC:** drops noticeably to Pearson **$r = 0.9467$** (`0.9434`) and Spearman **$\rho = 0.9279$** (`0.9339`), demonstrating that Deep-MS captures non-redundant multi-step fault-detection capability beyond single-transition coverage.

**Offline Suite Compaction (`0 env.step()`).** Across all 56 benchmark–algorithm pairs, Greedy Set-Cover compaction reduces test-suite size by **3.10%** (`GnuTLS`, Random Walk: `109.8 -> 106.4`) up to **32.64%** (`Dropbear`, Pure GA: `91.3 -> 61.5`), and reduces `Q-GA` / `Q-GA-Adap` suites by **3.17%–15.69%** (e.g., `Q-GA` up to **14.39%** on `OpenSSH`: `462.9 -> 396.3`, `BitVise2`: `474.1 -> 420.4`, `TCP_Linux`: `474.0 -> 423.5`; `Q-GA-Adap` up to **15.69%** on `OpenSSH`: `460.7 -> 388.4`). Because compaction preserves 100% of covered transitions and transition-pairs, Mutation Score drops by only **0.00 to 0.11 percentage points** across all 56 pairs (at most **0.07 pp** for `Q-GA` / `Q-GA-Adap`).

**Summary for RQ2:** Q-GA and Q-GA-Adap achieve superior fault detection on **GnuTLS**, **Dropbear**, and **BitVise2**, dramatically amplifying **Deep-MS** (up to **2.68$\times$** Q-Learning and **23.8$\times$** Random Walk). While `change_output` correlates perfectly with TC ($r = 1.0000$), `Deep-MS` exhibits meaningfully lower correlation ($r = 0.9467, \rho = 0.9279$). Offline Greedy Set-Cover trims suite sizes by up to **32.64%** while retaining virtually identical MS ($\le 0.11$ pp loss) at zero SUT cost.

---

## C. RQ3: Ablation Study & Adaptive Handover

**Seeding vs. Frontier Mutation.** Across the six deep/large protocols, **Q-GA-Mut** outperforms **Pure GA** significantly, confirming that Q-Guided Frontier Mutation is the primary driver of deep-branch exploration (even leading full-budget **GnuTLS** at **81.50%** TC / **65.81%** Deep-MS). Conversely, **Q-GA-Seed** prevents cold-start degradation on reset-rich **ActiveMQ** (93.21% vs. 81.79% for Q-GA-Mut) and boosts full **Q-GA** significantly above both single-component ablations on **Dropbear** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.858, 1.000]$) and **OpenSSH** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.857, 0.984]$).

**Single-Point Crossover (`Q-GA` vs. `Q-GA-NoCross`).** Full **Q-GA** (`p_c = 0.8`) achieves higher mean TC, TPC, AUC-TC, MS, and Deep-MS than **Q-GA-NoCross** (`p_c = 0.0`) on **all 7/7 benchmarks** (`+0.37` to `+1.76` pp TC; `+0.08` to `+3.45` pp Deep-MS; `+0.10` to `+2.81` pp TPC). After strict global Holm–Bonferroni correction ($m = 672$), the **TPC** advantage is statistically significant on **ActiveMQ** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.849$), **OpenSSH-8.8p1** ($p_{\text{adj}} = 0.009$, $\hat{A}_{12} = 0.808$), and **BitVise2** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.862$), whereas TC, MS, and Deep-MS gains show consistent positive effect sizes ($\hat{A}_{12} \in [0.491, 0.656]$) without crossing $p_{\text{adj}} < 0.05$.

**Fixed vs. Adaptive Handover (`Q-GA-Adap` vs. `Q-GA`).** On **ActiveMQ**, `Q-GA-Adap` significantly surpasses fixed-ratio `Q-GA` in TC (`+3.39` pp, $p_{\text{adj}} = 0.002$), TPC (`+4.83` pp, $p_{\text{adj}} < 0.001$), MS (`+3.53` pp, $p_{\text{adj}} < 0.001$), and Deep-MS (`+6.34` pp, $p_{\text{adj}} = 0.036$). On **TCP_Linux_Server**, it significantly lifts TPC (`+2.30` pp, $p_{\text{adj}} < 0.001$), MS (`+3.77` pp, $p_{\text{adj}} = 0.008$), and Deep-MS (`+4.14` pp, $p_{\text{adj}} = 0.009$). On **GnuTLS**, it lifts TPC ($p_{\text{adj}} = 0.025$) and AUC-TC ($p_{\text{adj}} = 0.002$), while remaining statistically indistinguishable from `Q-GA` on **TCP_Win8**, **Dropbear**, **OpenSSH**, and **BitVise2**.

**Summary for RQ3:** Q-Guided Frontier Mutation drives deep exploration, Q-Seeding prevents cold-start loss and synergizes across phases on deep protocols, Single-Point Crossover consistently benefits **TPC** (+0.10 to +2.81 pp, significant on 3/7 benchmarks) with small positive TC/Deep-MS trends, and **Adaptive Handover (`Q-GA-Adap`)** provides the strongest overall robustness by resolving the fixed-ratio bottleneck on **ActiveMQ** and **TCP_Linux_Server** without forfeiting deep-protocol gains on **GnuTLS** and **BitVise2**.
