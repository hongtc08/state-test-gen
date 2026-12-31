# IV. Methodology (Part II: Genetic Algorithm, Q-Guided Frontier Mutation, and Ablation Study)

## A. Individual Encoding and Population Initialization (GA & Q-Seeding)

Consider a deterministic Mealy/FSM model $M = (S, s_0, I, O, \delta, \lambda)$, where $S$ is a finite set of states, $s_0 \in S$ is the initial state, $I$ is a finite set of input events, $O$ is a finite set of observable outputs, $\delta: S \times I \rightharpoonup S$ is the deterministic partial transition function, $\lambda: S \times I \rightharpoonup O$ is the output function, and $E = \{(s, a, \delta(s, a)) \mid (s, a) \in \operatorname{dom}(\delta)\}$ is the set of valid transitions. At each state $s \in S$, the set of valid input events is $A(s) = \{a \in I \mid (s, a) \in \operatorname{dom}(\delta)\}$. A state $s$ with $A(s) = \emptyset$ is a terminal (sink) state.

### Individual Encoding
In the evolutionary search space of the Genetic Algorithm (GA), each individual represents a valid test case as a triple:
$$x = (\mathbf{a}, \mathbf{s}, F(x))$$
where:
- $\mathbf{a} = (a_0, a_1, \dots, a_{L-1}) \in I^L$ is a valid input sequence of variable length $1 \le L \le K$ (with maximum episode length $K = 20$), satisfying $a_t \in A(s_t)$ for all $0 \le t < L$;
- $\mathbf{s} = (s_0, s_1, \dots, s_{L-1}) \in S^L$ is the corresponding state trace immediately prior to each event, satisfying $s_{t+1} = \delta(s_t, a_t)$;
- $F(x) \in \mathbb{R}$ is the fitness score reflecting both exploration discovery and structural transition diversity.

Storing the state trace $\mathbf{s}$ alongside $\mathbf{a}$ enables constant-time lookup of the exact state at every gene position during Q-Guided Frontier Mutation.

### Population Initialization and Q-Seeding Handover
The initial population $P_0$ of size $N$ (default $N = 12$) is constructed according to the algorithm configuration:
1. **Random Initialization (Pure GA and Q-GA-Mut):** Each individual $x \in P_0$ is generated via online environment rollout from an empty candidate sequence $\mathbf{a}_{\text{cand}} = ()$ using Dynamic Repair (Section IV-B), consuming steps from the budget $B$.
2. **Guided Initialization from Phase 1 (Q-GA, Q-GA-Seed, Q-GA-NoCross, and Q-GA-Adap):** In Phase 1 (Q-Seeding), Tabular Q-Learning (Algorithm 1) executes within the budget:
   $$B_1 = \min\!\left(B_{\text{avail}},\, \max\!\left(1,\, \lfloor \rho \cdot B_{\text{avail}} \rfloor\right)\right)$$
   with fixed ratio $\rho = 0.5$ in `Q-GA` ($B_1 = 1{,}500$ when $B = 3{,}000$; $B_1 = 5{,}000$ when $B = 10{,}000$), or dynamically determined within $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$ via the `T1` adaptive handover rule ($W = 200$, $d_W$, $r_{\text{reset}}$) in `Q-GA-Adap`, producing the learned action-value table $Q: S \times I \to \mathbb{R}$ and the union of all Phase 1 episodes and newly collected test-suite cases. Duplicate sequences are deduplicated (retaining the highest recorded episode reward $R_{\text{ep}}$) and ranked in descending lexicographical order of:
   $$\operatorname{rank}(\mathbf{a}) = \left(|U(\mathbf{a})|,\, R_{\text{ep}}(\mathbf{a}),\, |\mathbf{a}|\right)$$
   where $|U(\mathbf{a})|$ is the number of distinct valid transitions traversed by $\mathbf{a}$ on $\delta$, $R_{\text{ep}}(\mathbf{a})$ is the cumulative episode reward, and $|\mathbf{a}|$ is the sequence length. The top $N$ sequences form the seed pool $\mathcal{E}_{\text{seed}}$.

To preserve the entire Phase 2 budget ($B_2 = B - B_1$) for evolutionary search, each sequence $\mathbf{a} \in \mathcal{E}_{\text{seed}}$ is statically reconstructed into an individual $x \in P_0$ on $\delta$ at **zero environment-step cost**, retaining its valid prefix and assigning a baseline structural fitness $F_{\text{struct}}(x) = 0.2 \cdot |U(x)|$. If $|\mathcal{E}_{\text{seed}}| < N$, remaining slots in $P_0$ are filled via online rollout within $B_2$.

---

## B. Static Prefix Tracing and Online Dynamic Repair

On deterministic FSMs where valid events may depend on the current state ($A(s) \subseteq I$), single-point crossover and mutation can invalidate the suffix of a candidate sequence. Executing invalid actions wastes interaction budget on penalized steps ($-0.05$). To prevent invalid executions without spending extra budget, we combine **Static Prefix Tracing** with **Online Dynamic Repair**:

1. **Static Prefix Tracing:** After crossover produces a raw sequence $\mathbf{a}_{\text{raw}}$, the algorithm statically simulates $\mathbf{a}_{\text{raw}}$ on $\delta$ starting from $s_0$ (0 environment steps) to extract the longest valid prefix $\mathbf{a}_{\text{child}}$ and its reference state trace $\mathbf{s}_{\text{ref}}$ prior to mutation. Once mutation modifies gene $i$, the entire suffix after $i$ is explicitly truncated ($\mathbf{a}_{\text{child}} \leftarrow (a_0, \dots, a'_i)$) so that rollout can expand a fresh valid suffix.
2. **Online Dynamic Repair:** When evaluating a candidate sequence $\mathbf{a}_{\text{cand}}$ from $s_0$ for up to $K$ steps ($t = 0, \dots, K-1$, stopping early if $A(s_t) = \emptyset$ or the budget is exhausted), the executed action $a_t$ at state $s_t$ is selected as:
   $$a_t = \begin{cases} a_{\text{cand}, t}, & \text{if } t < |\mathbf{a}_{\text{cand}}| \text{ and } a_{\text{cand}, t} \in A(s_t) \\ \pi_{\text{rep}}(s_t, A(s_t)), & \text{otherwise} \end{cases}$$
   where the repair policy $\pi_{\text{rep}}$ is defined as:
   - For Pure GA and Q-GA-Seed (Q-guidance disabled): uniform random selection $a_t \sim \mathcal{U}(A(s_t))$.
   - For Q-GA and Q-GA-Mut (Q-guidance enabled): $\epsilon_{\text{rep}}$-greedy selection with $\epsilon_{\text{rep}} = 0.2$:
     $$\pi_{\text{rep}}(s_t, A(s_t)) = \begin{cases} a \sim \mathcal{U}(A(s_t)), & \text{with probability } \epsilon_{\text{rep}} = 0.2 \\ a \sim \mathcal{U}\!\left(\arg\max_{a' \in A(s_t)} Q(s_t, a')\right), & \text{with probability } 1 - \epsilon_{\text{rep}} = 0.8 \end{cases}$$

Because $a_t$ is validated and repaired *before* invoking the environment, Dynamic Repair incurs zero extra step overhead and guarantees 100% valid action execution on the original FSM.

---

## C. Structural Fitness, Elite Re-calibration, and Budget Control

### Reward Function and Structural Fitness
At each step $t$, executing $a_t \in A(s_t)$ transitions the FSM to $s_{t+1} = \delta(s_t, a_t)$, forming transition $\tau_t = (s_t, a_t, s_{t+1}) \in E$ and (for $t \ge 1$) transition pair $\pi_t = (\tau_{t-1}, \tau_t)$. Let $E_{\text{vis}}$ and $P_{\text{vis}}$ denote the globally covered transitions and transition pairs prior to step $t$. The environment returns the shaped scalar reward:
$$r_t = \begin{cases} +1.0, & \text{if } \tau_t \notin E_{\text{vis}} \\ +0.5, & \text{if } \tau_t \in E_{\text{vis}} \text{ and } \pi_t \notin P_{\text{vis}} \\ -0.05, & \text{otherwise (repeated or invalid step)} \end{cases}$$

For an individual $x$ completing $L$ steps, let $R_{\text{ep}}(x) = \sum_{t=0}^{L-1} r_t$ be the cumulative episode reward, $U(x) = \{\tau_0, \dots, \tau_{L-1}\}$ be the set of distinct transitions traversed, and $D(x) = \sum_{t=0}^{L-1} \mathbb{I}\!\left[\tau_t \notin E_{\text{vis}}^{(t)} \lor \left(t \ge 1 \land \pi_t \notin P_{\text{vis}}^{(t)}\right)\right]$ be the number of new discoveries in that episode. The **Structural Fitness** is defined as:
$$F(x) = R_{\text{ep}}(x) + 0.2 \cdot |U(x)| + 0.5 \cdot D(x) \tag{2}$$

This formulation mitigates reward depletion in later generations: once shallow branches are saturated and most steps yield $-0.05$, the structural term $0.2 \cdot |U(x)|$ preserves selection pressure toward diverse, non-looping trajectories, while $0.5 \cdot D(x)$ amplifies individuals that uncover new transitions or transition pairs.

### Elite Re-calibration
Because discovery rewards ($+1.0, +0.5$) are granted only once per transition or pair, retaining the historical fitness of early-generation elites would allow shallow first-generation individuals to permanently dominate selection. Therefore, when elites are carried over to the next generation without re-evaluation (0 steps), their fitness is recalibrated to their baseline structural score:
$$F_{\text{struct}}(x) = 0.2 \cdot |U(x)|$$

### Test Suite Collection and Strict Budget Control
Every completed episode is automatically added (deduplicated) to the test suite $T$ if and only if it contributes at least one new transition or transition pair ($D(x) \ge 1$). All algorithms share a hard global budget cap of $\text{total\_steps} \le B$ ($B = 3{,}000$ for the four 13--21-state benchmarks and $B = 10{,}000$ for the three 37--66-state benchmarks); environment resets and static simulations on $\delta$ do not increment $\text{total\_steps}$.

---

## D. Evolutionary Operators and Q-Guided Frontier Mutation

At each generation $g$, the next population $P_{g+1}$ of size $N = 12$ is constructed via four sequential operators:

1. **Elitism:** Copy the top $N_e = 2$ individuals from $P_g$ into $P_{g+1}$ and recalibrate their fitness to $F_{\text{struct}}(x)$ (0 steps).
2. **Tournament Selection:** Sample a subset $\mathcal{C} \subseteq P_g$ of size $k_{\text{tour}} = 3$ without replacement and select $x^* = \arg\max_{x \in \mathcal{C}} F(x)$ as a parent.
3. **Single-Point Crossover:** With probability $p_c = 0.8$ (when $|\mathbf{a}^{(1)}|, |\mathbf{a}^{(2)}| \ge 2$), sample $c \sim \mathcal{U}\{1, \min(|\mathbf{a}^{(1)}|, |\mathbf{a}^{(2)}|) - 1\}$ and form $\mathbf{a}_{\text{raw}} = (\mathbf{a}^{(1)}_{0:c} \mathbin{\|} \mathbf{a}^{(2)}_{c:})[0:K]$; otherwise copy $\mathbf{a}_{\text{raw}} = \mathbf{a}^{(1)}$. Apply Static Prefix Tracing on $\delta$ to obtain $\mathbf{a}_{\text{child}}$ and $\mathbf{s}_{\text{ref}}$.
4. **Q-Guided Frontier Mutation and Online Q-Update:** With probability $p_m = 1.0$ (when $|\mathbf{a}_{\text{child}}| > 0$, following high individual-level mutation practice in SBST \cite{turlea2019testing}), let $A'(s_t) = A(s_t) \setminus \{a_{\text{child}, t}\}$ if $|A(s_t)| > 1$, else $A(s_t)$, for each position $t$ with state $s_t = s_{\text{ref}, t}$.
   - In Pure GA and Q-GA-Seed, the mutation index $i \sim \mathcal{U}\{0, |\mathbf{a}_{\text{child}}| - 1\}$ and replacement action $a'_i \sim \mathcal{U}(A'(s_i))$ are chosen uniformly at random.
   - In Q-GA and Q-GA-Mut, the algorithm applies **Q-Guided Frontier Mutation**: it scans $\mathbf{s}_{\text{ref}}$ to select a frontier position $i$ whose state holds the highest Q-table potential (i.e., still has unvisited outgoing transitions near the optimistic ceiling $q_{\text{init}} = 2.0$, breaking ties uniformly at random):
     $$i \sim \mathcal{U}\!\left(\arg\max_{0 \le t < |\mathbf{a}_{\text{child}}|} \max_{a \in A'(s_t)} Q(s_t, a)\right)$$
     and then greedily selects the replacement action (breaking ties uniformly):
     $$a'_i \sim \mathcal{U}\!\left(\arg\max_{a \in A'(s_i)} Q(s_i, a)\right)$$
     where unvisited $(s, a)$ pairs default to Optimistic Initial Values $Q(s, a) = q_{\text{init}} = 2.0$ \cite{sutton2018reinforcement}. After setting $a_{\text{child}, i} \leftarrow a'_i$, the suffix after $i$ is truncated ($\mathbf{a}_{\text{child}} \leftarrow \mathbf{a}_{\text{child}}[0:i+1]$) for Dynamic Repair during rollout.
   - Concurrently, at every interaction step $(s_t, a_t, r_t, s_{t+1})$ during evaluation of Q-GA and Q-GA-Mut, the Q-table is updated online via the Bellman rule:
     $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$
     with $\alpha = 0.5$, $\gamma = 0.9$, optimistic lookup default $q_{\text{init}} = 2.0$, and terminal boundary $0.0$ when $A(s_{t+1}) = \emptyset$.

**Technical Rationale:** Under Optimistic Initial Values ($q_{\text{init}} = 2.0$, $\alpha = 0.5$) \cite{sutton2018reinforcement}, unvisited transitions remain at $2.0$, whereas repeated transitions and reset traps quickly decay below $2.0$ once their one-time discovery reward is exhausted. Selecting the mutation point at the highest-potential frontier state prevents wasting steps replaying saturated prefixes and directs branching immediately toward unexplored regions, while $\epsilon_{\text{rep}}$-greedy Dynamic Repair ($\epsilon_{\text{rep}} = 0.2$) preserves suffix diversity.

### Algorithm 2: Q-Learning Guided Genetic Algorithm (Q-GA)

```text
Algorithm 2: Q-Learning Guided Genetic Algorithm (Q-GA)
--------------------------------------------------------------------------------
Input : Deterministic FSM M = (S, s0, I, O, delta, lambda) with budget B,
        max episode length K, seeding ratio rho, population size N,
        tournament size k_tour, crossover rate p_c, mutation rate p_m,
        elite size N_e, Q-learning params (alpha, gamma, epsilon, q_init),
        ablation flags (use_q_seeding, use_q_mutation, adaptive_handover),
        optional T1 adaptive params (rho_min=0.20, rho_max=0.80, W=200, theta_d=0.085, P_pat=2, theta_reset=0.02).
Output: Automatically collected test suite T.

 1: B_avail <- B - total_steps
 2: if use_q_seeding = True then
 3:     if adaptive_handover = True then                                       // Q-GA-Adap (T1)
 4:         B_1_min <- min(B_avail, max(1, floor(rho_min * B_avail)))
 5:         B_1_max <- min(B_avail, max(B_1_min, floor(rho_max * B_avail)))
 6:         (Q, E_raw) <- RunPhase1_QLearning(M, B_1_max, ..., adaptive_handover=True, B_min=B_1_min, W, theta_d, P_pat, theta_reset)
 7:     else                                                                   // fixed-ratio Q-GA
 8:         B_1 <- min(B_avail, max(1, floor(rho * B_avail)))
 9:         (Q, E_raw) <- RunPhase1_QLearning(M, B_1, alpha, gamma, epsilon, q_init) // Algorithm 1
10:     end if
11:     E_seed <- SelectTopRanked(E_raw U NewSuiteCases, N)                    // by (|U|, R_ep, |a|)
12:     P <- { ReconstructStatic(seq, delta) : seq in E_seed }                 // 0 env steps
13: else
14:     P <- empty list
15:     Q <- empty table if use_q_mutation = True else None
16: end if
17: if use_q_mutation = False then
18:     Q <- None                                                                // isolate Q-GA-Seed
19: end if
20: while |P| < N and total_steps < B do                                         // fill remaining slots
21:     x <- EvaluateAndRepair(empty_seq, M, Q, use_q_mutation, alpha, gamma, q_init)
22:     P <- P U {x}
23: end while
24: while total_steps < B and |P| > 0 do
25:     Sort P in descending order of F(x)
26:     P_next <- { (e.a, e.s, 0.2 * |U(e)|) : e in P[0 : N_e] }                 // Elitism (0 steps)
27:     while |P_next| < N and total_steps < B do
28:         p1 <- TournamentSelection(P, k_tour)
29:         p2 <- TournamentSelection(P, k_tour)
30:         if |p1.a| >= 2 and |p2.a| >= 2 and rand() < p_c then
31:             c <- UniformInt(1, min(|p1.a|, |p2.a|) - 1)
32:             a_raw <- (p1.a[0:c] || p2.a[c:])[0:K]
33:         else
34:             a_raw <- Copy(p1.a)
35:         end if
36:         (a_child, s_ref) <- TraceValidPrefix(a_raw, delta)                   // 0 env steps
37:         if |a_child| > 0 and rand() < p_m then
38:             if use_q_mutation = True and Q != None then
39:                 i <- UniformChoice(argmax_{0 <= t < |a_child|} max_{a in A'(s_ref[t])} Q(s_ref[t], a))
40:                 s <- s_ref[i]
41:                 A_cand <- (A(s) \ {a_child[i]}) if |A(s)| > 1 else A(s)
42:                 a_new <- UniformChoice(argmax_{a in A_cand} Q(s, a))         // Q-Guided Frontier Mutation
43:             else
44:                 i <- UniformInt(0, |a_child| - 1)
45:                 s <- s_ref[i]
46:                 A_cand <- (A(s) \ {a_child[i]}) if |A(s)| > 1 else A(s)
47:                 a_new <- UniformChoice(A_cand)
48:             end if
49:             a_child <- a_child[0:i] || (a_new)                               // truncate suffix
50:         end if
51:         if total_steps >= B then break
52:         x_child <- EvaluateAndRepair(a_child, M, Q, use_q_mutation, alpha, gamma, q_init)
53:         P_next <- P_next U {x_child}
54:     end while
55:     P <- P_next
56: end while
57: return T
--------------------------------------------------------------------------------
Note: Inside EvaluateAndRepair(a_cand, ...), each step t in [0, K-1] preserves
a_cand[t] if valid at s_t, else applies Dynamic Repair (eps_rep=0.2 greedy on Q
with optimistic default q_init=2.0 if use_q_mutation and Q != None, else uniform
random); updates Q online via Bellman rule whenever Q != None (terminal max_next_q=0.0);
and computes F(x) = R_ep + 0.2|U| + 0.5*D.
```

---

## E. Ablation Study Design (RQ3), Pure GA Validation, and Final Hyperparameters

To isolate the individual contribution and synergy of Q-Seeding (Phase 1), Q-Guided Frontier Mutation with online Q-updates (Phase 2), and Single-Point Crossover (Phase 2), we evaluate eight distinct algorithm configurations under the same fixed interaction budget $B$ ($B = 3{,}000$ for the four original benchmarks and $B = 10{,}000$ for the three large v2 benchmarks, with $K = 20$):

| Configuration | Budget Allocation | Phase 1: Q-Seeding | Phase 2: Crossover ($p_c$) | Phase 2: Q-Guided Frontier Mutation | Online Q-Update (Phase 2) | Role in RQ1--RQ3 |
|---|---|---|---|---|---|---|
| **Random Walk** | 100% Random Walk | No | N/A | No | No | Random baseline (RQ1, RQ2) |
| **Pure GA** | 100% Pure GA ($p_m = 1.0$) | No | Yes ($0.8$) | No | No | Evolutionary baseline (RQ1--RQ3) |
| **Q-Learning** | 100% Q-Learning | N/A | N/A | N/A (100% RL) | N/A | RL baseline (RQ1--RQ3) |
| **Q-GA-Seed** | 50% Phase 1 + 50% Phase 2 | **Yes** | Yes ($0.8$) | No (`q_table=None`) | No | Ablation 1: isolates Q-Seeding (RQ3) |
| **Q-GA-Mut** | 0% Phase 1 + 100% Phase 2 | No | Yes ($0.8$) | **Yes** (from empty $Q$) | **Yes** | Ablation 2: isolates Q-Guided Frontier Mutation (RQ3) |
| **Q-GA-NoCross** | 50% Phase 1 + 50% Phase 2 | **Yes** | **No ($0.0$)** | **Yes** (from Phase 1 $Q$) | **Yes** | Ablation 3: isolates Single-Point Crossover vs. Frontier Mutation (RQ3) |
| **Q-GA** | 50% Phase 1 + 50% Phase 2 | **Yes** | Yes ($0.8$) | **Yes** (from Phase 1 $Q$) | **Yes** | Full fixed-ratio hybrid method (RQ1--RQ3) |
| **Q-GA-Adap** | Adaptive Phase 1 ($[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$, $W = 200$, $d_W$, $r_{\text{reset}}$, `T1`) + Phase 2 | **Yes** (adaptive) | Yes ($0.8$) | **Yes** (from Phase 1 $Q$) | **Yes** | Adaptive handover hybrid variant (v2) |

Across all seven Automata Wiki protocol benchmarks (13--66 states, 1,680 independent runs over 30 random seeds `101--130`, strictly disjoint from the `1--5` tuning seeds \cite{arcuri2011practical}), statistical significance is evaluated using the two-sided Mann--Whitney U test ($\alpha = 0.05$) with global Holm--Bonferroni correction across $m = 672$ primary hypothesis tests ($m = 168$ auxiliary tests for `ms_change_output` and `steps_to_max_cov`) and Vargha--Delaney $\hat{A}_{12}$ effect sizes, including `Deep-MS` (`min_depth_to_kill >= 5`).

### Independent Mutation-Rate Validation for Pure GA (`ga_tuned`)
To address potential hyperparameter-fairness concerns that locking $p_m = 1.0$ could handicap the standalone `Pure GA` baseline, we conducted an independent grid search over $p_m \in \{0.1, 0.2, 0.3, 0.5, 0.8, 1.0\}$ strictly on the disjoint tuning seeds `1--5` across all seven v2 benchmarks ($210$ runs, recorded in `results/tuning_n3_ga_pm.csv`):

| $p_m$ | Mean TC (7 models) | Mean TPC (7 models) | Pooled TC (`mean ± std`) | Pooled TPC (`mean ± std`) | Avg. Suite $\to$ Compacted |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | 29.90% | 12.52% | 29.90% ± 22.79% | 12.52% ± 8.57% | 85.7 $\to$ 63.6 |
| 0.2 | 33.57% | 14.57% | 33.57% ± 24.43% | 14.57% ± 9.61% | 106.6 $\to$ 78.7 |
| 0.3 | 34.83% | 16.23% | 34.83% ± 25.92% | 16.23% ± 11.35% | 118.7 $\to$ 86.5 |
| 0.5 | 38.16% | 18.52% | 38.16% ± 26.38% | 18.52% ± 12.93% | 143.8 $\to$ 105.8 |
| 0.8 | 40.98% | 21.00% | 40.98% ± 27.77% | 21.00% ± 15.00% | 168.8 $\to$ 126.3 |
| **1.0** | **43.22%** | **22.59%** | **43.22% ± 28.03%** | **22.59% ± 15.90%** | **184.6 $\to$ 140.2** |

Pure GA performance increases monotonically with $p_m$, reaching its optimum at $p_m = 1.0$ (ranking first on **7/7** benchmarks for TPC and **4/7** for TC). Because mutation is paired with suffix truncation and Online Dynamic Repair, higher $p_m$ prevents wasting steps replaying identical parent trajectories. Consequently, `ga_tuned` locks $p_m = 1.0$, confirming that the shared `Pure GA` configuration ($p_m = 1.0$) is already optimal for the evolutionary baseline and requires no redundant official runs.

### Post-hoc Greedy Set-Cover Suite Compaction
Because the environment collects every episode that yields at least one new discovery, the raw test suite $T$ approaches the upper bound $B / K$ (e.g., $\approx 150$ test cases at $B = 3{,}000$, or $\approx 470$ at $B = 10{,}000$), accumulating earlier cases whose coverage is subsumed by later trajectories. To reduce suite size without consuming any additional SUT interaction budget, we apply an offline post-processing compaction procedure (`compact_test_suite`, **0 `env.step()` cost**):

1. **Static Coverage Extraction:** Each candidate test case $\mathbf{a}_j \in T$ is statically simulated from $s_0$ on the transition map $\delta$ (stopping if an invalid event is encountered) to compute its covered transition set $U(\mathbf{a}_j)$ and, when `preserve_pairs=True`, its covered transition-pair set $P(\mathbf{a}_j)$. Let $\mathcal{U}_{\text{rem}} = \bigcup_j U(\mathbf{a}_j)$ and $\mathcal{P}_{\text{rem}} = \bigcup_j P(\mathbf{a}_j)$.
2. **Greedy Selection with Deterministic Tie-Breaking:** While $\mathcal{U}_{\text{rem}} \neq \emptyset$ or $\mathcal{P}_{\text{rem}} \neq \emptyset$, select the unused test case $\mathbf{a}_j$ maximizing the uncovered coverage gain:
   $$\operatorname{gain}(\mathbf{a}_j) = |U(\mathbf{a}_j) \cap \mathcal{U}_{\text{rem}}| + |P(\mathbf{a}_j) \cap \mathcal{P}_{\text{rem}}|$$
   breaking ties first in favor of shorter sequence length ($-|\mathbf{a}_j|$) and then earlier index order ($-j$) to guarantee determinism. Add $\mathbf{a}_j$ to $T_{\text{comp}}$ and remove $U(\mathbf{a}_j)$ and $P(\mathbf{a}_j)$ from $\mathcal{U}_{\text{rem}}$ and $\mathcal{P}_{\text{rem}}$.

This procedure guarantees $|T_{\text{comp}}| \le |T|$ while preserving **100%** of the achieved transition and transition-pair coverage at zero online interaction cost.

### Final Locked Hyperparameters

| Symbol | Parameter Description | Locked Value | Configuration Basis |
|---|---|---|---|
| $B$ | Maximum interaction step budget | 3,000 (13--21 states) / 10,000 (37--66 states) | Fixed per benchmark scale |
| $K$ | Maximum test case / episode length | 20 steps | Fixed across all experiments |
| $\rho$ | Phase 1 Q-Seeding budget ratio | 0.5 (`Q-GA`) / $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$ (`Q-GA-Adap`, $W = 200$, $d_W < 0.085$, $r_{\text{reset}} \ge 0.02$, `T1`) | Tuned on disjoint seeds `1--5` |
| $N$ | GA population size | 12 individuals | Tuned on disjoint seeds `1--5` |
| $k_{\text{tour}}$ | Tournament selection size | 3 individuals | Standard GA setting |
| $p_c$ | Single-point crossover rate | 0.8 (`0.0` in `Q-GA-NoCross`) | Standard GA setting / Ablation 3 |
| $p_m$ | Individual-level mutation rate | 1.0 (validated for `Pure GA` too) | Tuned on disjoint seeds `1--5` \cite{turlea2019testing} |
| $N_e$ | Elitism size | 2 individuals | Standard GA setting |
| $\alpha, \gamma, \epsilon, q_{\text{init}}$ | Q-Learning rate, discount, exploration, optimistic init | 0.5, 0.9, 0.2, 2.0 | Synchronized with Q-Learning \cite{sutton2018reinforcement} |
| $\epsilon_{\text{rep}}$ | Exploration rate in Q-guided Dynamic Repair | 0.2 | Synchronized with Phase 1 $\epsilon$ |
