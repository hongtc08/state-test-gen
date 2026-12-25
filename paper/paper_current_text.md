<!-- AUTO-EXTRACTED TEXT MIRROR -->
> **Lưu ý:** File này là bản trích xuất văn bản Markdown tự động từ `paper/paper_final_ieee.docx` (bản cập nhật ngày 25/12/2026) để các thành viên và AI agent dễ đọc, đối chiếu số liệu và rà soát cấu trúc. Bản định dạng gốc chuẩn IEEE nằm ở `paper/paper_final_ieee.docx`.

---

Q-Learning Guided Genetic Algorithm for Automated State-Machine Test Generation Under Fixed Step Budgets

1st Truc Nguyen*
University of Information Technology
Vietnam National University HCMC
Ho Chi Minh City, Vietnam
trucntt@uit.edu.vn

2nd Thao Tien Ha
Dept. of Software Engineering
University of Information Technology - VNU-HCM
Ho Chi Minh City, Vietnam
24521761@gm.uit.edu.vn

3rd Hoan Hai Nguyen
Dept. of Software Engineering
University of Information Technology - VNU-HCM
Ho Chi Minh City, Vietnam
24520437@gm.uit.edu.vn

4th Van Tran Phuong Anh
Dept. of Software Engineering
University of Information Technology - VNU-HCM
Ho Chi Minh City, Vietnam
24521984@gm.uit.edu.vn

5th Chan Hong Tang
Dept. of Software Engineering
University of Information Technology - VNU-HCM
Ho Chi Minh City, Vietnam
24520579@gm.uit.edu.vn

Abstract—Automated grey-box online test generation for deterministic Finite State Machines (FSMs) under bounded execution budgets remains challenging on deep protocols with reset traps. Random Walk decays along deep paths, Pure Genetic Algorithms (Pure GA) break valid suffixes under random initialization and undirected mutation, and standalone Q-Learning lacks sequence-level recombination once discovery rewards deplete. We propose Q-GA, a two-phase hybrid generator pairing Optimistic Q-Learning in Phase 1 (Q-Seeding, 50% budget) with evolutionary search in Phase 2 via Q-Guided Frontier Mutation and Dynamic Repair over a shared Q-table, strictly capping live System Under Test execution at 3,000 steps (maximum length 20). Across four Automata Wiki benchmarks (Dropbear, GnuTLS, TCP, and ActiveMQ) over 30 seeds (720 runs), we evaluate structural coverage, Normalized Area Under the Transition Coverage Curve (Norm. AUC-TC), and black-box Mealy mutation score (1,690 to 5,292 audited non-equivalent mutants) using Holm–Bonferroni corrected Mann–Whitney U tests. On Dropbear, Q-GA ranks first, raising Transition Coverage by 5.95 to 31.12 percentage points, Norm. AUC-TC by 1.67 to 8.94 points, and Mutation Score by 4.40 to 26.36 points over all standalone baselines. On GnuTLS, Q-GA reaches 76.98% coverage and 73.91% mutation score (+13.22 and +13.48 points over Q-Learning), while full-budget Q-GA-Mut reaches 81.50% and 78.24%. Q-GA matches Q-Learning on TCP (98.33% coverage) and ties Pure GA on shallow ActiveMQ (87.30% mutation score), while ablations confirm complementary phase roles.

Index Terms—Finite state machines, model-based testing, Q-Learning, genetic algorithms, mutation testing.

Introduction

Stateful software systems and network or security protocols, such as TCP, TLS, MQTT, and SSH, rely on execution histories in which critical behaviors appear only after long event sequences [1]. Deterministic Finite State Machines (FSMs), particularly Mealy machines, provide a standard formal model for testing such systems [1], [2]. However, covering single transitions guarantees only output-fault detection, whereas exposing state-transfer faults requires exercising multi-step transition pairs followed by distinguishing suffixes [1], [3]. As protocol graphs deepen and introduce reset or connection-closing transitions, manual test design fails to scale, making automated model-based (grey-box) online sequence generation necessary under a bounded SUT execution budget.

Under a tight step budget, standalone exploration strategies exhibit complementary failure modes. Random Walk suffers exponential probability decay along deep paths and repeatedly falls back to the initial state through reset edges. Pure Genetic Algorithms (Pure GA) recombine sequences across generations, but random population initialization and undirected crossover or mutation frequently break valid suffixes on constrained transition graphs. Tabular Q-Learning learns step-level action values, yet under one-time discovery rewards it can stagnate in stale-value loops or fail to recombine long productive sub-sequences once local rewards are exhausted.

Existing work does not adequately resolve online FSM test generation under strict interaction budgets. Classical m-complete conformance methods assume strong structural conditions and grow exponentially on larger models [4], [1], while automata-learning benchmarks evaluate budgets of 104 to 107 steps for full model recovery and leave tight fixed-budget testing open [5]. Search-based FSM studies focus on static guard analysis [6] or offline test-suite reduction [7], and existing Reinforcement Learning (RL) and evolutionary hybrids address continuous control, games, or offline optimization [8], [9], [10] rather than lightweight online sequence generation under a fixed SUT step ceiling (B = 3,000, K = 20).

To address these gaps, we propose Q-GA (Q-Learning Guided Genetic Algorithm), a two-phase hybrid test generator for deterministic FSMs. This paper makes three contributions:

Two-Phase Hybrid Architecture (Q-GA): We couple Optimistic Q-Learning (qinit = 2.0, α = 0.5) in Phase 1 (Q-Seeding, 50% of the budget) with evolutionary search in Phase 2 via Q-Guided Frontier Mutation and Dynamic Repair over the shared online Q-table.

Fair Fixed-Budget Empirical and Mutation Evaluation: We evaluate six algorithms under an identical budget of B = 3,000 interaction steps (K = 20) across four Automata Wiki protocols (TCP, GnuTLS, ActiveMQ, Dropbear) over 30 seeds (101–130), combining structural coverage (SC, TC, TPC), convergence efficiency (Norm. AUC-TC), BFS-audited non-equivalent mutation testing (1,690–5,292 mutants) [11], and two-sided Mann–Whitney U tests with global Holm–Bonferroni correction (m = 140) and Vargha–Delaney Â12 effect sizes [12].

Component-Level Ablation Insights (RQ3): We isolate Q-Seeding (Q-GA-Seed) and Q-Guided Frontier Mutation (Q-GA-Mut) against full Q-GA and Pure GA, showing how both components reinforce each other on deep trap-prone protocols (Dropbear, GnuTLS, TCP) while revealing a budget trade-off on shallow reset-heavy models (ActiveMQ).

Our empirical study answers three research questions:

RQ1 (Exploration Effectiveness): Does Q-GA outperform Random Walk, Pure GA, and standalone Q-Learning in Transition Coverage (TC), Transition-Pair Coverage (TPC), and convergence efficiency measured by Normalized Area Under the Transition Coverage Curve (Norm. AUC-TC) under a fixed SUT execution budget?

RQ2 (Fault-Detection Effectiveness): Does Q-GA achieve a higher Mutation Score (MS) under a black-box Mealy output oracle with acceptable variance, and what test suite size trade-off arises across 30 independent runs?

RQ3 (Ablation Study): How do Phase 1 Q-Seeding (Q-GA-Seed) and Phase 2 Q-Guided Frontier Mutation (Q-GA-Mut) individually contribute to and interact within Q-GA?

Background

This section establishes the formal definitions and algorithmic concepts used throughout the Proposed Methodology (Section IV) and Experimental Setup (Section V): deterministic Mealy machines, tabular Q-Learning, and Genetic Algorithms.

Finite State Machines

In model-based testing, stateful software and communication protocols are commonly modeled as deterministic Finite State Machines (FSMs) in the form of Mealy machines [1]:

M = (S, s0, I, O, δ, λ)

where S is a finite set of states, s0 ∈ S is the initial state, I is a finite input alphabet, and O is a finite output alphabet. The deterministic (possibly partial) transition function δ: S × I ⇀ S defines the set of valid input events at state s as A(s) = {a ∈ I | δ(s, a) is defined}, while the output function λ: S × I ⇀ O maps each valid pair (s, a) to its externally observable response (defaulting to the target state δ(s, a) when explicit output labels are absent).

A test case is a finite input sequence w = (a0, a1, …, aL−1) ∈ IL of length 1 ≤ L ≤ K executed from s0 (with K = 20 in this study), and a test suite T = {w1, w2, …, wm} is a set of collected test cases. Viewing M as a directed graph of transitions E = {(s, a, δ(s, a)) | a ∈ A(s)}, exploration completeness is measured by three structural coverage criteria ordered by strict subsumption (TPC ≻ TC ≻ SC) [1], [2]:

SC(T) = (|Svisited| / |S|) × 100%

TC(T) = (|Evisited| / |E|) × 100%

TPC(T) = (|Pvisited| / |Ppair|) × 100%

where Ppair = {((s1, a1, s2), (s2, a2, s3)) ∈ E × E} denotes all adjacent transition pairs. Because transition coverage alone guarantees only output-fault detection and can miss state-transfer faults [1], [3], fault-detection effectiveness is evaluated via the Mutation Score (MS) over non-equivalent faulty copies (mutants) of M [11].

Reinforcement Learning and Q-Learning

Sequential state-aware (grey-box) online exploration of an FSM can be formulated as an approximate Markov Decision Process (MDP) (S, A, P, R, γ) [13], where states correspond to S, actions at s are valid events A(s) ⊆ I, transitions are deterministic (P(δ(s, a) | s, a) = 1), and γ ∈ [0, 1) is the discount factor. Because cumulative coverage depends on global visitation history rather than st alone, defining values over S acts as a practical MDP approximation that keeps state space linear in |S|.

Model-free tabular Q-Learning [14] maintains an action-value table Q(s, a) updated after each interaction step (st, at, rt, st+1) via Bellman bootstrapping toward immediate reward plus discounted future value. When discovery rewards are one-time and deplete upon revisitation, neutral zero initialization can trap greedy selection on stale positive values; Optimistic Initial Values [13] paired with ε-greedy exploration mitigate this pathology, as formalized in Section IV-B and IV-C.

Genetic Algorithms

A Genetic Algorithm (GA) evolves a population Pg of N candidate individuals over generations, where each individual x encodes a valid input sequence w = (a0, a1, …, aL−1) (1 ≤ L ≤ K), its visited state trace, and a fitness score F(x). Standard evolutionary search initializes P0 via random valid rollouts and iteratively produces offspring through elitism, tournament selection, single-point crossover, and mutation. Because crossover and mutation on an FSM can invalidate downstream events along the state graph, valid-path repair mechanisms are required to maintain feasible sequences during rollout (Section IV-F).

Related Work

Graph Traversal and Model-Based FSM Testing

In deterministic finite state machine (FSM) testing, Rechtberger et al. [2] systematized graph-based coverage criteria into a strict subsumption hierarchy: transition-pair coverage (Edge-Pair / TPC / 1-Switch) subsumes transition coverage (Edge / TC / 0-Switch), which in turn subsumes state coverage (Node / SC), whereas W-method coverage does not subsume TPC. Because covering individual transitions guarantees only output-fault detection and is insufficient when state-transfer faults exist, classical m-complete conformance testing methods—including the W-, Wp-, and HSI-methods—augment test sequences with state-identification suffixes [4], [1], [3]. Even when extended via strong separability to quantitative systems [3], m-complete test suites grow exponentially with the extra-state bound k = m - n and depend on strict formal assumptions.

Empirically, Aichernig et al. [5] benchmarked seven testing algorithms across 153 Automata Wiki Mealy models and exposed clear practical limitations: deterministic W/Wp methods scale poorly on larger models; random testing (random walks and random words) exhibits high variance and severe runtime growth, forcing exclusion on 37 harder models; transition-coverage heuristics degrade on models with sink states; and resource-intensive conformance strategies (including mutation-based testing, transition coverage, and the random Wp-method) were bounded by a 12 GB RAM ceiling under which mutation-based testing performed well on smaller models yet completed an average of 125/153 models when scaling to large models (> 15 states) [5]. Moreover, prior benchmarks primarily measure the minimum budget required for complete model recovery (typically 104 to over 107 steps on medium-to-large models), explicitly leaving online sequence generation under a tight fixed execution budget as an open problem [5].

Search-Based Testing and Genetic Algorithms

To mitigate the combinatorial explosion of classical graph-traversal methods, Search-Based Software Testing (SBST) formulates state-machine testing as an optimization problem, where Genetic Algorithms (GAs) and Multi-Objective Evolutionary Algorithms (MOEAs) are widely adopted. For test sequence generation, Turlea [6] applied NSGA-III to Extended Finite State Machines (EFSMs) to jointly optimize path feasibility, transition coverage (while minimizing redundant transitions), and pairwise test dissimilarity measured via Levenshtein distance. That approach uses an integer encoding based on the least common multiple of state out-degrees and embeds a shortening operator within mutation (using a high individual-level mutation rate of pm = 0.8), evaluated on two EFSMs (the Class II transport protocol with 6 states and 21 transitions, and an ATM model with 10 states and 30 transitions). However, it relies on static structural and guard-dependency analysis rather than online interaction under a tight fixed budget, and it targets neither transition-pair coverage nor fault-detection effectiveness via Mutation Score.

More closely aligned with deterministic FSMs and mutation testing, Benito-Parejo et al. [7] combined mutation testing with NSGA-II (benchmarked against Agglomerative Clustering) to select compact test subsets that minimize total input length while maximizing Mutation Score. Experiments across 9 deterministic FSMs ranging from 400 to 12,800 mutants demonstrated that NSGA-II produces diverse Pareto fronts that substantially outperform random selection. Nevertheless, this framework addresses offline test selection from a pre-existing test pool—requiring a precomputed mutant-killing matrix—and relies on random population initialization, leaving online sequence generation through deep branches unaddressed. From a complementary perspective, Guizzo et al. [15] compared NSGA-II, NSGA-III, and MOEA/D for inferring Deterministic Finite Automaton (DFA) test models from natural-language bug reports across 10 real-world systems, focusing on offline model inference rather than online test sequence generation under strict execution budgets.

Overall, pure GA and MOEA approaches on FSMs face three fundamental bottlenecks: cold-start inefficiency caused by random population initialization, undirected crossover and mutation operators that frequently produce invalid transitions or fall into reset traps, and the absence of step-level learning signals to guide exploration toward rare transitions and uncovered transition pairs.

Reinforcement Learning in Software Testing

To introduce step-level learning signals into state-space exploration, numerous studies have leveraged model-free action-value learning via Q-Learning [14] and exploration–exploitation principles in Reinforcement Learning (RL) [13] to formulate software testing as a sequential decision-making process. In online model-based conformance testing, Veanes et al. [16] modeled the interaction between the tester and the system under test as a 1.5-player game (equivalent to an MDP), recording abstract transition frequencies on a test-trace graph to prioritize least-visited transitions (Least Cost and Randomized Least Cost). However, this heuristic relies on local visit counts rather than long-horizon Bellman value propagation and depends heavily on manually supplied state abstractions.

At the black-box system testing level for graphical user interfaces, Mariani et al. [17] proposed AutoBlackTest, pairing a Q-Learning agent (γ = 0.9, ε-greedy) with a widget-difference reward function to achieve higher statement coverage and more compact test suites than the static two-phase tool GUITAR across four desktop applications. Similarly, Köroğlu et al. [18] developed QBE, using Q-Learning to train transition prioritization matrices that improve activity coverage and crash detection in Android applications. Although these works demonstrate the promise of RL for automated state exploration, they predominantly target GUI event spaces rather than protocol-level deterministic FSMs under a tight fixed interaction budget. In particular, when standalone Q-Learning operates on FSMs with deep branches and reset traps, the depletion of one-time discovery rewards in the latter half of the budget can induce local looping and limit sequence-level recombination diversity.

Research Gap and Positioning of Q-GA

Existing hybrid RL–EA approaches differ substantially in target problem and integration level. Khadka and Tumer [8] combined evolutionary algorithms with policy gradients (ERL) for continuous control, while Zheng et al. [9] applied evolutionary deep reinforcement learning (Wuji) to online game testing with high neural-network training overhead. Within software testing, Bai et al. [19] fused RL and GA for offline test report optimization, whereas Esnaashari and Damia [10] embedded RL as a local-search operator inside a memetic GA to generate numerical test data for path coverage. Consequently, a clear research gap remains: there is no lightweight hybrid framework for online test sequence generation on deterministic FSMs under a strict fixed budget (B = 3,000, K = 20) that directly exploits a tabular Q(s, a) table with Optimistic Initial Values [13] across two coupled layers—Q-Seeding for population initialization and Q-Guided Frontier Mutation with Dynamic Repair—to combine the step-level guidance of Q-Learning with the sequence-level search of GA toward improving transition coverage, transition-pair coverage, and Mutation Score.

Methodology

Approximate MDP Formulation for FSM Exploration

Building on the deterministic Mealy FSM M = (S, s0, I, O, δ, λ), valid input sets A(s), and transition set E from Section II-A, we formulate model-based (grey-box) online test generation under a fixed global SUT execution budget of B = 3,000 interaction steps and a per-episode horizon of K = 20 steps. At each step t ∈ {0, 1, …, K − 1}, the generator observes the current state st ∈ S, queries A(st), executes an action at ∈ A(st) on the environment, and receives the next state st+1 = δ(st, at) and scalar reward rt ∈ R, aiming to maximize structural coverage (TC, TPC), convergence efficiency (Norm. AUC-TC), and black-box output-oracle fault detection (MS). An episode terminates upon reaching K steps, entering a sink state (A(st+1) = ∅), or exhausting the global step budget (total_steps = B), whereas resetting the environment to s0 between episodes incurs zero interaction cost.

Because test generation seeks to maximize cumulative structural coverage across the entire run, the immediate reward rt depends on the global history of previously visited transitions and consecutive transition pairs (Evis, Pvis), which is not encoded directly in st. Augmenting the state space with the subset of visited elements to restore strict Markovian dynamics would induce an exponential state blow-up of O(|S| · 2|E|). Defining the action-value table Q: S × I → R directly over the FSM states S therefore serves as a pragmatic Markov Decision Process (MDP) approximation [13] that keeps space complexity at O(|E|) while providing responsive step-level guidance across the protocol graph.

Depleting Coverage Rewards and Optimistic Initialization

To jointly drive Transition Coverage (TC) and Transition-Pair Coverage (TPC), the environment assigns a three-tier shaped reward to each executed transition τt = (st, at, st+1) ∈ E and (for t ≥ 1) consecutive transition pair πt = (τt−1, τt):

+1.0 if τt ∉ Evis (discovering a previously unvisited transition);

+0.5 if τt ∈ Evis and πt ∉ Pvis (revisiting a known transition that forms a new consecutive transition pair);

-0.05 otherwise (repeating an already covered traversal or attempting an invalid event).

Crucially, this exploration reward is depleting: positive discovery bonuses (+1.0 or +0.5) are granted only once per element, after which subsequent traversals incur -0.05. Under standard zero initialization Q0(s, a) = 0.0 with a conservative learning rate (e.g., α = 0.1), a newly traversed transition acquires a positive estimate (Q(s, a) > 0.0) that exceeds all untried actions (0.0) at the same state, creating a stale positive Q-value trap: greedy exploitation repeatedly re-selects known edges—and if the target state st+1 already carries downstream value V(st+1) > 0.05 / γ ≈ 0.056, the Bellman target -0.05 + γ V(st+1) remains strictly positive, preventing Q(s, a) from ever dropping below 0.0 under greedy selection.

To eliminate this pathology, we adopt Optimistic Initial Values [13] by initializing all valid state-action pairs (s, a) ∈ S × A(s) to Q0(s, a) = qinit = 2.0 (strictly above the maximum immediate reward +1.0), paired with learning rate α = 0.5 and discount factor γ = 0.9. Once an edge's one-time discovery bonus is exhausted, its Bellman target against an unexplored frontier state (V(st+1) = 2.0) drops to -0.05 + 0.9 × 2.0 = 1.75 < 2.0, pulling Q(s, a) below the optimistic ceiling of untried actions within just two revisits.

Worked Example: Suppose initial state s0 has two valid actions A(s0) = {a1, a2}, where δ(s0, a1) = s1 (s1 ≠ s0), assuming s1 retains an untried outgoing action whose downstream value remains fixed at V(s1) = 2.0 before deeper branches from s1 receive new discovery bonuses, while a2 remains untried at Q0(s0, a2) = 2.0:

First traversal (discovery, r = +1.0): Tie-breaking at t = 0 selects a1, discovering τ1 = (s0, a1, s1) ∉ Evis. With Bellman target 1.0 + 0.9 × 2.0 = 2.80 and α = 0.5, the action value updates from Q0(s0, a1) = 2.0 to Q1(s0, a1) = 2.0 + 0.5 × (2.80 - 2.0) = 2.40.

First revisit (r = -0.05): At t = 0 of a subsequent episode (no preceding transition), greedy selection picks a1 (2.40 > 2.00) and incurs r = -0.05. Because the target falls to -0.05 + 0.9 × 2.0 = 1.75 < 2.0, the estimate contracts sharply to Q2(s0, a1) = 2.40 + 0.5 × (1.75 - 2.40) = 2.075.

Second revisit (r = -0.05): One additional revisit at t = 0 updates the estimate to Q3(s0, a1) = 2.075 + 0.5 × (1.75 − 2.075) = 1.9125 < 2.0 = Q0(s0, a2). At the next visit to s0, argmaxa ∈ A(s0) Q(s0, a) switches deterministically to the untried branch a2. (Conversely, when a full multi-step episode discovers a new edge downstream from s1, V(s1) rises temporarily above 2.0—e.g., to 2.40—so Bellman backpropagation keeps -0.05 + 0.9 × 2.40 = 2.11 > 2.0 and delays switching at s0 until the deeper chain saturates, naturally favoring depth-first branch completion.)

Bellman Update Rule and Epsilon-Greedy Exploration

Following each interaction tuple (st, at, rt, st+1), the tabular Q-Learning agent [14] updates its action-value table via (1):

Q(st, at) ← Q(st, at) + α [ rt + γ V(st+1) − Q(st, at) ]

V(st+1) = maxa' ∈ A(st+1) Q(st+1, a'), if A(st+1) ≠ ∅

V(st+1) = 0, if A(st+1) = ∅ (1)

where unvisited valid pairs (s, a) default on lookup to qinit = 2.0, α = 0.5 is the learning rate, γ = 0.9 propagates downstream exploration potential backward from deeper protocol states, and V(st+1) = 0.0 enforces the zero boundary condition at sink states.

At each non-terminal state st (A(st) ≠ ∅), actions are chosen under an ε-greedy policy with ε = 0.2: with probability ε, the agent samples at ~ U(A(st)) uniformly at random to sustain stochastic exploration; with probability 1 − ε = 0.8, it exploits the learned table by sampling uniformly among near-tied maximizers {a ∈ A(st) | maxa' ∈ A(st) Q(st, a') − Q(st, a) < 10−9}.

Algorithm 1 and Phase 1 (Q-Seeding) Handover

Algorithm 1: Tabular Q-Learning (Standalone & Phase 1 Q-Seeding)

Input : Stateful Env wrapping M=(S, s0, I, O, delta, lambda), B_run,

max len K, params (alpha, gamma, epsilon, q_init).

Output: Learned Q-table Q and episodes E_raw (or suite T).

1: target <- min(Env.budget, Env.total_steps + B_run)

2: Q <- empty map (unseen pairs default to q_init); E_raw <- []

3: while Env.total_steps < target do

4: s <- Env.reset() // 0 env steps

5: a_ep <- []; R_ep <- 0.0; U_ep <- {}; prev <- Env.total_steps

6: for t = 0 to K - 1 do

7: if Env.total_steps >= target then break

8: A_valid <- Env.get_valid_actions(s)

9: if A_valid is empty then break

10: if rand() < epsilon then a <- UniformChoice(A_valid)

11: else

12: q_max <- max_{x in A_valid} LookupQ(Q, s, x, q_init)

13: A_best <- {x in A_valid: |LookupQ(Q,s,x,q_init)-q_max|<1e-9}

14: a <- UniformChoice(A_best)

15: end if

16: (s_next, r, done, info) <- Env.step(a) // total_steps += 1

17: A_next <- Env.get_valid_actions(s_next)

18: V_next <- max_{x in A_next} LookupQ(Q,s_next,x,q_init)

if A_next is not empty else 0.0

19: q_old <- LookupQ(Q, s, a, q_init)

20: Q[(s, a)] <- q_old + alpha * (r + gamma * V_next - q_old)

21: Append a to a_ep; R_ep <- R_ep + r; U_ep <- U_ep ∪ {(s,a,s_next)}

22: s <- s_next

23: if done or info.budget_exhausted

or Env.total_steps >= target then break

24: end for

25: if a_ep is not empty then Append (R_ep, |U_ep|, a_ep) to E_raw

26: if Env.total_steps == prev then break

27: end while

28: return (Q, E_raw) // or Env.get_test_suite()->T if standalone

Algorithm 1 serves two unified roles in our experimental framework:

Standalone Q-Learning: Executes across the full interaction budget Brun = B = 3,000 steps and returns the test suite T automatically collected by the environment from all episodes that uncover at least one new transition or transition pair.

Phase 1 – Population Seeding (Q-Seeding in Q-GA and Q-GA-Seed): Executes for B1 = min(Bavail, max(1, ⌊ ρ · Bavail ⌋)) steps with locked seeding ratio ρ = 0.5 (B1 = 1,500 steps when B = 3,000). Upon completion, Algorithm 1 hands over the learned action-value table Q(s, a) and episode trajectory log Eraw directly to Phase 2 (Algorithm 2); Section IV-E details the subsequent lexicographical ranking and zero-cost static reconstruction.

Individual Encoding and Population Initialization (GA & Q-Seeding)

Individual Encoding

In the evolutionary search space of the Genetic Algorithm (GA), each individual represents a valid test case as a triple:

x = (a, s, F(x))

where:

a = (a0, a1, …, aL−1) ∈ IL is a valid input sequence of variable length 1 ≤ L ≤ K (with maximum episode length K = 20), satisfying at ∈ A(st) for all 0 ≤ t < L;

s = (s0, s1, …, sL−1) ∈ SL is the corresponding state trace immediately prior to each event, satisfying st+1 = δ(st, at);

F(x) ∈ R is the fitness score reflecting both exploration discovery and structural transition diversity.

Storing the state trace s alongside a enables constant-time lookup of the exact state at every gene position during Q-Guided Frontier Mutation.

Population Initialization and Q-Seeding Handover

The initial population P0 of size N (default N = 12) is constructed according to the algorithm configuration:

Random Initialization (Pure GA and Q-GA-Mut): Each individual x ∈ P0 is generated via online environment rollout from an empty candidate sequence acand = () using Dynamic Repair (Section IV-F), consuming steps from the budget B.

Guided Initialization from Phase 1 (Q-GA and Q-GA-Seed): In Phase 1 (Q-Seeding), Tabular Q-Learning (Algorithm 1) executes within the budget:

B1 = min(Bavail, max(1, ⌊ ρ · Bavail ⌋))

with default ratio ρ = 0.5 (B1 = 1,500 steps when B = 3,000), producing the learned action-value table Q: S × I → R and the union of all Phase 1 episodes and newly collected test-suite cases. Duplicate sequences are deduplicated (retaining the highest recorded episode reward Rep) and ranked in descending lexicographical order of:

rank(a) = (|U(a)|, Rep(a), |a|)

where |U(a)| is the number of distinct valid transitions traversed by a on δ, Rep(a) is the cumulative episode reward, and |a| is the sequence length. The top N sequences form the seed pool Eseed.

To preserve the entire Phase 2 budget (B2 = B - B1 = 1,500 steps) for evolutionary search, each sequence a ∈ Eseed is statically reconstructed into an individual x ∈ P0 on δ at zero environment-step cost, retaining its valid prefix and assigning a baseline structural fitness Fstruct(x) = 0.2 · |U(x)|. If |Eseed| < N, remaining slots in P0 are filled via online rollout within B2.

Static Prefix Tracing and Online Dynamic Repair

On deterministic FSMs where valid events may depend on the current state (A(s) ⊆ I), single-point crossover and mutation can invalidate the suffix of a candidate sequence. Executing invalid actions wastes interaction budget on penalized steps (-0.05). To prevent invalid executions without spending extra budget, we combine Static Prefix Tracing with Online Dynamic Repair:

Static Prefix Tracing: After crossover produces a raw sequence araw, the algorithm statically simulates araw on δ starting from s0 (0 environment steps) to extract the longest valid prefix achild and its reference state trace sref prior to mutation. Once mutation modifies gene i, the entire suffix after i is explicitly truncated (achild ← (a0, …, a'i)) so that rollout can expand a fresh valid suffix.

Online Dynamic Repair: When evaluating a candidate sequence acand from s0 for up to K steps (t = 0, …, K-1, stopping early if A(st) = ∅ or the budget is exhausted), the executed action at at state st is selected as:

at = { acand,t, if t < |acand| ∧ acand,t ∈ A(st) ;

πrep(st, A(st)), otherwise }

where the repair policy πrep is defined as:

For Pure GA and Q-GA-Seed (Q-guidance disabled): uniform random selection at ~ U(A(st)).

For Q-GA and Q-GA-Mut (Q-guidance enabled): εrep-greedy selection with εrep = 0.2:

πrep(st, A(st)) = { a ~ U(A(st)), with prob. εrep = 0.2 ;

a ~ U(argmaxa' ∈ A(st) Q(st, a')), with prob. 1 − εrep = 0.8 }

Because at is validated and repaired before invoking the environment, Dynamic Repair incurs zero extra step overhead and guarantees 100% valid action execution on the original FSM.

Structural Fitness, Elite Re-calibration, and Budget Control

Reward Function and Structural Fitness

At each step t, executing at ∈ A(st) transitions the FSM to st+1 = δ(st, at), forming transition τt = (st, at, st+1) ∈ E and (for t ≥ 1) transition pair πt = (τt−1, τt), yielding the depleting coverage reward rt defined in Section IV-B.

For an individual x completing L steps, let Rep(x) = Σt=0L−1 rt be the cumulative episode reward, U(x) = {τ0, …, τL−1} be the set of distinct transitions traversed, and D(x) = Σt=0L−1 I[τt ∉ Evis(t) ∨ (t ≥ 1 ∧ πt ∉ Pvis(t))] be the number of new discoveries in that episode. The Structural Fitness is defined as:

F(x) = Rep(x) + 0.2 · |U(x)| + 0.5 · D(x) (2)

This formulation mitigates reward depletion in later generations: once shallow branches are saturated and most steps yield -0.05, the structural term 0.2 · |U(x)| preserves selection pressure toward diverse, non-looping trajectories, while 0.5 · D(x) amplifies individuals that uncover new transitions or transition pairs.

Elite Re-calibration

Because the positive discovery rewards from Section IV-B are granted only once per transition or pair, retaining the historical fitness of early-generation elites would allow shallow first-generation individuals to permanently dominate selection. Therefore, when elites are carried over to the next generation without re-evaluation (0 steps), their fitness is recalibrated to their baseline structural score:

Fstruct(x) = 0.2 · |U(x)|

Test Suite Collection and Strict Budget Control

Every completed episode is automatically added (deduplicated) to the test suite T if and only if it contributes at least one new transition or transition pair (D(x) ≥ 1). All algorithms share a hard global budget cap of total_steps ≤ B = 3,000; environment resets and static simulations on δ do not increment total_steps.

Evolutionary Operators and Q-Guided Frontier Mutation

At each generation g, the next population Pg+1 of size N = 12 is constructed via four sequential operators:

Elitism: Copy the top Ne = 2 individuals from Pg into Pg+1 and recalibrate their fitness to Fstruct(x) (0 steps).

Tournament Selection: Sample a subset C ⊆ Pg of size ktour = 3 without replacement and select x* = argmaxx ∈ C F(x) as a parent.

Single-Point Crossover: With probability pc = 0.8 (when |a(1)|, |a(2)| ≥ 2), sample c ~ U{1, min(|a(1)|, |a(2)|) - 1} and form araw = (a(1)0:c || a(2)c:)[0:K]; otherwise copy araw = a(1). Apply Static Prefix Tracing on δ to obtain achild and sref.

Q-Guided Frontier Mutation and Online Q-Update: With probability pm = 1.0 (tuned on disjoint seeds 1–5 to drive frontier branching in Q-GA, consistent with high individual-level mutation practice in SBST such as pm = 0.8 on EFSMs [6], and held fixed across evolutionary variants for controlled ablation; see Section VII-B), when |achild| > 0, let A'(st) = A(st) ∖ {achild,t} if |A(st)| > 1, else A(st), for each position t with state st = sref,t.

In Pure GA and Q-GA-Seed, the mutation index i ~ U{0, |achild| - 1} and replacement action a'i ~ U(A'(si)) are chosen uniformly at random.

In Q-GA and Q-GA-Mut, the algorithm applies Q-Guided Frontier Mutation: it scans sref to select a frontier position i whose state holds the highest Q-table potential (i.e., still has unvisited outgoing transitions near the optimistic ceiling from Section IV-B, breaking ties uniformly at random):

i ~ U(argmax0 ≤ t < |achild| maxa ∈ A'(st) Q(st, a))

and then greedily selects the replacement action (breaking ties uniformly):

a'i ~ U(argmaxa ∈ A'(si) Q(si, a))

where unvisited (s, a) pairs default to the optimistic initial value qinit from Section IV-B [13]. After setting achild,i ← a'i, the suffix after i is truncated (achild ← achild[0:i+1]) for Dynamic Repair during rollout.

Concurrently, at every interaction step (st, at, rt, st+1) during evaluation of Q-GA and Q-GA-Mut, the shared Q-table is updated online via Eq. (1) using the locked parameters in Table II.

Technical Rationale: Under the optimistic Q-value dynamics of Section IV-B [13], unvisited transitions retain ceiling estimates while repeated edges and reset traps decay rapidly once discovery rewards deplete. Selecting the mutation point at the highest-potential frontier state prevents replaying saturated prefixes and directs branching toward unexplored regions, while εrep-greedy Dynamic Repair (Table II) preserves suffix diversity.

Algorithm 2: Q-Learning Guided Genetic Algorithm (Q-GA)

Input : Env wrapping M=(S,s0,I,O,delta,lambda), budget B, max len K,

ratio rho, pop N, k_tour, p_c, p_m, N_e,

Q-params (alpha, gamma, epsilon, q_init),

ablation flags (use_q_seeding, use_q_mutation).

Output: Automatically collected test suite T.

1: B_avail <- B - Env.total_steps

2: if use_q_seeding = True then

3: B_1 <- min(B_avail, max(1, floor(rho * B_avail)))

4: (Q, E_raw) <- RunPhase1_QLearning(

Env, B_1, K, alpha, gamma, epsilon, q_init) // Alg. 1

5: E_seed <- SelectTopRanked(E_raw ∪ NewSuiteCases, N)

6: P <- { ReconstructStatic(seq, delta) : seq in E_seed } // 0 steps

7: else

8: P <- []; Q <- {} if use_q_mutation else None

9: end if

10: if use_q_mutation = False then Q <- None // isolate Q-GA-Seed

11: while |P| < N and Env.total_steps < B do

12: x <- EvaluateAndRepair([], Env, Q, use_q_mutation, alpha, gamma, q_init)

13: P <- P ∪ {x}

14: end while

15: while Env.total_steps < B and |P| > 0 do

16: Sort P in descending order of F(x)

17: P_next <- {(e.a, e.s, 0.2*|U(e)|) : e in P[0:N_e]} // Elitism

18: while |P_next| < N and Env.total_steps < B do

19: p1 <- TournamentSelection(P, k_tour)

20: p2 <- TournamentSelection(P, k_tour)

21: if |p1.a| >= 2 and |p2.a| >= 2 and rand() < p_c then

22: c <- UniformInt(1, min(|p1.a|, |p2.a|) - 1)

23: a_raw <- (p1.a[0:c] || p2.a[c:])[0:K]

24: else a_raw <- Copy(p1.a)

25: (a_child, s_ref) <- TraceValidPrefix(a_raw, delta) // 0 steps

26: if |a_child| > 0 and rand() < p_m then

27: if use_q_mutation = True and Q != None then

28: i <- UniformChoice(argmax_{0<=t<|a_child|}

max_{a in A'(s_ref[t])} Q(s_ref[t], a))

29: s <- s_ref[i]

30: A_cand <- (A(s)\{a_child[i]}) if |A(s)|>1 else A(s)

31: a_new <- UniformChoice(argmax_{a in A_cand} Q(s, a))

32: else

33: i <- UniformInt(0, |a_child| - 1); s <- s_ref[i]

34: A_cand <- (A(s)\{a_child[i]}) if |A(s)|>1 else A(s)

35: a_new <- UniformChoice(A_cand)

36: end if

37: a_child <- a_child[0:i] || (a_new) // truncate suffix

38: end if

39: if Env.total_steps >= B then break

40: x_child <- EvaluateAndRepair(a_child, Env, Q, use_q_mutation,

alpha, gamma, q_init)

41: P_next <- P_next ∪ {x_child}

42: end while

43: P <- P_next

44: end while

45: return Env.get_test_suite()

Note: EvaluateAndRepair(a_cand, Env, ...) keeps a_cand[t] if valid at

s_t, else applies Dynamic Repair (eps_rep=0.2, greedy Q with q_init=2.0

if use_q_mutation and Q != None, else uniform random), updates Q online

via Bellman rule (1) if Q != None, and sets F(x) = R_ep + 0.2*|U| + 0.5*D.

Ablation Study Design (RQ3) and Final Hyperparameters

To isolate the individual contribution and synergy of Q-Seeding (Phase 1) and Q-Guided Frontier Mutation with online Q-updates (Phase 2), Table I summarizes the six evaluated configurations under the same fixed SUT budget B = 3,000, and Table II lists the locked hyperparameters.

Ablation Study Configurations Under Fixed Budget (B = 3,000)

| Configuration | Budget Allocation (B = 3,000) | Phase 1: Q-Seeding | Phase 2: Q-Guided Frontier Mutation | Online Q-Update (Phase 2) | Role in RQ1–RQ3 |
| --- | --- | --- | --- | --- | --- |
| Random Walk | 100% Random Walk (3,000 steps) | No | No | No | Random baseline (RQ1, RQ2) |
| Pure GA | 100% Pure GA (3,000 steps) | No | No | No | Evolutionary baseline (RQ1–RQ3) |
| Q-Learning | 100% Q-Learning (3,000 steps) | N/A | N/A | N/A (100% RL) | RL baseline (RQ1–RQ3) |
| Q-GA-Seed | 50% Phase 1 (1,500) + 50% Phase 2 (1,500) | Yes | No (without Q-guidance) | No | Ablation 1: isolates Q-Seeding (RQ3) |
| Q-GA-Mut | 0% Phase 1 + 100% Phase 2 (3,000) | No | Yes (from empty Q) | Yes | Ablation 2: isolates Q-Guided Frontier Mutation (RQ3) |
| Q-GA | 50% Phase 1 (1,500) + 50% Phase 2 (1,500) | Yes | Yes (from Phase 1 Q) | Yes | Full proposed hybrid method (RQ1–RQ3) |

Section V details the four protocol benchmarks, black-box mutation oracle, and statistical evaluation protocol used to compare these six configurations.

Final Locked Hyperparameters for Q-GA and Baselines

| Symbol | Parameter Description | Locked Value | Configuration Basis |
| --- | --- | --- | --- |
| B | Maximum interaction step budget | 3,000 steps | Fixed across all experiments |
| K | Maximum test case / episode length | 20 steps | Fixed across all experiments |
| ρ | Phase 1 Q-Seeding budget ratio | 0.5 (50% / 50%) | Tuned on disjoint seeds 1–5 |
| N | GA population size | 12 individuals | Tuned on disjoint seeds 1–5 |
| ktour | Tournament selection size | 3 individuals | Standard GA setting |
| pc | Single-point crossover rate | 0.8 | Standard GA setting |
| pm | Individual-level mutation rate | 1.0 | Tuned on seeds 1–5 (cf. [6]) |
| Ne | Elitism size | 2 individuals | Standard GA setting |
| α, γ, ε, qinit | Q-Learning rate (α), discount (γ), exploration (ε), optimistic init (qinit) | 0.5, 0.9, 0.2, 2.0 | Synchronized with Q-Learning [13] |
| εrep | Exploration rate in Q-guided Dynamic Repair | 0.2 | Synchronized with Phase 1 ε |

Experimental Setup

Benchmark Systems and Experimental Environment

To evaluate external validity on realistic stateful software, we selected four learned Mealy machine benchmarks from Automata Wiki [20] representing distinct industrial protocols: TCP_Windows8_Client (TCP) [21], GnuTLS_3.3.8_client_full (TLS) [22], ActiveMQ__two_client_will_retain (MQTT) [23], and Dropbear-v2020.81 (SSH) [24]. Each Graphviz .dot model was parsed into a unified deterministic JSON representation that separates input / output Mealy labels, preserves explicit initial states (such as state 5 in GnuTLS), and enforces determinism. These four benchmarks span 13 to 21 states and 130 to 252 transitions, combining multi-step protocol flows with reset and session-closing traps so that algorithms differentiate clearly under B = 3,000 steps without saturating immediately or starving. Table III summarizes the structural properties and audited non-equivalent mutant counts for each benchmark.

Benchmark Structural Properties and Audited Mutant Counts (Change-Event = 0, Add-Transition = 0)

| Benchmark System | Protocol | Ref. | \|S\| | \|I\| | \|E\| | \|Ppair\| | BFS Depth | Mutants (CT/DT) | \|Mvalid\| | Dist. Depth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TCP_Windows8_Client (TCP) | TCP | [21] | 13 | 10 | 130 | 1,300 | 4 | 1,560 / 130 | 1,690 | 6 |
| GnuTLS_3.3.8_client_full (GnuTLS) | TLS | [22] | 15 | 12 | 180 | 2,160 | 5 | 2,520 / 180 | 2,700 | 8 |
| ActiveMQ__two_client_will_retain (ActiveMQ) | MQTT | [23] | 18 | 9 | 162 | 1,458 | 5 | 2,754 / 162 | 2,916 | 10 |
| Dropbear-v2020.81 (Dropbear) | SSH | [24] | 21 | 12 | 252 | 3,024 | 8 | 5,040 / 252 | 5,292 | 11 |

Note: BFS Depth denotes the maximum shortest-path state-reachability depth on the original FSM (4, 5, 5, and 8), whereas Dist. Depth denotes the maximum minimum distinguishing-sequence length on the product automaton to kill all valid mutants within K = 20 (6, 8, 10, and 11 steps). CT and DT denote change_target and delete_transition.

All experiments were executed in Python (3.9–3.12) using NumPy, Pandas, SciPy, and Matplotlib on standard Windows personal computers; because evaluation is budgeted strictly by deterministic interaction steps rather than wall-clock time, results are hardware-independent. Six configurations (Random Walk, Pure GA, Q-Learning, Q-GA, Q-GA-Seed, and Q-GA-Mut) are compared under an identical budget of B = 3,000 steps per run, a maximum episode length of K = 20 steps, and convergence logging every 50 steps. Following empirical guidelines for randomized software engineering algorithms [12], each (system, algorithm) pair is executed across n = 30 independent seeds (101–130), kept strictly disjoint from the preliminary seeds (1–5) used for hyperparameter tuning.

System Under Test (SUT) and Mealy Output Oracle

To evaluate the fault-revealing effectiveness of test suites collected from Environment, each generated suite T = {w1, …, wm} is replayed independently against the original model M and each faulty copy (mutant) M' via our black-box SUT oracle module.

Mealy Output Oracle: At each step executing (st, at), if the transition is valid, SUT appends the externally observable output λ(st, at) (falling back to target state δ(st, at) for models without explicit output labels) to the execution trace. Relying on external Mealy outputs rather than exposing internal states requires test cases to append distinguishing suffixes to reveal state-transfer faults that produce identical immediate outputs.

"INVALID" Convention: Whenever an event at ∉ A(st) is undefined at the current state (e.g., on mutants produced by deleting transitions or changing triggering events), SUT keeps the current state unchanged and records "INVALID" in the output trace instead of raising an exception, allowing all behavioral discrepancies to be detected without interrupting evaluation.

FSM Mutation Operators, Equivalence Filtering, and Mutation Score

From the reference model M = (S, s0, I, O, δ, λ), four standard FSM mutation operators are applied [11]: (1) change_target (redirecting a transition to a different state s'' ∈ S ∖ {s'}), (2) delete_transition (removing an existing transition), (3) change_event (replacing the triggering event with an unused event a' ∈ I ∖ A(s) at source state s), and (4) add_transition (inserting an extra transition back to s0 for an undefined pair (s, a)).

A test case w kills mutant M' iff traceM(w) ≠ traceM'(w). Following standard mutation testing guidelines [11], we perform an exact breadth-first search (BFS) over the product automaton (s, s') starting from (s0, s0) along valid input sequences within length K = 20 to identify and exclude equivalent or valid-path unkillable mutants. Because all four official Automata Wiki benchmarks (TCP, GnuTLS, ActiveMQ, and Dropbear) are input-complete Mealy machines (A(s) = I at every state, yielding zero change_event and add_transition mutants), the audit confirms that 100% of generated mutants (1,690, 2,700, 2,916, and 5,292, respectively) are distinguishable within depths 6 to 11 (0 equivalent mutants), as summarized in Table III. Equivalent-mutant filtering was likewise unit-verified on an internal partial-FSM test fixture. Note that the current structural operator suite focuses on state-transfer (change_target) and missing-transition (delete_transition) faults and does not include an explicit change_output operator (discussed in Section VII-B).

The Mutation Score (MS) is then computed over the valid non-equivalent mutant set Mvalid as in (3):

MS(T) = (|{M' ∈ Mvalid | ∃ w ∈ T : traceM(w) ≠ traceM'(w)}|

/ |Mvalid|) × 100% (3)

where T is the generated test suite, w ∈ T is an individual test case, M and M' denote the original model and a distinguishable mutant in Mvalid, and traceM(w) and traceM'(w) denote the observable Mealy output traces produced by SUT on M and M', respectively.

Statistical Evaluation Protocol (30 Seeds, Mann–Whitney U, and Vargha–Delaney Â12)

Following the statistical guidelines of Arcuri and Briand [12], results across the 30 independent runs per configuration (Section V-A) are reported as mean ± standard deviation alongside convergence curves and Mutation Score boxplots. To measure convergence speed and sustained exploration jointly without early-stagnation bias, we compute the Normalized Area Under the Transition Coverage Curve (Norm. AUC-TC, 0–100% scale) via trapezoidal integration divided by B = 3,000. Because coverage is logged at 50-step checkpoints tj = 50j (j = 1, …, 60), we prepend the origin (t0, TC0) = (0, 0) as in (4):

Norm. AUC-TC = (1 / B) Σj=160 (1/2)(TCj−1 + TCj)(tj − tj−1) (4)

Pairwise differences for RQ1–RQ2 (Q-GA against Random Walk, Pure GA, and Q-Learning) and RQ3 (Q-GA against Q-GA-Seed and Q-GA-Mut, plus each variant against Pure GA) are assessed using the two-sided Mann–Whitney U test with global Holm–Bonferroni multiple-testing correction across all m = 140 hypothesis tests (4 benchmarks × 7 comparisons × 5 metrics: TC, TPC, Norm. AUC-TC, MS, and Suite Size) at family-wise significance level αsig = 0.05, paired with the non-parametric Vargha–Delaney Â12 effect size. Higher values indicate better performance for TC, TPC, Norm. AUC-TC, and MS (Â12 > 0.5), whereas lower values indicate greater compactness for Suite Size (Â12 < 0.5). An algorithm is concluded to outperform a baseline only when it achieves both a superior direction and statistical significance after global correction (padj < 0.05).

Results

This section presents the empirical evaluation of our proposed Q-GA approach against five comparison baselines and ablation variants (Random Walk, Pure GA, Q-Learning, Q-GA-Seed, and Q-GA-Mut) across the four official Automata Wiki protocol benchmarks introduced in Table III (TCP, GnuTLS, ActiveMQ, and Dropbear). All statistics are computed directly from the 720 independent experimental runs (30 seeds 101–130 × 6 configurations × 4 systems) under a fixed budget of B = 3,000 env.step() calls and maximum episode length K = 20. Table IV summarizes the mean and standard deviation (mean ± std) of all structural coverage, convergence AUC, fault-detection, and test-suite-size metrics, while Table V reports the two-sided Mann–Whitney U Holm–Bonferroni–adjusted p-values (m = 140, αsig = 0.05) and Vargha–Delaney Â12 effect sizes. Fig. 1 and Fig. 2 visualize the convergence trajectories and Mutation Score distributions across all four systems.

Summary of Structural Coverage, Convergence AUC, Mutation Score, and Suite Size Across 30 Seeds (mean ± std, B = 3,000)

| System | Algorithm | SC (%) | TC (%) | TPC (%) | AUC-TC (%) | MS (%) | Suite Size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TCP | Random Walk | 88.72 ± 6.30 | 62.87 ± 4.19 | 33.52 ± 1.60 | 49.55 ± 3.68 | 54.34 ± 3.43 | 88.63 ± 4.56 |
| TCP | Pure GA | 88.98 ± 7.19 | 66.15 ± 5.96 | 34.71 ± 1.75 | 49.88 ± 3.68 | 57.77 ± 5.11 | 106.50 ± 6.40 |
| TCP | Q-Learning | 100.00 ± 0.00 | 98.00 ± 1.85 | 50.73 ± 1.35 | 61.90 ± 1.98 | 89.33 ± 2.06 | 145.13 ± 1.80 |
| TCP | Q-GA-Seed | 93.08 ± 7.10 | 74.64 ± 4.71 | 39.90 ± 1.89 | 54.38 ± 2.83 | 66.71 ± 4.22 | 119.30 ± 5.81 |
| TCP | Q-GA-Mut | 99.74 ± 1.40 | 94.97 ± 4.38 | 45.95 ± 2.25 | 56.51 ± 3.10 | 84.83 ± 4.49 | 145.77 ± 2.69 |
| TCP | Q-GA | 100.00 ± 0.00 | 98.33 ± 1.68 | 49.24 ± 1.65 | 61.97 ± 2.00 | 88.57 ± 2.59 | 146.13 ± 2.34 |
| GnuTLS | Random Walk | 54.89 ± 6.93 | 33.00 ± 2.45 | 13.88 ± 0.43 | 24.34 ± 1.41 | 29.69 ± 2.00 | 109.80 ± 4.60 |
| GnuTLS | Pure GA | 40.22 ± 8.30 | 20.70 ± 3.50 | 9.33 ± 0.62 | 16.29 ± 2.11 | 19.22 ± 3.27 | 53.47 ± 6.69 |
| GnuTLS | Q-Learning | 86.22 ± 8.01 | 63.76 ± 3.63 | 19.67 ± 0.44 | 35.18 ± 1.43 | 60.43 ± 3.37 | 142.87 ± 2.33 |
| GnuTLS | Q-GA-Seed | 62.67 ± 11.82 | 38.85 ± 3.16 | 13.71 ± 0.57 | 28.53 ± 1.77 | 36.07 ± 2.85 | 90.27 ± 5.59 |
| GnuTLS | Q-GA-Mut | 93.33 ± 6.78 | 81.50 ± 4.35 | 21.91 ± 0.39 | 42.08 ± 2.20 | 78.24 ± 3.97 | 148.53 ± 1.41 |
| GnuTLS | Q-GA | 90.22 ± 6.72 | 76.98 ± 4.21 | 21.44 ± 0.46 | 38.40 ± 1.77 | 73.91 ± 3.85 | 147.20 ± 1.58 |
| ActiveMQ | Random Walk | 100.00 ± 0.00 | 95.68 ± 1.29 | 60.76 ± 1.61 | 82.24 ± 2.32 | 89.57 ± 1.46 | 140.50 ± 2.43 |
| ActiveMQ | Pure GA | 100.00 ± 0.00 | 94.34 ± 2.80 | 54.47 ± 2.35 | 79.48 ± 3.66 | 87.34 ± 2.98 | 139.17 ± 2.84 |
| ActiveMQ | Q-Learning | 100.00 ± 0.00 | 96.13 ± 1.49 | 61.07 ± 0.88 | 65.63 ± 1.78 | 92.69 ± 1.52 | 149.90 ± 0.31 |
| ActiveMQ | Q-GA-Seed | 100.00 ± 0.00 | 93.21 ± 2.89 | 55.38 ± 2.04 | 65.76 ± 2.58 | 87.32 ± 3.19 | 144.00 ± 3.01 |
| ActiveMQ | Q-GA-Mut | 99.26 ± 1.92 | 81.79 ± 2.82 | 44.46 ± 1.67 | 55.13 ± 2.63 | 77.51 ± 2.78 | 140.67 ± 3.06 |
| ActiveMQ | Q-GA | 100.00 ± 0.00 | 91.17 ± 3.19 | 53.30 ± 1.80 | 63.62 ± 2.11 | 87.30 ± 2.97 | 144.97 ± 2.20 |
| Dropbear | Random Walk | 28.57 ± 5.16 | 23.16 ± 1.34 | 16.10 ± 0.30 | 20.56 ± 1.18 | 21.56 ± 1.21 | 115.13 ± 3.74 |
| Dropbear | Pure GA | 30.00 ± 9.20 | 22.58 ± 4.33 | 12.93 ± 1.19 | 18.79 ± 2.27 | 20.58 ± 3.73 | 91.30 ± 10.34 |
| Dropbear | Q-Learning | 70.32 ± 7.47 | 47.75 ± 2.62 | 22.10 ± 0.70 | 26.06 ± 1.14 | 42.55 ± 2.07 | 145.90 ± 1.99 |
| Dropbear | Q-GA-Seed | 37.62 ± 10.34 | 27.36 ± 4.70 | 15.81 ± 1.03 | 20.87 ± 1.61 | 25.29 ± 4.04 | 106.67 ± 6.96 |
| Dropbear | Q-GA-Mut | 68.41 ± 9.48 | 48.11 ± 3.32 | 20.98 ± 0.79 | 25.13 ± 1.57 | 42.09 ± 2.66 | 146.17 ± 1.82 |
| Dropbear | Q-GA | 76.19 ± 9.10 | 53.70 ± 4.27 | 22.70 ± 0.91 | 27.73 ± 1.32 | 46.94 ± 3.62 | 147.30 ± 2.17 |

Note: Best per-system means are bolded (smallest mean for Suite Size; highest mean for all other metrics). Mean differences reported in the text are computed from unrounded values prior to two-decimal table rounding and may differ by ± 0.01 from differences of rounded entries; percentages in the per-run summary logs are stored to two decimal places.

Two-Sided Mann–Whitney U Test (Global Holm–Bonferroni Adjusted p-Value, m = 140) and Vargha–Delaney Effect Size (Â12) for RQ1–RQ3 (αsig = 0.05)

| System | Comparison (A vs. B) | TC: padj (Â12) | TPC: padj (Â12) | AUC-TC: padj (Â12) | MS: padj (Â12) | Suite Size: padj (Â12) |
| --- | --- | --- | --- | --- | --- | --- |
| TCP | Q-GA vs. Random Walk | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| TCP | Q-GA vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (0.992, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| TCP | Q-GA vs. Q-Learning | 1.000 (0.548, tie) | 0.007 (0.227, B) | 1.000 (0.498, tie) | 1.000 (0.419, tie) | 0.711 (0.638, tie) |
| TCP | Q-GA vs. Q-GA-Seed | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (0.996, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| TCP | Q-GA vs. Q-GA-Mut | 0.011 (0.760, A) | < 0.001 (0.888, A) | < 0.001 (0.918, A) | 0.016 (0.752, A) | 1.000 (0.527, tie) |
| TCP | Q-GA-Seed vs. Pure GA | < 0.001 (0.875, A) | < 0.001 (0.971, A) | < 0.001 (0.852, A) | < 0.001 (0.916, A) | < 0.001 (0.918, B) |
| TCP | Q-GA-Mut vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (0.918, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| GnuTLS | Q-GA vs. Random Walk | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| GnuTLS | Q-GA vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| GnuTLS | Q-GA vs. Q-Learning | < 0.001 (0.999, A) | < 0.001 (0.998, A) | < 0.001 (0.923, A) | < 0.001 (0.999, A) | < 0.001 (0.951, B) |
| GnuTLS | Q-GA vs. Q-GA-Seed | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| GnuTLS | Q-GA vs. Q-GA-Mut | 0.004 (0.216, B) | 0.002 (0.201, B) | < 0.001 (0.100, B) | 0.002 (0.198, B) | 0.028 (0.264, A) |
| GnuTLS | Q-GA-Seed vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| GnuTLS | Q-GA-Mut vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| ActiveMQ | Q-GA vs. Random Walk | < 0.001 (0.088, B) | < 0.001 (0.000, B) | < 0.001 (0.000, B) | 0.028 (0.261, B) | < 0.001 (0.905, B) |
| ActiveMQ | Q-GA vs. Pure GA | 0.009 (0.233, B) | 0.633 (0.354, tie) | < 0.001 (0.000, B) | 1.000 (0.495, tie) | < 0.001 (0.937, B) |
| ActiveMQ | Q-GA vs. Q-Learning | < 0.001 (0.071, B) | < 0.001 (0.000, B) | 0.011 (0.238, B) | < 0.001 (0.041, B) | < 0.001 (0.002, A) |
| ActiveMQ | Q-GA vs. Q-GA-Seed | 0.106 (0.298, tie) | 0.002 (0.202, B) | 0.037 (0.269, B) | 1.000 (0.481, tie) | 1.000 (0.582, tie) |
| ActiveMQ | Q-GA vs. Q-GA-Mut | < 0.001 (0.986, A) | < 0.001 (0.999, A) | < 0.001 (1.000, A) | < 0.001 (0.993, A) | < 0.001 (0.874, B) |
| ActiveMQ | Q-GA-Seed vs. Pure GA | 1.000 (0.403, tie) | 1.000 (0.622, tie) | < 0.001 (0.000, B) | 1.000 (0.511, tie) | < 0.001 (0.872, B) |
| ActiveMQ | Q-GA-Mut vs. Pure GA | < 0.001 (0.000, B) | < 0.001 (0.000, B) | < 0.001 (0.000, B) | < 0.001 (0.009, B) | 0.427 (0.660, tie) |
| Dropbear | Q-GA vs. Random Walk | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| Dropbear | Q-GA vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (0.998, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| Dropbear | Q-GA vs. Q-Learning | < 0.001 (0.892, A) | 0.011 (0.762, A) | < 0.001 (0.843, A) | < 0.001 (0.874, A) | 0.091 (0.705, tie) |
| Dropbear | Q-GA vs. Q-GA-Seed | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (0.999, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |
| Dropbear | Q-GA vs. Q-GA-Mut | < 0.001 (0.876, A) | < 0.001 (0.918, A) | < 0.001 (0.902, A) | < 0.001 (0.874, A) | 0.225 (0.679, tie) |
| Dropbear | Q-GA-Seed vs. Pure GA | < 0.001 (0.817, A) | < 0.001 (0.978, A) | 0.001 (0.810, A) | < 0.001 (0.853, A) | < 0.001 (0.897, B) |
| Dropbear | Q-GA-Mut vs. Pure GA | < 0.001 (1.000, A) | < 0.001 (1.000, A) | < 0.001 (0.967, A) | < 0.001 (1.000, A) | < 0.001 (1.000, B) |

Note: Reported p-values are adjusted globally via Holm–Bonferroni across m = 140 tests (4 systems × 7 comparisons × 5 metrics). Letters in parentheses denote the statistically significant winner (A for the first method, B for the second, or tie when padj ≥ 0.05). Higher values win for TC, TPC, AUC-TC, and MS (Â12 > 0.5 favors A); lower values win for Suite Size (Â12 < 0.5 favors A).

Mean transition coverage (top) and transition-pair coverage (bottom) across 3,000 interaction steps over 30 seeds (101–130); shaded bands indicate ±1 standard deviation.

Distribution of Mutation Score (%) across 30 independent seeds (101–130) for all six configurations on the four official Automata Wiki benchmarks.

RQ1: Exploration Capability

RQ1 evaluates whether Q-GA outperforms Random Walk, Pure GA, and Q-Learning in Transition Coverage (TC), Transition-Pair Coverage (TPC), and Norm. AUC-TC (Table IV, Table V, Fig. 1). On the deep, trap-prone protocols Dropbear (BFS depth 8, 252 transitions) and GnuTLS, Q-GA attains 53.70 ± 4.27% TC / 22.70 ± 0.91% TPC (27.73% Norm. AUC-TC) and 76.98 ± 4.21% TC / 21.44 ± 0.46% TPC (38.40% AUC-TC), respectively—ahead of Q-Learning (47.75% / 22.10% on Dropbear; 63.76% / 19.67% on GnuTLS) and unguided baselines (20.70%–33.00% TC). On TCP, Q-GA reaches 98.33 ± 1.68% TC (100.00% SC, 49.24 ± 1.65% TPC, 61.97% AUC-TC), closely matching Q-Learning (98.00% TC, 50.73% TPC) and far exceeding Random Walk (62.87% TC) and Pure GA (66.15% TC).

These margins represent substantial gains: Q-GA improves TC over Random Walk and Pure GA by +30.54 and +31.12 percentage points (2.32× and 2.38×) on Dropbear, +43.98 and +56.28 points (2.33× and 3.72×) on GnuTLS, and +35.46 and +32.18 points on TCP, while lifting TC by +5.95 points (+12.46% relative) on Dropbear and +13.22 points (+20.73% relative) on GnuTLS over Q-Learning. In Table V, Q-GA significantly dominates Random Walk and Pure GA across TC, TPC, and Norm. AUC-TC on all three protocols (padj < 0.001, Â12 ≥ 0.992), and significantly beats Q-Learning across all three metrics on GnuTLS (padj < 0.001, Â12 ≥ 0.923) and Dropbear (TC and AUC-TC padj < 0.001, Â12 ≥ 0.843; TPC padj = 0.011, Â12 = 0.762). On TCP, Q-GA statistically ties Q-Learning in TC and Norm. AUC-TC (padj = 1.000), while Q-Learning holds a small edge in TPC (padj = 0.007, Â12 = 0.227).

An instructive exception occurs on shallow ActiveMQ (BFS depth 5, seven non-self reset edges to s0), where single-phase baselines already reach 94.34%–96.13% TC (82.24% and 79.48% Norm. AUC-TC for Random Walk and Pure GA vs. 65.63% for Q-Learning). Here, Q-GA achieves 91.17 ± 3.19% TC (100.00% SC), 53.30 ± 1.80% TPC, and 63.62 ± 2.11% Norm. AUC-TC, trailing all three standalone baselines in TC (padj ≤ 0.009, Â12 ∈ [0.071, 0.233]) and AUC-TC (padj ≤ 0.011) while tying Pure GA in TPC (padj = 0.633); Section VII-A analyzes the underlying graph-topology cause.

Summary for RQ1: Q-GA strongly outperforms Random Walk and Pure GA across TC, TPC, and Norm. AUC-TC on 3/4 benchmarks (+30.54 to +56.28 TC points; padj < 0.001) and significantly outperforms Q-Learning across all three metrics on Dropbear and GnuTLS (padj ≤ 0.011). It statistically ties Q-Learning in TC (98.33%) and AUC-TC (61.97%) on TCP while trailing single-phase baselines on shallow ActiveMQ.

RQ2: Fault Revelation Effectiveness

RQ2 examines black-box output-oracle fault detection (Mutation Score, MS) across the 1,690 to 5,292 audited mutants and the resulting test suite size (Table IV, Table V, Fig. 2). Mirroring coverage trends, Q-GA achieves the highest MS on Dropbear (46.94 ± 3.62% vs. 42.55% for Q-Learning, 21.56% for Random Walk, and 20.58% for Pure GA) and GnuTLS (73.91 ± 3.85% vs. 60.43%, 29.69%, and 19.22%). On TCP, Q-GA attains 88.57 ± 2.59% MS alongside Q-Learning (89.33 ± 2.06%), well above Random Walk (54.34%) and Pure GA (57.77%), whereas on ActiveMQ it records 87.30 ± 2.97% MS versus Pure GA (87.34%), Random Walk (89.57%), and Q-Learning (92.69%).

In Table V, Q-GA raises MS over Random Walk and Pure GA by +25.38 to +54.70 percentage points (1.53×–3.85×) on TCP, GnuTLS, and Dropbear (padj < 0.001, Â12 = 1.000), and significantly outperforms Q-Learning by +4.40 points on Dropbear (padj < 0.001, Â12 = 0.874) and +13.48 points on GnuTLS (padj < 0.001, Â12 = 0.999). On TCP, Q-GA ties Q-Learning in MS (padj = 1.000, Â12 = 0.419), while on ActiveMQ it ties Pure GA (padj = 1.000, Â12 = 0.495) and trails Random Walk (padj = 0.028) and Q-Learning (padj < 0.001). Across 30 seeds, Q-GA lowers MS standard deviation relative to Pure GA on TCP (2.59 vs. 5.11) and matches it on ActiveMQ and Dropbear, though displaying higher dispersion than standalone Q-Learning (std 2.59–3.85 vs. 1.52–3.37).

Regarding suite size, methods sustaining continuous frontier discovery retain uncompressed suites near the B / K = 150 ceiling (144.97–147.30 tests for Q-GA and 142.87–149.90 for Q-Learning), whereas stagnating baselines collect fewer tests early (53.47–115.13 tests on TCP, GnuTLS, and Dropbear, padj < 0.001) while missing 25%–55% of mutants. Relative to Q-Learning, Q-GA yields a statistically smaller suite on ActiveMQ (144.97 vs. 149.90, padj < 0.001, Â12 = 0.002), a larger suite on GnuTLS (147.20 vs. 142.87, padj < 0.001), and statistical ties on TCP (padj = 0.711) and Dropbear (padj = 0.091; Section VII-A discusses suite compaction and ActiveMQ trade-offs).

Summary for RQ2: Q-GA kills significantly more non-equivalent mutants than Random Walk and Pure GA on 3/4 benchmarks (+25.38 to +54.70 points, padj < 0.001) and beats Q-Learning on Dropbear (+4.40) and GnuTLS (+13.48, padj < 0.001), while matching Q-Learning on TCP and tying Pure GA on ActiveMQ. It reduces variance versus Pure GA on TCP while trading moderately higher MS variance than Q-Learning and near-ceiling uncompressed suites (≈ 145–147 tests).

RQ3: Ablation Study

RQ3 isolates Phase 1 Q-Seeding and Phase 2 Q-Guided Frontier Mutation by comparing full Q-GA against Q-GA-Seed (seeding only, without Q-guidance in Phase 2), Q-GA-Mut (mutation only, no Phase 1), and Pure GA (Table IV, Table V, Fig. 1, Fig. 2). On Dropbear and TCP, full Q-GA ranks first across all accuracy metrics (53.70 ± 4.27% TC / 46.94 ± 3.62% MS on Dropbear; 98.33 ± 1.68% / 88.57 ± 2.59% on TCP), ahead of Q-GA-Mut (48.11% / 42.09% and 94.97% / 84.83%) and Q-GA-Seed (27.36% / 25.29% and 74.64% / 66.71%). Removing Q-guided mutation cuts TC by 23.69–38.13 points (MS by 21.65–37.84 points) across TCP, Dropbear, and GnuTLS, whereas Q-GA-Mut alone gains +25.53 to +60.80 TC points (+21.51 to +59.03 MS points) over Pure GA.

Statistical tests in Table V confirm that both Q-GA-Mut (padj < 0.001, Â12 ≥ 0.918) and Q-GA-Seed (padj ≤ 0.001, Â12 ∈ [0.810, 1.000]) significantly outperform Pure GA across TC, TPC, Norm. AUC-TC, and MS on TCP, GnuTLS, and Dropbear. Moreover, combining both phases delivers genuine cross-phase synergy on Dropbear and TCP: full Q-GA significantly beats both Q-GA-Seed and Q-GA-Mut across all four coverage and fault-detection metrics (Dropbear padj < 0.001, Â12 ∈ [0.874, 1.000]; TCP padj ≤ 0.016, Â12 ∈ [0.752, 1.000]), adding +5.60 / +3.36 TC points and +4.86 / +3.74 MS points above Q-GA-Mut.

Two benchmark-specific exceptions highlight distinct phase roles (mechanisms examined in Section VII-A). On GnuTLS, full-budget Q-GA-Mut outperforms 50%/50% Q-GA (81.50 ± 4.35% vs. 76.98% TC, 78.24 ± 3.97% vs. 73.91% MS, 42.08% vs. 38.40% AUC-TC; padj ≤ 0.004, Â12 ∈ [0.100, 0.216]) with a slightly larger suite (148.53 vs. 147.20, padj = 0.028). Conversely, on ActiveMQ, Q-GA-Mut drops below Pure GA (81.79 ± 2.82% vs. 94.34% TC; 77.51% vs. 87.34% MS; padj < 0.001), whereas Phase 1 Q-Seeding restores +9.38 TC and +9.79 MS points in Q-GA (padj < 0.001, Â12 ≥ 0.986); Q-GA ties Q-GA-Seed in TC (91.17% vs. 93.21%, padj = 0.106) and MS (87.30% vs. 87.32%, padj = 1.000), while Q-GA-Seed leads slightly in TPC (55.38% vs. 53.30%, padj = 0.002) and Norm. AUC-TC (65.76% vs. 63.62%, padj = 0.037).

Summary for RQ3: Phase 2 Q-Guided Frontier Mutation accounts for the dominant exploration and fault-detection gains (+25.53 to +60.80 TC points over Pure GA on deep protocols, enabling full-budget Q-GA-Mut to lead GnuTLS at 81.50% TC). Phase 1 Q-Seeding prevents cold-start degradation on reset-rich ActiveMQ (+9.38 TC points over Q-GA-Mut) and synergizes with Phase 2 to make full Q-GA superior to both single-component ablations on Dropbear and TCP (padj ≤ 0.016).

Discussion and Threats to Validity

Discussion

The empirical outcomes across our four protocol benchmarks expose clear mechanistic interactions between graph topology and search dynamics, explaining both where Q-GA excels and where trade-offs arise.

Why Q-GA Excels on Deep, Trap-Prone Protocols (RQ1 and RQ2). On deep security protocols such as Dropbear (BFS depth 8, 252 transitions) and GnuTLS (featuring the connection-closing trap at state 14), Pure GA collapses to 20.70%–22.58% TC. Under K = 20, Phase 2 of Q-GA executes roughly 7.5 generations (75 offspring; 13.8 generations in Pure GA after initialization), and when pm = 1.0 is combined with uniform mutation index selection and suffix truncation (achild[0:i+1]), 55.0% of crossed Pure GA offspring lose 100% of second-parent genes (leaving only 3.0/20 genes from p2 on average), fracturing valid handshake prefixes and deflecting search into reset or closing loops. Standalone Q-Learning avoids shallow traps via Optimistic Initial Values (qinit = 2.0, α = 0.5): as shown in Section IV-B, once a transition's one-time reward depletes to -0.05, its Bellman target against unvisited states (1.75 < 2.0) drives revisited edges below 2.0 within two revisits. However, standalone Q-Learning must still re-traverse from s0 each episode, where ε = 0.2 exploration frequently triggers reset traps before reaching depths of 8–11 steps. Q-GA resolves both weaknesses: Phase 1 Q-Seeding initializes chromosomes with valid deep prefixes and a pre-shaped Q-table, while Phase 2 Q-Guided Frontier Mutation scans each state trace to branch directly at the highest-potential frontier state (Q ≈ qinit = 2.0), followed by Q-guided Dynamic Repair. Consequently, Q-GA raises Mutation Score by +26.36 to +54.70 percentage points over Pure GA and outperforms Q-Learning by +4.40 to +13.48 points on Dropbear and GnuTLS (padj < 0.001), while matching Q-Learning near saturation on TCP (98.33% TC, 88.57% MS). Across all 24 benchmark–algorithm means in Table IV, TC and MS exhibit a near-linear correlation (Pearson r = 0.9966, Spearman ρ = 0.9843) because length-20 trajectories on input-complete Mealy machines frequently supply sufficient trailing steps to propagate state-transfer discrepancies from covered change_target and delete_transition edges.

Shallow Reset-Rich Graphs, Ranking Nuance, and Suite-Size Trade-offs. Conversely, ActiveMQ is shallow (BFS depth 5) with seven non-self reset edges back to s0, allowing Random Walk (95.68% TC, 82.24% Norm. AUC-TC) and Q-Learning (96.13% TC, 92.69% MS) to saturate without prefix preservation. Here, Optimistic Initial Values (qinit = 2.0) require repeated sweeps across shallow edges—already lowering standalone Q-Learning's Norm. AUC-TC to 65.63% (-16.61 points below Random Walk)—while the step-1,500 Phase 1/2 handover adds a minor secondary overhead (63.62%), leaving Q-GA at rank 5/6 in TC (91.17%) while tying Pure GA in MS (87.30%, padj = 1.000). Across all four benchmarks, Q-GA ranks strictly first overall on Dropbear, ties Q-Learning in TC/MS on TCP (trailing in TPC), trails Q-GA-Mut on GnuTLS, and trails single-phase methods on shallow ActiveMQ—confirming that Q-GA's relative advantage scales with protocol depth and trap severity. Likewise, the uncompressed suites of Q-GA (144.97–147.30 tests, ~97–98% of the B/K = 150 ceiling) and Q-Learning (142.87–149.90) stem directly from automatic episode retention (D(x) ≥ 1), motivating post-hoc test-suite minimization in future work.

Component Roles and Cross-Phase Synergy (RQ3). Ablation results reveal complementary phase roles. Q-Guided Frontier Mutation supplies the primary deep-exploration gain (Q-GA-Mut beats Pure GA by +25.53 to +60.80 points in TC). Yet omitting Phase 1 leaves Q-GA-Mut with an empty Q-table of uniform optimistic defaults, causing severe degradation on reset-rich ActiveMQ (81.79% TC, -12.55 points below Pure GA). Phase 1 Q-Seeding pre-maps trap edges and warms the population, recovering +9.38 points in TC (+9.79 in MS) on ActiveMQ and synergizing with Phase 2 so full Q-GA significantly beats both ablations on Dropbear and TCP (padj ≤ 0.016). At the same time, concentrating frontier edits on the highest-Q state slightly narrows transition-pair diversity on shallow ActiveMQ relative to Q-GA-Seed's uniform mutation (53.30% vs. 55.38% TPC, padj = 0.002), while full-budget frontier evolution on GnuTLS lets Q-GA-Mut edge out 50%/50% Q-GA (81.50% vs. 76.98% TC, padj = 0.004), indicating that adaptive phase allocation could further tailor ρ to protocol depth.

Threats to Validity

Internal Validity. Threats to internal validity concern potential defects in algorithm orchestration, budget accounting between phases, static model-tracing asymmetry, hyperparameter fairness, and environmental state leakage. First, under our model-based (grey-box) online formulation, Environment enforces a strict global ceiling of total_steps ≤ 3,000 live SUT steps while environment resets and in-memory static prefix lookups over δ (ReconstructStatic up to 240 steps for Q-GA seeding; TraceValidPrefix up to ~1,500–2,760 steps plus elite structural re-calibration across GA-family configurations) incur zero SUT step cost; whereas standalone Q-Learning and Random Walk perform no static lookahead. We adopt this bounded-SUT-budget model because in-memory transition-table lookup is negligible compared with live protocol execution over a network, and we explicitly note that TraceValidPrefix is shared identically across Pure GA, Q-GA-Seed, Q-GA-Mut, and Q-GA. Second, hyperparameters (N = 12, ρ = 0.5, pm = 1.0) were tuned on disjoint seeds 1–5 for Q-GA and locked identically for Pure GA to ensure controlled ablation; because pm = 1.0 with suffix truncation disrupts Pure GA prefixes, evaluating a separately tuned low-pm Pure GA baseline and a crossover-disabled Q-GA ablation (pc = 0.0) remain important future controls. Third, every (system, algorithm, seed) run executes in an isolated Environment with a local random.Random(seed) generator, backed by a 25-case automated pytest suite, and summary tables are generated directly from raw CSV logs; note that coverage and MS values in the per-run summary logs are logged rounded to two decimal places, introducing at most ±0.01 percentage point variance in aggregated means without affecting any ranking or significance conclusion. Finally, defining Q(s, a) over FSM states rather than an exponentially large history-augmented state space (O(|S| · 2|E|)) is an intentional approximate MDP trade-off [13] kept identical across Q-Learning and Q-GA.

External Validity. Our empirical evaluation focuses on deterministic, guard-free Mealy machines with 13 to 21 states and 130 to 252 transitions under a fixed budget of B = 3,000 steps (K = 20). Consequently, the observed behavior may not generalize directly to Extended FSMs with data-dependent guards, non-deterministic systems, or much larger state spaces requiring neural function approximation. To strengthen external validity within deterministic protocol testing, we selected four distinct real-world industrial protocols from Automata Wiki [20]—TCP [21], GnuTLS [22], ActiveMQ [23], and Dropbear [24]—spanning BFS depths 4 to 8 and diverse reset or session-closing traps. Moreover, we explicitly bound our claims by reporting the shallow reset-rich ActiveMQ counter-case, where single-phase exploration already approaches saturation.

Construct Validity. Using synthetic Mutation Score (MS) as a proxy for real fault-detection effectiveness poses a construct threat if artificial mutants fail to reflect non-trivial semantic errors or include unkillable equivalents [11]. In addition, because all four Automata Wiki benchmarks are input-complete Mealy machines (A(s) = I), change_event and add_transition yield zero mutants, and our current operator suite omits change_output, concentrating faults in change_target and delete_transition—which contributes to the strong empirical correlation between TC and MS (r = 0.9966). We mitigate these threats in three ways: (i) SUT evaluates externally observable Mealy output traces as a black-box oracle rather than exposing internal state IDs, forcing test suites to append distinguishing suffixes to kill state-transfer faults; (ii) an exact BFS over the product automaton (s, s') within K = 20 audits all 1,690 to 5,292 generated mutants and confirms 0 equivalent mutants (maximum distinguishing depths of 6 to 11 steps); and (iii) we pair TC with TPC [2] and Norm. AUC-TC to capture multi-step interactions and convergence efficiency. Incorporating change_output mutants, stratifying MS on deep-distinguishing mutants (depth ≥ 5), and benchmarking lightweight online graph-coverage heuristics (e.g., Least Cost and Randomized Least Cost [16]) are left for future work.

Conclusion Validity. Because RL and GA algorithms are inherently stochastic, single-run comparisons can yield misleading conclusions. Following Arcuri and Briand [12], we execute n = 30 independent random seeds (101–130, 720 runs in total) kept strictly disjoint from preliminary tuning seeds (1–5), freeze all source code and hyperparameters beforehand, and evaluate all m = 140 pairwise comparisons using the non-parametric two-sided Mann–Whitney U test with global Holm–Bonferroni correction (αsig = 0.05) paired with the Vargha–Delaney Â12 effect size. All 121 comparisons with raw p < 0.001 remain statistically significant after global correction (110 at padj < 0.001), while 4 of 128 raw-significant comparisons shift to statistical ties.

Conclusion

We presented Q-GA, a two-phase grey-box online test generator that pairs Optimistic Q-Learning (Phase 1 Q-Seeding) with evolutionary search via Q-Guided Frontier Mutation and Dynamic Repair over a shared Q-table under a 3,000-step budget. Across four Automata Wiki protocols (720 runs, 30 seeds, global Holm–Bonferroni correction), Q-GA outperformed Random Walk, Pure GA, and Q-Learning on deep, trap-prone Dropbear and GnuTLS in structural exploration (RQ1) and Mealy mutation score (RQ2: +4.40 to +54.70 points), while matching Q-Learning near saturation on TCP (98.33% coverage, 88.57% mutation score). Conversely, on shallow reset-rich ActiveMQ, Q-GA trailed single-phase baselines in coverage and tied Pure GA in mutation score (87.30%), while continuous frontier discovery produced uncompressed suites (≈ 145–147 of 150 tests) and higher score variance than Q-Learning. Ablations (RQ3) confirm that frontier mutation drives deep discovery (leading on GnuTLS), while Q-Seeding prevents cold-start degradation on ActiveMQ.

Our study covers deterministic, guard-free Mealy FSMs (13–21 states) and structural transition mutants. Future work will investigate adaptive seeding ratios ρ matched to graph topology, separately tuned GA baselines, crossover-ablation controls, output-mutation operators, Extended FSMs with guards, suite minimization, and Deep RL for larger models.

References

D. Lee and M. Yannakakis, "Principles and Methods of Testing Finite State Machines—A Survey," Proceedings of the IEEE, vol. 84, no. 8, pp. 1090–1123, 1996, doi: 10.1109/5.533956.

V. Rechtberger, M. Bureš, and B. S. Ahmed, "Overview of Test Coverage Criteria for Test Case Generation from Finite State Machines Modelled as Directed Graphs," in Proc. 2022 IEEE 15th Int. Conf. on Software Testing, Verification and Validation Workshops (ICSTW), IEEE, 2022, pp. 207–214, doi: 10.1109/ICSTW55395.2022.00044.

R. M. Hierons and M. R. Mousavi, "Complete FSM Testing Using Strong Separability," in Foundations of Software Science and Computation Structures (FoSSaCS 2026), LNCS vol. 16503, Springer, 2026, pp. 328–349, doi: 10.1007/978-3-032-22730-0_16.

T. S. Chow, "Testing Software Design Modeled by Finite-State Machines," IEEE Transactions on Software Engineering, vol. SE-4, no. 3, pp. 178–187, 1978, doi: 10.1109/TSE.1978.231496.

B. K. Aichernig, M. Tappler, and F. Wallner, "Benchmarking Combinations of Learning and Testing Algorithms for Automata Learning," Formal Aspects of Computing, vol. 36, no. 1, Art. 3, pp. 3:1–3:37, 2024, doi: 10.1145/3605360.

A. Turlea, "Testing Extended Finite State Machines using NSGA-III," in Proc. 10th ACM SIGSOFT Int. Workshop on Automating TEST Case Design, Selection, and Evaluation (A-TEST '19), 2019, pp. 1–7, doi: 10.1145/3340433.3342820.

M. Benito-Parejo, M. Méndez, and M. G. Merayo, "An Evolutionary Algorithm and a Clustering Technique to Select Good Subsets of Test for Finite State Machines," in Computational Collective Intelligence (ICCCI 2024), CCIS vol. 2166, Springer, 2024, pp. 168–182, doi: 10.1007/978-3-031-70259-4_13.

S. Khadka and K. Tumer, "Evolution-Guided Policy Gradient in Reinforcement Learning," in Advances in Neural Information Processing Systems 31 (NeurIPS 2018), 2018, pp. 1188–1200.

Y. Zheng, X. Xie, T. Su, L. Ma, J. Hao, Z. Meng, Y. Liu, R. Shen, Y. Chen, and C. Fan, "Wuji: Automatic Online Combat Game Testing Using Evolutionary Deep Reinforcement Learning," in Proc. 34th IEEE/ACM Int. Conf. on Automated Software Engineering (ASE 2019), IEEE, 2019, pp. 772–784, doi: 10.1109/ASE.2019.00077.

M. Esnaashari and A. H. Damia, "Automation of Software Test Data Generation Using Genetic Algorithm and Reinforcement Learning," Expert Systems with Applications, vol. 183, Art. 115446, 2021, doi: 10.1016/j.eswa.2021.115446.

M. Papadakis, M. Kintis, J. Zhang, Y. Jia, Y. Le Traon, and M. Harman, "Mutation Testing Advances: An Analysis and Survey," in Advances in Computers, vol. 112, Elsevier, 2019, pp. 275–378, doi: 10.1016/bs.adcom.2018.03.015.

A. Arcuri and L. Briand, "A Practical Guide for Using Statistical Tests to Assess Randomized Algorithms in Software Engineering," in Proc. 33rd ACM/IEEE Int. Conf. on Software Engineering (ICSE), ACM/IEEE, 2011, pp. 1–10, doi: 10.1145/1985793.1985795.

R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.

C. J. C. H. Watkins and P. Dayan, "Q-Learning," Machine Learning, vol. 8, no. 3–4, pp. 279–292, 1992, doi: 10.1007/BF00992698.

G. Guizzo, F. Califano, F. Sarro, F. Ferrucci, and M. Harman, "Inferring Test Models from User Bug Reports Using Multi-Objective Search," Empirical Software Engineering, vol. 28, no. 4, Art. 95, 2023, doi: 10.1007/s10664-023-10333-8.

M. Veanes, P. Roy, and C. Campbell, "Online Testing with Reinforcement Learning," in Formal Approaches to Software Testing and Runtime Verification (FATES/RV 2006), LNCS vol. 4262, Springer, 2006, pp. 240–253, doi: 10.1007/11940197_16.

L. Mariani, M. Pezzè, O. Riganelli, and M. Santoro, "AutoBlackTest: Automatic Black-Box Testing of Interactive Applications," in Proc. 2012 IEEE 5th Int. Conf. on Software Testing, Verification and Validation (ICST), IEEE, 2012, pp. 81–90, doi: 10.1109/ICST.2012.88.

Y. Köroğlu, A. Sen, Ö. Muslu, Y. Mete, C. Ülker, T. Tanriverdi, and Y. Dönmez, "QBE: QLearning-Based Exploration of Android Applications," in Proc. 2018 IEEE 11th Int. Conf. on Software Testing, Verification and Validation (ICST), IEEE, 2018, pp. 105–115, doi: 10.1109/ICST.2018.00020.

R. Bai, R. Chen, X. Lei, and K. Wu, "A Test Report Optimization Method Fusing Reinforcement Learning and Genetic Algorithms," Electronics, vol. 13, no. 21, Art. 4281, 2024, doi: 10.3390/electronics13214281.

D. Neider, R. Smetsers, F. W. Vaandrager, and H. Kuppens, "Benchmarks for Automata Learning and Conformance Testing," in Models, Mindsets, Meta: The What, the How, and the Why Not?, LNCS vol. 11200, Springer, 2019, pp. 390–416.

P. Fiterău-Broştean, R. Janssen, and F. W. Vaandrager, "Combining Model Learning and Model Checking to Analyze TCP Implementations," in Computer Aided Verification (CAV 2016), LNCS vol. 9780, Springer, 2016, pp. 454–471, doi: 10.1007/978-3-319-41540-6_25.

J. de Ruiter and E. Poll, "Protocol State Fuzzing of TLS Implementations," in Proc. 24th USENIX Security Symposium (USENIX Security '15), USENIX Association, 2015, pp. 193–206.

B. K. Aichernig, E. Muškardin, and A. Pferscher, "Learning-Based Fuzzing of IoT Message Brokers," in Proc. 2021 14th IEEE Conf. on Software Testing, Verification and Validation (ICST), IEEE, 2021, pp. 47–58, doi: 10.1109/ICST49551.2021.00017.

P. Fiterău-Broştean, B. Jonsson, K. Sagonas, and F. Tåquist, "Automata-Based Automated Detection of State Machine Bugs in Protocol Implementations," in Network and Distributed System Security Symposium (NDSS 2023), 2023, doi: 10.14722/ndss.2023.23068.
