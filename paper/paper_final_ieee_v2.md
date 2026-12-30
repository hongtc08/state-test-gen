# Q-Learning Guided Genetic Algorithm for Automated State-Machine Test Generation Under Fixed Step Budgets

**1st Truc Nguyen\***  
University of Information Technology  
Vietnam National University HCMC  
Ho Chi Minh City, Vietnam  
trucntt@uit.edu.vn

**2nd Thao Tien Ha**  
Dept. of Software Engineering  
University of Information Technology - VNU-HCM  
Ho Chi Minh City, Vietnam  
24521761@gm.uit.edu.vn

**3rd Hoan Hai Nguyen**  
Dept. of Software Engineering  
University of Information Technology - VNU-HCM  
Ho Chi Minh City, Vietnam  
24520437@gm.uit.edu.vn

**4th Van Tran Phuong Anh**  
Dept. of Software Engineering  
University of Information Technology - VNU-HCM  
Ho Chi Minh City, Vietnam  
24521984@gm.uit.edu.vn

**5th Chan Hong Tang**  
Dept. of Software Engineering  
University of Information Technology - VNU-HCM  
Ho Chi Minh City, Vietnam  
24520579@gm.uit.edu.vn

---

## Abstract

Automated grey-box online test generation for deterministic Finite State Machines (FSMs) under fixed step budgets remains challenging on protocols with deep branches and reset or closing traps. Random Walk decays along deep paths, Pure Genetic Algorithms fracture valid suffixes under undirected mutation, and standalone Q-Learning lacks sequence recombination once discovery rewards deplete. We propose Q-GA, coupling Optimistic Q-Learning (initial value 2.0, learning rate 0.5) in Phase 1 (Q-Seeding) with Phase 2 evolutionary search via Q-Guided Frontier Mutation and Dynamic Repair over the shared Q-table. We further introduce Q-GA-Adap, monitoring sliding-window discovery and non-self reset rates to trigger handover adaptively within 20% to 80% of the budget, plus zero-step offline Greedy Set-Cover compaction. Across seven Automata Wiki protocols (13 to 66 states; 3,000 and 10,000 steps, episode cap 20) over 30 disjoint seeds (1,680 runs, eight configurations), we audit five-operator mutation testing (3,120 to 69,498 non-equivalent mutants), Deep-MS (minimum depth at least 5), and global Holm–Bonferroni significance (672 primary tests). On the largest model (BitVise2, 66 states), Q-GA and Q-GA-Adap attain 45.63% to 45.76% Transition Coverage (TC) and 36.42% to 36.46% Deep-MS, exceeding Q-Learning by over 5 TC points (adjusted p < 0.001). Q-GA-Adap leads GnuTLS among hybrids (78.67% TC, 61.03% Deep-MS) and rescues ActiveMQ (+3.39 TC, +6.34 Deep-MS over Q-GA, matching Q-Learning at 94.57%), while Q-GA leads Dropbear (53.70% TC, 33.36% Deep-MS). Q-Learning edges ahead on reset-free OpenSSH-8.8p1 and TCP_Linux_Server, while offline compaction shrinks Q-GA suites up to 15.69% with at most 0.07 points Mutation Score loss.

**Index Terms:** Finite state machines, model-based testing, Q-Learning, genetic algorithms, mutation testing.

---

## I. Introduction

Stateful software systems and network or security protocols, such as TCP, TLS, MQTT, and SSH, rely on execution histories in which critical behaviors appear only after long event sequences [1]. Deterministic Finite State Machines (FSMs), particularly Mealy machines, provide a standard formal model for testing such systems [1], [2]. However, covering single transitions guarantees only output-fault detection, whereas exposing state-transfer faults requires exercising multi-step transition pairs followed by distinguishing suffixes [1], [3]. As protocol graphs deepen and introduce reset or connection-closing transitions, manual test design fails to scale, making automated model-based (grey-box) online sequence generation necessary under a bounded interaction budget.

Under a tight step budget, standalone exploration strategies exhibit complementary failure modes. Random Walk suffers exponential probability decay along deep paths and repeatedly falls back to the initial state through reset edges. Pure Genetic Algorithms (Pure GA) recombine sequences across generations, but random population initialization and undirected crossover or mutation frequently break valid suffixes on constrained transition graphs. Tabular Q-Learning learns step-level action values, yet under one-time discovery rewards it can stagnate in stale-value loops or fail to recombine long productive sub-sequences once local rewards are exhausted.

Existing work does not adequately resolve online FSM test generation under strict interaction budgets. Classical $m$-complete conformance methods assume strong structural conditions and grow exponentially on larger models [1], [4], while automata-learning benchmarks evaluate budgets of $10^4$ to $10^7$ steps for full model recovery and leave tight fixed-budget testing open [5]. Search-based FSM studies focus on static guard analysis [6] or offline test-suite reduction [7], and existing Reinforcement Learning (RL) and evolutionary hybrids address continuous control, games, or offline optimization [8]–[10] rather than lightweight online sequence generation under a fixed step ceiling ($B \in \{3,000, 10,000\}$, $K = 20$).

To address these gaps, we propose Q-GA (Q-Learning Guided Genetic Algorithm), a two-phase hybrid test generator for deterministic FSMs. This paper makes three contributions:
1. **Two-Phase Hybrid Architecture (`Q-GA`, `Q-GA-Adap`) and Offline Compaction:** We couple Optimistic Q-Learning ($q_{\text{init}} = 2.0$, $\alpha = 0.5$) in Phase 1 (Q-Seeding) with evolutionary search in Phase 2 via Q-Guided Frontier Mutation and Dynamic Repair over the shared online $Q$-table. Alongside fixed-split `Q-GA` ($\rho = 0.5$), we introduce adaptive-handover `Q-GA-Adap` ($\rho \in [0.20, 0.80]$), which monitors online discovery and reset rates to avoid premature handover on shallow reset-heavy graphs, and a zero-step post-hoc Greedy Set-Cover compaction routine.
2. **Fair Fixed-Budget Empirical and Five-Operator Mutation Evaluation:** We evaluate eight configurations across seven Automata Wiki protocols (13–66 states; $B = 3,000$ for smaller models and $B = 10,000$ for larger models, $K = 20$) over 30 disjoint seeds (101–130), totaling 1,680 runs. Beyond structural coverage (SC, TC, TPC), we perform five-operator BFS-audited non-equivalent mutation testing adding `change_output` (3,120–69,498 valid mutants) [11], introduce Deep-Mutant Mutation Score (`Deep-MS`, $\text{min\_depth} \ge 5$) to distinguish deep fault-finding ability from transition coverage, and apply two-sided Mann–Whitney U tests with global Holm–Bonferroni correction ($m = 672$) and Vargha–Delaney $\hat{A}_{12}$ effect sizes [12].
3. **Component-Level Ablation and Fairness Validation (RQ3):** We evaluate `Q-GA-Seed`, `Q-GA-Mut`, crossover-free `Q-GA-NoCross` ($p_c = 0.0$), and `Q-GA-Adap` against fixed-split `Q-GA` and mutation-rate-validated `Pure GA` ($p_m = 1.0$). Results show how Phase 1 and Phase 2 reinforce each other on deep and large protocols (`GnuTLS`, `Dropbear`, `BitVise2`), while adaptive handover mitigates the fixed-split trade-off on shallow reset-heavy models (`ActiveMQ`).

Our empirical study answers three research questions:
- **RQ1 (Exploration Effectiveness):** Does `Q-GA` (or `Q-GA-Adap`) outperform Random Walk, Pure GA, and standalone Q-Learning in Transition Coverage (TC), Transition-Pair Coverage (TPC), and convergence speed under a fixed budget?
- **RQ2 (Fault-Detection Effectiveness):** Do `Q-GA` and `Q-GA-Adap` achieve higher and more stable Mutation Score (MS) and `Deep-MS`, with compact post-hoc test suite sizes, across 30 independent runs?
- **RQ3 (Ablation Study):** How do Phase 1 Q-Seeding (`Q-GA-Seed`), Phase 2 Q-Guided Frontier Mutation (`Q-GA-Mut`), single-point crossover (`Q-GA-NoCross`), and adaptive phase handover (`Q-GA-Adap`) individually contribute to `Q-GA`?

**Replication Package:** Source code, benchmark models, raw CSV outputs, analysis scripts, and plotting tools are publicly available at https://github.com/hongtc08/state-test-gen.

---

## II. Background

This section establishes the formal definitions and algorithmic concepts used throughout the Proposed Methodology (Section IV) and Experimental Setup (Section V): deterministic Mealy machines, tabular Q-Learning, and Genetic Algorithms.

### A. Finite State Machines

In model-based testing, stateful software and communication protocols are commonly modeled as deterministic Finite State Machines (FSMs) in the form of Mealy machines [1]:
$$M = (S, s_0, I, O, \delta, \lambda)$$
where $S$ is a finite set of states, $s_0 \in S$ is the initial state, $I$ is a finite input alphabet, and $O$ is a finite output alphabet. The deterministic (possibly partial) transition function $\delta: S \times I \rightharpoonup S$ defines the set of valid input events at state $s$ as $A(s) = \{a \in I \mid \delta(s, a) \text{ is defined}\}$, while the output function $\lambda: S \times I \rightharpoonup O$ maps each valid pair $(s, a)$ to its externally observable response (defaulting to the target state $\delta(s, a)$ when explicit output labels are absent).

A test case is a finite input sequence $w = (a_1, a_2, \dots, a_k) \in I^*$ of length $k \le K$ executed from $s_0$ (with $K = 20$ in this study), and a test suite $T = \{w_1, w_2, \dots, w_m\}$ is a set of collected test cases. Viewing $M$ as a directed graph of transitions $E = \{(s, a, \delta(s, a)) \mid a \in A(s)\}$, exploration completeness is measured by three structural coverage criteria ordered by strict subsumption ($\text{TPC} \succ \text{TC} \succ \text{SC}$) [1], [2]:
$$\text{SC}(T) = \frac{|S_{\text{visited}}|}{|S|} \times 100\%, \qquad \text{TC}(T) = \frac{|E_{\text{visited}}|}{|E|} \times 100\%, \qquad \text{TPC}(T) = \frac{|\mathcal{P}_{\text{visited}}|}{|\mathcal{P}_{\text{pair}}|} \times 100\%$$
where $\mathcal{P}_{\text{pair}} = \{((s_1, a_1, s_2), (s_2, a_2, s_3)) \in E \times E\}$ denotes all adjacent transition pairs. Because transition coverage alone guarantees only output-fault detection and can miss state-transfer faults [1], [3], fault-detection effectiveness is evaluated via the Mutation Score (MS) over non-equivalent faulty copies (mutants) of $M$ [11].

### B. Reinforcement Learning and Q-Learning

Sequential grey-box exploration of an FSM can be formulated as an approximate Markov Decision Process (MDP) $(S, A, P, R, \gamma)$ [13], where states correspond to $S$, actions at $s$ are valid events $A(s) \subseteq I$, transitions are deterministic ($P(\delta(s, a) \mid s, a) = 1$), and $\gamma \in [0, 1)$ is the discount factor. To reward discovering new paths, each step receives $r_t = +1.0$ for an unvisited transition, $+0.5$ for a visited transition forming an unvisited transition pair, and $-0.05$ for a repeated traversal or invalid action. Because cumulative coverage depends on global visitation history rather than $s_t$ alone, defining values over $S$ acts as a practical MDP approximation that keeps state space linear in $|S|$.

Model-free Q-Learning [14] maintains an action-value table $Q(s, a)$ updated after each step $(s_t, a_t, r_t, s_{t+1})$ via the Bellman rule:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a \in A(s_{t+1})} Q(s_{t+1}, a) - Q(s_t, a_t) \right]$$
with learning rate $\alpha = 0.5$ and discount factor $\gamma = 0.9$. Because discovery bonuses are granted only once, neutral zero initialization creates stale positive values that trap greedy selection on already-covered edges. We therefore apply Optimistic Initial Values $Q_0(s, a) = q_{\text{init}} = 2.0$ [13] together with an $\epsilon$-greedy policy ($\epsilon = 0.2$), selecting a random valid action with probability $\epsilon$ and maximizing $Q(s_t, a)$ otherwise.

### C. Genetic Algorithms

A Genetic Algorithm (GA) evolves a population $P_g$ of $N$ individuals ($N = 12$) over generations, where each individual $x$ encodes a valid input sequence $w = (a_1, \dots, a_k)$ ($k \le K$), its visited state trace, and a fitness score $F(x)$. Pure GA initializes $P_0$ via random valid rollouts and iteratively produces offspring through elitism (preserving the top $N_e = 2$ individuals), tournament selection ($k_{\text{tour}} = 3$), single-point crossover ($p_c = 0.8$), and mutation ($p_m = 1.0$). Because crossover and mutation on an FSM can invalidate downstream events along the state graph, Dynamic Repair substitutes invalid genes and extends truncated suffixes with valid actions from $A(s)$ during rollout.

### D. Notation Summary

**TABLE I: Summary of Formal Notation**

| Symbol | Meaning | Value / Role |
| :--- | :--- | :--- |
| $M$ | Deterministic Mealy / FSM model $(S, s_0, I, O, \delta, \lambda)$ | Target system under test |
| $S, s_0$ | State set and initial state | Complete finite state space |
| $I, O$ | Input event alphabet and observable output alphabet | Protocol inputs and outputs |
| $\delta, \lambda$ | Deterministic transition function and output function | $\delta(s, a) \to s'$, $\lambda(s, a) \to o$ |
| $A(s)$ | Valid input events at state $s$ | $\{a \in I \mid \delta(s, a) \text{ defined}\}$ |
| $E, \mathcal{P}_{\text{pair}}$ | Valid transitions and adjacent transition pairs | Basis for TC and TPC |
| $w, K$ | Test case (input sequence) and max episode length | $K = 20$ steps |
| $T$ | Collected test suite | Deduplicated productive episodes |
| $B$ | Total interaction budget per run | $B \in \{3{,}000, 10{,}000\}$ steps (scale-matched) |
| $\text{SC}, \text{TC}, \text{TPC}, \text{MS}$ | State, Transition, Transition-Pair Coverage, Mutation Score | Percentage in $[0, 100]$ |
| $Q(s, a), q_{\text{init}}, \alpha, \gamma, \epsilon$ | Action-value table, optimistic init, learning rate, discount, exploration | $q_{\text{init}} = 2.0, \alpha = 0.5, \gamma = 0.9, \epsilon = 0.2$ |
| $r_t$ | Immediate exploration reward at step $t$ | $+1.0$ (new edge), $+0.5$ (new pair), $-0.05$ (repeat) |
| $P_g, N, F(x)$ | Population at generation $g$, population size, fitness function | $N = 12$ individuals |
| $k_{\text{tour}}, p_c, p_m, N_e$ | Tournament size, crossover rate, mutation rate, elite count | $k_{\text{tour}} = 3, p_c = 0.8, p_m = 1.0, N_e = 2$ |
| $\rho, \epsilon_{\text{rep}}$ | Phase 1 Q-Seeding budget ratio and Dynamic Repair exploration rate | $\rho = 0.5$ (`Q-GA`) or adaptive $\rho \in [0.20, 0.80]$ (`Q-GA-Adap`), $\epsilon_{\text{rep}} = 0.2$ |

### E. Problem Formulation and Bridge to Proposed Methodology

Given grey-box model access (transition validity $\delta$) and a black-box Mealy output oracle for a deterministic FSM $M$ with episode horizon $K = 20$ and scale-matched interaction budget $B \in \{3{,}000, 10{,}000\}$ steps, the objective is to generate a compact test suite $T$ that maximizes structural coverage (TC, TPC) and fault detection (MS and `Deep-MS`) with fast convergence and low variance across independent runs. Because Random Walk decays along deep paths, standalone Q-Learning lacks sequence-level recombination after reward depletion, and Pure GA suffers from undirected initialization and mutation, Section IV introduces `Q-GA`, its adaptive-handover extension `Q-GA-Adap`, three ablation variants (`Q-GA-Seed`, `Q-GA-Mut`, and `Q-GA-NoCross`), and zero-step offline Greedy Set-Cover compaction.

---

## III. Related Work

### A. Graph Traversal and Model-Based FSM Testing

In deterministic finite state machine (FSM) testing, Rechtberger et al. [2] systematized graph-based coverage criteria into a strict subsumption hierarchy: transition-pair coverage (Edge-Pair / TPC / 1-Switch) subsumes transition coverage (Edge / TC / 0-Switch), which in turn subsumes state coverage (Node / SC), whereas W-method coverage does not subsume TPC. Because covering individual transitions guarantees only output-fault detection and is insufficient when state-transfer faults exist, classical $m$-complete conformance testing methods—including the W-, Wp-, and HSI-methods—augment test sequences with state-identification suffixes [1], [3], [4]. Even when extended via strong separability to quantitative systems [3], $m$-complete test suites grow exponentially with the extra-state bound $k = m - n$ and depend on strict formal assumptions.

Empirically, Aichernig et al. [5] benchmarked seven testing algorithms across 153 Automata Wiki Mealy models and exposed clear practical limitations: deterministic W/Wp methods scale poorly on larger models; random testing (random walks and random words) exhibits high variance and severe runtime growth, forcing exclusion on 37 harder models; transition-coverage heuristics degrade on models with sink states; and mutation-based testing in automata learning exceeds a 12 GB RAM ceiling on many models with more than 15 states. Moreover, prior benchmarks primarily measure the minimum budget required for complete model recovery (typically $10^4$ to over $10^7$ steps on medium-to-large models), explicitly leaving online exploration under a tight fixed interaction budget as an open problem [5].

### B. Search-Based Testing and Genetic Algorithms

To mitigate the combinatorial explosion of classical graph-traversal methods, Search-Based Software Testing (SBST) formulates state-machine testing as an optimization problem, where Genetic Algorithms (GAs) and Multi-Objective Evolutionary Algorithms (MOEAs) are widely adopted. For test sequence generation, Turlea [6] applied NSGA-III to Extended Finite State Machines (EFSMs) to jointly optimize path feasibility, transition coverage (while minimizing redundant transitions), and pairwise test dissimilarity measured via Levenshtein distance. That approach uses an integer encoding based on the least common multiple of state out-degrees and embeds a shortening operator within mutation (using a high individual-level mutation rate of $p_m = 0.8$), evaluated on two EFSMs (the Class II transport protocol with 6 states and 21 transitions, and an ATM model with 10 states and 30 transitions). However, it relies on static structural and guard-dependency analysis rather than online interaction under a tight fixed budget, and it targets neither transition-pair coverage nor fault-detection effectiveness via Mutation Score.

More closely aligned with deterministic FSMs and mutation testing, Benito-Parejo et al. [7] combined mutation testing with NSGA-II (benchmarked against Agglomerative Clustering) to select compact test subsets that minimize total input length while maximizing Mutation Score. Experiments across 9 deterministic FSMs ranging from 400 to 12,800 mutants demonstrated that NSGA-II produces diverse Pareto fronts that substantially outperform random selection. Nevertheless, this framework addresses offline test selection from a pre-existing test pool—requiring a precomputed mutant-killing matrix—and relies on random population initialization, leaving online sequence generation through deep branches unaddressed. From a complementary perspective, Guizzo et al. [15] compared NSGA-II, NSGA-III, and MOEA/D for inferring Deterministic Finite Automaton (DFA) test models from natural-language bug reports across 10 real-world systems, focusing on offline model inference rather than online test sequence generation under strict execution budgets.

Overall, pure GA and MOEA approaches on FSMs face three fundamental bottlenecks: cold-start inefficiency caused by random population initialization, undirected crossover and mutation operators that frequently produce invalid transitions or fall into reset traps, and the absence of step-level learning signals to guide exploration toward rare transitions and uncovered transition pairs.

### C. Reinforcement Learning in Software Testing

To introduce step-level learning signals into state-space exploration, numerous studies have leveraged model-free action-value learning via Q-Learning [14] and exploration--exploitation principles in Reinforcement Learning (RL) [13] to formulate software testing as a sequential decision-making process. In online model-based conformance testing, Veanes et al. [16] modeled the interaction between the tester and the system under test as a $1\frac{1}{2}$-player game (equivalent to an MDP), recording abstract transition frequencies on a test-trace graph to prioritize least-visited actions (Least Cost and Randomized Least Cost). However, this heuristic relies on local visit counts rather than long-horizon Bellman value propagation and depends heavily on manually supplied state abstractions.

At the black-box system testing level for graphical user interfaces, Mariani et al. [17] proposed AutoBlackTest, pairing a Q-Learning agent ($\gamma = 0.9$, $\epsilon$-greedy) with a widget-difference reward function to achieve higher statement coverage and more compact test suites than the static two-phase tool GUITAR across four desktop applications. Similarly, K{\"o}ro{\u{g}}lu et al. [18] developed QBE, using Q-Learning to train transition prioritization matrices that improve activity coverage and crash detection in Android applications. Although these works demonstrate the promise of RL for automated state exploration, they predominantly target GUI event spaces rather than protocol-level deterministic FSMs under a tight fixed interaction budget. In particular, when standalone Q-Learning operates on FSMs with deep branches and reset traps, the depletion of one-time discovery rewards in the latter half of the budget can induce local looping and limit sequence-level recombination diversity.

### D. Research Gap and Positioning of Q-GA

Existing hybrid RL--EA approaches differ substantially in target problem and integration level. Khadka and Tumer [8] combined evolutionary algorithms with policy gradients (ERL) for continuous control, while Zheng et al. [9] applied evolutionary deep reinforcement learning (Wuji) to online game testing with high neural-network training overhead. Within software testing, Bai et al. [19] fused RL and GA for offline test report optimization, whereas Esnaashari and Damia [10] embedded RL as a local-search operator inside a memetic GA to generate numerical test data for path coverage. Consequently, a clear research gap remains: there is no lightweight hybrid framework for online test sequence generation on deterministic FSMs under strict fixed budgets ($B \in \{3{,}000, 10{,}000\}$, $K = 20$) that directly exploits a tabular $Q(s, a)$ table with Optimistic Initial Values [13] across two coupled layers—Q-Seeding (fixed or adaptive handover via `Q-GA-Adap`) and Q-Guided Frontier Mutation with Dynamic Repair—to combine the step-level guidance of Q-Learning with the sequence-level search of GA toward improving transition coverage, transition-pair coverage, Mutation Score, and `Deep-MS`.

---

## IV. Methodology

### A. Approximate MDP Formulation for FSM Exploration

Consider a deterministic Mealy/FSM model $M = (S, s_0, I, O, \delta, \lambda)$ accessed via grey-box transition validity ($\delta$) and a black-box Mealy output oracle under a fixed global interaction budget $B \in \{3{,}000, 10{,}000\}$ steps ($B = 3{,}000$ for the four 13--21-state benchmarks and $B = 10{,}000$ for the three 37--66-state benchmarks) and a per-episode horizon of $K = 20$ steps, where $E = \{(s, a, \delta(s, a)) \mid (s, a) \in \operatorname{dom}(\delta)\}$ denotes the set of valid transitions. At each step $t \in \{0, 1, \dots, K-1\}$ of an episode, the agent observes the current state $s_t \in S$, queries the valid input set $A(s_t) = \{a \in I \mid (s_t, a) \in \operatorname{dom}(\delta)\}$, executes an action $a_t \in A(s_t)$, and receives the next state $s_{t+1} = \delta(s_t, a_t)$ along with a scalar reward $r_t \in \mathbb{R}$. An episode terminates upon reaching $K$ steps, entering a terminal (sink) state ($A(s_{t+1}) = \emptyset$), or exhausting the global step budget ($\text{total\_steps} = B$), whereas resetting the environment to $s_0$ between episodes incurs zero interaction cost.

Because test generation seeks to maximize cumulative structural coverage across the entire run, the immediate reward $r_t$ depends on the global history of previously visited transitions and consecutive transition pairs ($E_{\text{vis}}, P_{\text{vis}}$), which is not encoded directly in $s_t$. Augmenting the state space with the subset of visited elements to restore strict Markovian dynamics would induce an exponential state blow-up of $\mathcal{O}(|S| \cdot 2^{|E|})$. Defining the action-value table $Q: S \times I \to \mathbb{R}$ directly over the FSM states $S$ therefore serves as a pragmatic Markov Decision Process (MDP) approximation [13] that keeps space complexity at $\mathcal{O}(|E|)$ while providing responsive step-level guidance across the protocol graph.

---

### B. Depleting Coverage Rewards and Optimistic Initialization

To jointly drive Transition Coverage ($\text{TC}$) and Transition-Pair Coverage ($\text{TPC}$), the environment assigns a three-tier shaped reward to each executed transition $\tau_t = (s_t, a_t, s_{t+1}) \in E$ and (for $t \ge 1$) consecutive transition pair $\pi_t = (\tau_{t-1}, \tau_t)$:
- **$+1.0$** if $\tau_t \notin E_{\text{vis}}$ (discovering a previously unvisited transition);
- **$+0.5$** if $\tau_t \in E_{\text{vis}}$ and $\pi_t \notin P_{\text{vis}}$ (revisiting a known transition that forms a new consecutive transition pair);
- **$-0.05$** otherwise (repeating an already covered traversal or attempting an invalid event).

Crucially, this exploration reward is **depleting**: positive discovery bonuses ($+1.0$ or $+0.5$) are granted only once per element, after which subsequent traversals incur $-0.05$. Under standard zero initialization $Q_0(s, a) = 0.0$ with a conservative learning rate (e.g., $\alpha = 0.1$), a newly traversed transition acquires a positive estimate ($Q(s, a) > 0.0$) that exceeds all untried actions ($0.0$) at the same state, creating a **stale positive Q-value trap**: greedy exploitation repeatedly re-selects known edges—and if the target state $s_{t+1}$ already carries downstream value $V(s_{t+1}) > 0.05 / \gamma \approx 0.056$, the Bellman target $-0.05 + \gamma V(s_{t+1})$ remains strictly positive, preventing $Q(s, a)$ from ever dropping below $0.0$ under greedy selection.

To eliminate this pathology, we adopt **Optimistic Initial Values** [13] by initializing all valid state--action pairs $(s, a) \in S \times A(s)$ to $Q_0(s, a) = q_{\text{init}} = 2.0$ (strictly above the maximum immediate reward $+1.0$), paired with learning rate $\alpha = 0.5$ and discount factor $\gamma = 0.9$. Once an edge's one-time discovery bonus is exhausted, its Bellman target against an unexplored frontier state ($V(s_{t+1}) = 2.0$) drops to $-0.05 + 0.9 \times 2.0 = 1.75 < 2.0$, pulling $Q(s, a)$ below the optimistic ceiling of untried actions within just two revisits.

**Worked Example:** Suppose initial state $s_0$ has two valid actions $A(s_0) = \{a_1, a_2\}$, where $\delta(s_0, a_1) = s_1$ ($s_1 \neq s_0$, retaining at least one untried outgoing action so $V(s_1) = 2.0$) while $a_2$ remains untried at $Q_0(s_0, a_2) = 2.0$:
1. *First traversal (discovery, $r = +1.0$):* Tie-breaking at $t = 0$ selects $a_1$, discovering $\tau_1 = (s_0, a_1, s_1) \notin E_{\text{vis}}$. With Bellman target $1.0 + 0.9 \times 2.0 = 2.80$ and $\alpha = 0.5$, the action value updates from $Q_0(s_0, a_1) = 2.0$ to $Q_1(s_0, a_1) = 2.0 + 0.5 \times (2.80 - 2.0) = 2.40$.
2. *First revisit ($r = -0.05$):* At $t = 0$ of a subsequent episode (no preceding transition), greedy selection picks $a_1$ ($2.40 > 2.00$) and incurs $r = -0.05$. Because the target falls to $-0.05 + 0.9 \times 2.0 = 1.75 < 2.0$, the estimate contracts sharply to $Q_2(s_0, a_1) = 2.40 + 0.5 \times (1.75 - 2.40) = 2.075$.
3. *Second revisit ($r = -0.05$):* One additional revisit at $t = 0$ updates the estimate to $Q_3(s_0, a_1) = 2.075 + 0.5 \times (1.75 - 2.075) = 1.9125 < 2.0 = Q_0(s_0, a_2)$. At the very next visit to $s_0$, $\arg\max_{a \in A(s_0)} Q(s_0, a)$ switches deterministically to the untried branch $a_2$, systematically sweeping unexplored transitions before routing through deeper states.

---

### C. Bellman Update Rule and Epsilon-Greedy Exploration

Following each interaction tuple $(s_t, a_t, r_t, s_{t+1})$, the tabular Q-Learning agent [14] updates its action-value table via `(1)`:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma V(s_{t+1}) - Q(s_t, a_t) \right], \quad V(s_{t+1}) = \begin{cases} \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a'), & \text{if } A(s_{t+1}) \neq \emptyset \\ 0.0, & \text{if } A(s_{t+1}) = \emptyset \end{cases} \tag{1}$$
where unvisited valid pairs $(s, a)$ default on lookup to $q_{\text{init}} = 2.0$, $\alpha = 0.5$ is the learning rate, $\gamma = 0.9$ propagates downstream exploration potential backward from deeper protocol states, and $V(s_{t+1}) = 0.0$ enforces the zero boundary condition at sink states ($A(s_{t+1}) = \emptyset$).

At each non-terminal state $s_t$ ($A(s_t) \neq \emptyset$), actions are chosen under an **$\epsilon$-greedy** policy with $\epsilon = 0.2$: with probability $\epsilon$, the agent samples $a_t \sim \mathcal{U}(A(s_t))$ uniformly at random to sustain stochastic exploration; with probability $1 - \epsilon = 0.8$, it exploits the learned table by sampling uniformly among near-tied maximizers $\{a \in A(s_t) \mid \max_{a' \in A(s_t)} Q(s_t, a') - Q(s_t, a) < 10^{-9}\}$.

---

### D. Algorithm 1 and Fixed-Ratio Phase 1 (Q-Seeding) Handover

```text
Algorithm 1: Tabular Q-Learning with Optimistic Initialization (Standalone, Q-Seeding, & Adaptive Handover)
--------------------------------------------------------------------------------
Input : Deterministic FSM environment M = (S, s0, I, O, delta, lambda) with run budget B_run,
        max episode length K, learning rate alpha, discount factor gamma,
        exploration rate epsilon, optimistic initial value q_init,
        optional adaptive handover params (adaptive_handover, B_min, W, theta_d, P_pat, theta_reset).
Output: Learned action-value table Q and collected episode records E_raw
        (or collected test suite T when executed in standalone Q-Learning mode).

 1: start_steps <- M.total_steps; target_budget <- min(M.budget, start_steps + B_run)
 2: min_target <- start_steps + min(target_budget - start_steps, B_min)  // if adaptive_handover
 3: Initialize sparse table Q <- empty map (unseen valid pairs default to q_init)
 4: Initialize episode log E_raw <- empty list; sliding window W_buf <- empty deque(maxlen=W)
 5: phase_steps <- 0; non_self_resets <- 0; low_disc_streak <- 0
 6: while M.total_steps < target_budget do
 7:     s <- M.reset()                                                     // 0 env steps
 8:     a_ep <- empty list; R_ep <- 0.0; U_ep <- empty set
 9:     steps_before <- M.total_steps
10:     for t = 0 to K - 1 do
11:         if M.total_steps >= target_budget then break
12:         A_valid <- M.get_valid_actions(s)
13:         if A_valid is empty then break
14:         if rand() < epsilon then
15:             a <- UniformChoice(A_valid)
16:         else
17:             q_max <- max_{x in A_valid} LookupQ(Q, s, x, q_init)
18:             A_best <- { x in A_valid : |LookupQ(Q, s, x, q_init) - q_max| < 1e-9 }
19:             a <- UniformChoice(A_best)
20:         end if
21:         (s_next, r, done, info) <- M.step(a)                           // total_steps += 1
22:         A_next <- M.get_valid_actions(s_next)
23:         V_next <- max_{x in A_next} LookupQ(Q, s_next, x, q_init) if A_next != empty else 0.0
24:         q_old <- LookupQ(Q, s, a, q_init)
25:         Q[(s, a)] <- q_old + alpha * (r + gamma * V_next - q_old)
26:         Append a to a_ep; R_ep <- R_ep + r; U_ep <- U_ep U {(s, a, s_next)}
27:         if adaptive_handover then
28:             Append max(r, 0.0) to W_buf; phase_steps <- phase_steps + 1
29:             if s != s0 and s_next == s0 then non_self_resets <- non_self_resets + 1
30:         end if
31:         s <- s_next
32:         if done or info.budget_exhausted or M.total_steps >= target_budget then break
33:     end for
34:     if a_ep is not empty then Append (R_ep, |U_ep|, a_ep) to E_raw
35:     if M.total_steps == steps_before then break
36:     if adaptive_handover and M.total_steps >= min_target and |W_buf| >= min(W, max(1, B_min)) then
37:         d_W <- sum(W_buf) / |W_buf|; r_reset <- non_self_resets / max(1, phase_steps)
38:         theta_eff <- 0.5 * theta_d if r_reset >= theta_reset else theta_d
39:         if d_W < theta_eff then
40:             low_disc_streak <- low_disc_streak + 1
41:             if low_disc_streak >= P_pat then break                     // early handover to Phase 2
42:         else
43:             low_disc_streak <- 0
44:         end if
45:     end if
46: end while
47: return (Q, E_raw)   // or M.get_test_suite() -> T in standalone Q-Learning mode
--------------------------------------------------------------------------------
```

Algorithm 1 serves three unified roles in our experimental framework:
1. **Standalone Q-Learning:** Executes with `adaptive_handover = False` across the full interaction budget $B_{\text{run}} = B$ ($3{,}000$ or $10{,}000$ steps) and returns the test suite $T$ automatically collected by the environment from all episodes that uncover at least one new transition or transition pair.
2. **Fixed-Ratio Phase 1 – Q-Seeding (`Q-GA`, `Q-GA-Seed`, and `Q-GA-NoCross`):** Executes with `adaptive_handover = False` for $B_1 = \min(B_{\text{avail}}, \max(1, \lfloor \rho \cdot B_{\text{avail}} \rfloor))$ steps with locked seeding ratio $\rho = 0.5$ ($B_1 = 1{,}500$ when $B = 3{,}000$; $B_1 = 5{,}000$ when $B = 10{,}000$). Upon completing Phase 1, Algorithm 1 hands over two artifacts directly to Phase 2 (Algorithm 2) without any surrogate value approximation: (a) the **learned action-value table $Q(s, a)$**, encoding high optimistic values on unvisited frontier transitions and depressed estimates on exhausted loops and reset traps, and (b) the **episode trajectory log $\mathcal{E}_{\text{raw}}$** containing $(R_{\text{ep}}, |U_{\text{ep}}|, \mathbf{a}_{\text{ep}})$ records. Phase 2 merges $\mathcal{E}_{\text{raw}}$ with newly recorded suite cases, ranks unique sequences lexicographically by $(|U(\mathbf{a})|, R_{\text{ep}}(\mathbf{a}), |\mathbf{a}|)$ to select up to $N = 12$ high-coverage seed individuals, and statically reconstructs them on $\delta$ at **zero `env.step()` cost**, preserving all $B_2 = B - B_1$ remaining steps for Q-Guided Frontier Mutation and evolutionary search.
3. **Adaptive-Handover Phase 1 (`Q-GA-Adap`):** Enables online discovery and reset-rate monitoring (`adaptive_handover = True`), dynamically choosing the handover step within bounded budget ratios $[\rho_{\min}, \rho_{\max}]$ as detailed in Section IV-E.

---

### E. Adaptive Phase Handover (`Q-GA-Adap`)

While a fixed 50%/50% split ($\rho = 0.5$) provides strong cross-protocol robustness, protocol topologies vary widely in when tabular Q-Learning begins to stall. On deep or trap-heavy protocols (e.g., `GnuTLS_3.3.8_client_full`, `BitVise2`), single-phase Q-Learning exhausts reachable shallow edges early and benefits from handing over sooner to Phase 2 Q-Guided Frontier Mutation; conversely, on shallow, reset-rich or open-branching graphs (e.g., `ActiveMQ__two_client_will_retain`, `TCP_Linux_Server`), Q-Learning sustains high step-level discovery past 50% of the budget, making a rigid $\rho = 0.5$ switch premature.

To adapt the handover point online using only online interaction feedback (**0 extra `env.step()` cost** and no static graph inspection), `Q-GA-Adap` bounds Phase 1 between $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$, corresponding to minimum step floor $B_{1,\min} = \min(B_{\text{avail}}, \max(1, \lfloor \rho_{\min} B_{\text{avail}} \rfloor))$ and ceiling $B_{1,\max} = \min(B_{\text{avail}}, \max(B_{1,\min}, \lfloor \rho_{\max} B_{\text{avail}} \rfloor))$. During Phase 1, Algorithm 1 maintains two lightweight online statistics:
1. **Sliding-Window Discovery Rate ($d_W$):** A fixed-length sliding window of $W = 200$ steps tracks the positive coverage reward $\max(r_u, 0) \in \{0.0, 0.5, 1.0\}$ at each interaction step:
   $$d_W = \frac{1}{W}\left(\#\text{new\_trans} + 0.5 \cdot \#\text{new\_pair}\right)$$
   Measuring positive discovery reward per step directly reflects how productively Phase 1 continues expanding both transitions ($+1.0$) and transition pairs ($+0.5$).
2. **Observed Non-Self Reset Rate ($r_{\text{reset}}$):** The cumulative fraction of Phase 1 steps that transition back to the initial state $s_0$ from a non-initial state:
   $$r_{\text{reset}} = \frac{\#\{(s_u, a_u, s_{u+1}) \mid s_u \neq s_0 \land s_{u+1} = s_0\}}{\max(1, \text{phase\_steps})}$$
   A non-trivial reset rate identifies shallow, reset-rich protocols where online Q-Learning naturally revisits $s_0$ frequently and stays productive longer without prefix-preservation overhead.

At the end of each episode once Phase 1 has executed at least $B_{1,\min}$ steps and populated the window, `Q-GA-Adap` computes a reset-aware effective handover threshold:
$$\theta_{\text{eff}} = \begin{cases} 0.5 \cdot \theta_d, & \text{if } r_{\text{reset}} \ge \theta_{\text{reset}} \\ \theta_d, & \text{otherwise} \end{cases}$$
Whenever $d_W < \theta_{\text{eff}}$, an episode-level patience counter increments (`low_disc_streak += 1`); otherwise it resets to zero. Once `low_disc_streak` reaches `patience_episodes` ($P_{\text{pat}}$) consecutive episodes—or Phase 1 reaches its upper cap $B_{1,\max}$—Phase 1 terminates immediately and hands over $(Q, \mathcal{E}_{\text{raw}})$ to Phase 2 with the full remaining budget $B_2 = B - B_1^{\text{actual}}$.

**Disjoint Hyperparameter Tuning (`T1`).** Six candidate handover configurations (`T1`--`T6`) were evaluated strictly on the disjoint tuning seeds `1--5` across all seven v2 benchmarks ($210$ runs, logged in `results/tuning_n2_adap.csv`) before locking official evaluation on seeds `101--130` [12]. Configuration **`T1`** ($W = 200$, $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$, $\theta_d = 0.085$, $P_{\text{pat}} = 2$, $\theta_{\text{reset}} = 0.02$) achieved the highest seven-benchmark mean Transition Coverage (`72.10%`) and Norm. AUC-TC (`42.59%`) with an overall mean realized Phase 1 share of $\bar{\rho} = 0.5335$. Crucially, `T1` automatically separated protocol regimes without model-specific tuning: handing over early on `GnuTLS` ($\bar{\rho} = 0.2787$), `BitVise2` ($\bar{\rho} = 0.2824$), and `OpenSSH-8.8p1` ($\bar{\rho} = 0.2884$), while extending Phase 1 on reset-rich `ActiveMQ` ($\bar{\rho} = 0.8000$) and open-branching `TCP_Linux_Server` ($\bar{\rho} = 0.7212$).

---

### F. Individual Encoding and Population Initialization (GA & Q-Seeding)

Consider a deterministic Mealy/FSM model $M = (S, s_0, I, O, \delta, \lambda)$, where $S$ is a finite set of states, $s_0 \in S$ is the initial state, $I$ is a finite set of input events, $O$ is a finite set of observable outputs, $\delta: S \times I \rightharpoonup S$ is the deterministic partial transition function, $\lambda: S \times I \rightharpoonup O$ is the output function, and $E = \{(s, a, \delta(s, a)) \mid (s, a) \in \operatorname{dom}(\delta)\}$ is the set of valid transitions. At each state $s \in S$, the set of valid input events is $A(s) = \{a \in I \mid (s, a) \in \operatorname{dom}(\delta)\}$. A state $s$ with $A(s) = \emptyset$ is a terminal (sink) state.

#### Individual Encoding
In the evolutionary search space of the Genetic Algorithm (GA), each individual represents a valid test case as a triple:
$$x = (\mathbf{a}, \mathbf{s}, F(x))$$
where:
- $\mathbf{a} = (a_0, a_1, \dots, a_{L-1}) \in I^L$ is a valid input sequence of variable length $1 \le L \le K$ (with maximum episode length $K = 20$), satisfying $a_t \in A(s_t)$ for all $0 \le t < L$;
- $\mathbf{s} = (s_0, s_1, \dots, s_{L-1}) \in S^L$ is the corresponding state trace immediately prior to each event, satisfying $s_{t+1} = \delta(s_t, a_t)$;
- $F(x) \in \mathbb{R}$ is the fitness score reflecting both exploration discovery and structural transition diversity.

Storing the state trace $\mathbf{s}$ alongside $\mathbf{a}$ enables constant-time lookup of the exact state at every gene position during Q-Guided Frontier Mutation.

#### Population Initialization and Q-Seeding Handover
The initial population $P_0$ of size $N$ (default $N = 12$) is constructed according to the algorithm configuration:
1. **Random Initialization (Pure GA and Q-GA-Mut):** Each individual $x \in P_0$ is generated via online environment rollout from an empty candidate sequence $\mathbf{a}_{\text{cand}} = ()$ using Dynamic Repair (Section IV-G), consuming steps from the budget $B$.
2. **Guided Initialization from Phase 1 (Q-GA, Q-GA-Seed, Q-GA-NoCross, and Q-GA-Adap):** In Phase 1 (Q-Seeding), Tabular Q-Learning (Algorithm 1) executes within the budget:
   $$B_1 = \min\!\left(B_{\text{avail}},\, \max\!\left(1,\, \lfloor \rho \cdot B_{\text{avail}} \rfloor\right)\right)$$
   with fixed ratio $\rho = 0.5$ in `Q-GA` ($B_1 = 1{,}500$ when $B = 3{,}000$; $B_1 = 5{,}000$ when $B = 10{,}000$), or dynamically determined within $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$ via the `T1` adaptive handover rule ($W = 200$, $d_W$, $r_{\text{reset}}$) in `Q-GA-Adap`, producing the learned action-value table $Q: S \times I \to \mathbb{R}$ and the union of all Phase 1 episodes and newly collected test-suite cases. Duplicate sequences are deduplicated (retaining the highest recorded episode reward $R_{\text{ep}}$) and ranked in descending lexicographical order of:
   $$\operatorname{rank}(\mathbf{a}) = \left(|U(\mathbf{a})|,\, R_{\text{ep}}(\mathbf{a}),\, |\mathbf{a}|\right)$$
   where $|U(\mathbf{a})|$ is the number of distinct valid transitions traversed by $\mathbf{a}$ on $\delta$, $R_{\text{ep}}(\mathbf{a})$ is the cumulative episode reward, and $|\mathbf{a}|$ is the sequence length. The top $N$ sequences form the seed pool $\mathcal{E}_{\text{seed}}$.

To preserve the entire Phase 2 budget ($B_2 = B - B_1$) for evolutionary search, each sequence $\mathbf{a} \in \mathcal{E}_{\text{seed}}$ is statically reconstructed into an individual $x \in P_0$ on $\delta$ at **zero environment-step cost**, retaining its valid prefix and assigning a baseline structural fitness $F_{\text{struct}}(x) = 0.2 \cdot |U(x)|$. If $|\mathcal{E}_{\text{seed}}| < N$, remaining slots in $P_0$ are filled via online rollout within $B_2$.

---

### G. Static Prefix Tracing and Online Dynamic Repair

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

### H. Structural Fitness, Elite Re-calibration, and Budget Control

#### Reward Function and Structural Fitness
At each step $t$, executing $a_t \in A(s_t)$ transitions the FSM to $s_{t+1} = \delta(s_t, a_t)$, forming transition $\tau_t = (s_t, a_t, s_{t+1}) \in E$ and (for $t \ge 1$) transition pair $\pi_t = (\tau_{t-1}, \tau_t)$. Let $E_{\text{vis}}$ and $P_{\text{vis}}$ denote the globally covered transitions and transition pairs prior to step $t$. The environment returns the shaped scalar reward:
$$r_t = \begin{cases} +1.0, & \text{if } \tau_t \notin E_{\text{vis}} \\ +0.5, & \text{if } \tau_t \in E_{\text{vis}} \text{ and } \pi_t \notin P_{\text{vis}} \\ -0.05, & \text{otherwise (repeated or invalid step)} \end{cases}$$

For an individual $x$ completing $L$ steps, let $R_{\text{ep}}(x) = \sum_{t=0}^{L-1} r_t$ be the cumulative episode reward, $U(x) = \{\tau_0, \dots, \tau_{L-1}\}$ be the set of distinct transitions traversed, and $D(x) = \sum_{t=0}^{L-1} \mathbb{I}\!\left[\tau_t \notin E_{\text{vis}}^{(t)} \lor \left(t \ge 1 \land \pi_t \notin P_{\text{vis}}^{(t)}\right)\right]$ be the number of new discoveries in that episode. The **Structural Fitness** is defined as:
$$F(x) = R_{\text{ep}}(x) + 0.2 \cdot |U(x)| + 0.5 \cdot D(x) \tag{2}$$

This formulation mitigates reward depletion in later generations: once shallow branches are saturated and most steps yield $-0.05$, the structural term $0.2 \cdot |U(x)|$ preserves selection pressure toward diverse, non-looping trajectories, while $0.5 \cdot D(x)$ amplifies individuals that uncover new transitions or transition pairs.

#### Elite Re-calibration
Because discovery rewards ($+1.0, +0.5$) are granted only once per transition or pair, retaining the historical fitness of early-generation elites would allow shallow first-generation individuals to permanently dominate selection. Therefore, when elites are carried over to the next generation without re-evaluation (0 steps), their fitness is recalibrated to their baseline structural score:
$$F_{\text{struct}}(x) = 0.2 \cdot |U(x)|$$

#### Test Suite Collection and Strict Budget Control
Every completed episode is automatically added (deduplicated) to the test suite $T$ if and only if it contributes at least one new transition or transition pair ($D(x) \ge 1$). All algorithms share a hard global budget cap of $\text{total\_steps} \le B$ ($B = 3{,}000$ for the four 13--21-state benchmarks and $B = 10{,}000$ for the three 37--66-state benchmarks); environment resets and static simulations on $\delta$ do not increment $\text{total\_steps}$.

---

### I. Evolutionary Operators and Q-Guided Frontier Mutation

At each generation $g$, the next population $P_{g+1}$ of size $N = 12$ is constructed via four sequential operators:

1. **Elitism:** Copy the top $N_e = 2$ individuals from $P_g$ into $P_{g+1}$ and recalibrate their fitness to $F_{\text{struct}}(x)$ (0 steps).
2. **Tournament Selection:** Sample a subset $\mathcal{C} \subseteq P_g$ of size $k_{\text{tour}} = 3$ without replacement and select $x^* = \arg\max_{x \in \mathcal{C}} F(x)$ as a parent.
3. **Single-Point Crossover:** With probability $p_c = 0.8$ (when $|\mathbf{a}^{(1)}|, |\mathbf{a}^{(2)}| \ge 2$), sample $c \sim \mathcal{U}\{1, \min(|\mathbf{a}^{(1)}|, |\mathbf{a}^{(2)}|) - 1\}$ and form $\mathbf{a}_{\text{raw}} = (\mathbf{a}^{(1)}_{0:c} \mathbin{\|} \mathbf{a}^{(2)}_{c:})[0:K]$; otherwise copy $\mathbf{a}_{\text{raw}} = \mathbf{a}^{(1)}$. Apply Static Prefix Tracing on $\delta$ to obtain $\mathbf{a}_{\text{child}}$ and $\mathbf{s}_{\text{ref}}$.
4. **Q-Guided Frontier Mutation and Online Q-Update:** With probability $p_m = 1.0$ (when $|\mathbf{a}_{\text{child}}| > 0$, following high individual-level mutation practice in SBST [6]), let $A'(s_t) = A(s_t) \setminus \{a_{\text{child}, t}\}$ if $|A(s_t)| > 1$, else $A(s_t)$, for each position $t$ with state $s_t = s_{\text{ref}, t}$.
   - In Pure GA and Q-GA-Seed, the mutation index $i \sim \mathcal{U}\{0, |\mathbf{a}_{\text{child}}| - 1\}$ and replacement action $a'_i \sim \mathcal{U}(A'(s_i))$ are chosen uniformly at random.
   - In Q-GA and Q-GA-Mut, the algorithm applies **Q-Guided Frontier Mutation**: it scans $\mathbf{s}_{\text{ref}}$ to select a frontier position $i$ whose state holds the highest Q-table potential (i.e., still has unvisited outgoing transitions near the optimistic ceiling $q_{\text{init}} = 2.0$, breaking ties uniformly at random):
     $$i \sim \mathcal{U}\!\left(\arg\max_{0 \le t < |\mathbf{a}_{\text{child}}|} \max_{a \in A'(s_t)} Q(s_t, a)\right)$$
     and then greedily selects the replacement action (breaking ties uniformly):
     $$a'_i \sim \mathcal{U}\!\left(\arg\max_{a \in A'(s_i)} Q(s_i, a)\right)$$
     where unvisited $(s, a)$ pairs default to Optimistic Initial Values $Q(s, a) = q_{\text{init}} = 2.0$ [13]. After setting $a_{\text{child}, i} \leftarrow a'_i$, the suffix after $i$ is truncated ($\mathbf{a}_{\text{child}} \leftarrow \mathbf{a}_{\text{child}}[0:i+1]$) for Dynamic Repair during rollout.
   - Concurrently, at every interaction step $(s_t, a_t, r_t, s_{t+1})$ during evaluation of Q-GA and Q-GA-Mut, the Q-table is updated online via the Bellman rule:
     $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$
     with $\alpha = 0.5$, $\gamma = 0.9$, optimistic lookup default $q_{\text{init}} = 2.0$, and terminal boundary $0.0$ when $A(s_{t+1}) = \emptyset$.

**Technical Rationale:** Under Optimistic Initial Values ($q_{\text{init}} = 2.0$, $\alpha = 0.5$) [13], unvisited transitions remain at $2.0$, whereas repeated transitions and reset traps quickly decay below $2.0$ once their one-time discovery reward is exhausted. Selecting the mutation point at the highest-potential frontier state prevents wasting steps replaying saturated prefixes and directs branching immediately toward unexplored regions, while $\epsilon_{\text{rep}}$-greedy Dynamic Repair ($\epsilon_{\text{rep}} = 0.2$) preserves suffix diversity.

#### Algorithm 2: Q-Learning Guided Genetic Algorithm (Q-GA)

```text
Algorithm 2: Q-Learning Guided Genetic Algorithm (Q-GA)
--------------------------------------------------------------------------------
Input : Deterministic FSM M = (S, s0, I, O, delta, lambda) with budget B,
        max episode length K, seeding ratio rho, population size N,
        tournament size k_tour, crossover rate p_c, mutation rate p_m,
        elite size N_e, Q-learning params (alpha, gamma, epsilon, q_init),
        ablation flags (use_q_seeding, use_q_mutation).
Output: Automatically collected test suite T.

 1: B_avail <- B - total_steps
 2: if use_q_seeding = True then
 3:     B_1 <- min(B_avail, max(1, floor(rho * B_avail)))
 4:     (Q, E_raw) <- RunPhase1_QLearning(M, B_1, alpha, gamma, epsilon, q_init) // Algorithm 1
 5:     E_seed <- SelectTopRanked(E_raw U NewSuiteCases, N)                      // by (|U|, R_ep, |a|)
 6:     P <- { ReconstructStatic(seq, delta) : seq in E_seed }                   // 0 env steps
 7: else
 8:     P <- empty list
 9:     Q <- empty table if use_q_mutation = True else None
10: end if
11: if use_q_mutation = False then
12:     Q <- None                                                                // isolate Q-GA-Seed
13: end if
14: while |P| < N and total_steps < B do                                         // fill remaining slots
15:     x <- EvaluateAndRepair(empty_seq, M, Q, use_q_mutation, alpha, gamma, q_init)
16:     P <- P U {x}
17: end while
18: while total_steps < B and |P| > 0 do
19:     Sort P in descending order of F(x)
20:     P_next <- { (e.a, e.s, 0.2 * |U(e)|) : e in P[0 : N_e] }                 // Elitism (0 steps)
21:     while |P_next| < N and total_steps < B do
22:         p1 <- TournamentSelection(P, k_tour)
23:         p2 <- TournamentSelection(P, k_tour)
24:         if |p1.a| >= 2 and |p2.a| >= 2 and rand() < p_c then
25:             c <- UniformInt(1, min(|p1.a|, |p2.a|) - 1)
26:             a_raw <- (p1.a[0:c] || p2.a[c:])[0:K]
27:         else
28:             a_raw <- Copy(p1.a)
29:         end if
30:         (a_child, s_ref) <- TraceValidPrefix(a_raw, delta)                   // 0 env steps
31:         if |a_child| > 0 and rand() < p_m then
32:             if use_q_mutation = True and Q != None then
33:                 i <- UniformChoice(argmax_{0 <= t < |a_child|} max_{a in A'(s_ref[t])} Q(s_ref[t], a))
34:                 s <- s_ref[i]
35:                 A_cand <- (A(s) \ {a_child[i]}) if |A(s)| > 1 else A(s)
36:                 a_new <- UniformChoice(argmax_{a in A_cand} Q(s, a))         // Q-Guided Frontier Mutation
37:             else
38:                 i <- UniformInt(0, |a_child| - 1)
39:                 s <- s_ref[i]
40:                 A_cand <- (A(s) \ {a_child[i]}) if |A(s)| > 1 else A(s)
41:                 a_new <- UniformChoice(A_cand)
42:             end if
43:             a_child <- a_child[0:i] || (a_new)                               // truncate suffix
44:         end if
45:         if total_steps >= B then break
46:         x_child <- EvaluateAndRepair(a_child, M, Q, use_q_mutation, alpha, gamma, q_init)
47:         P_next <- P_next U {x_child}
48:     end while
49:     P <- P_next
50: end while
51: return T
--------------------------------------------------------------------------------
Note: Inside EvaluateAndRepair(a_cand, ...), each step t in [0, K-1] preserves
a_cand[t] if valid at s_t, else applies Dynamic Repair (eps_rep=0.2 greedy on Q
with optimistic default q_init=2.0 if use_q_mutation and Q != None, else uniform
random); updates Q online via Bellman rule whenever Q != None (terminal max_next_q=0.0);
and computes F(x) = R_ep + 0.2|U| + 0.5*D.
```

---

### J. Ablation Study Design (RQ3), Pure GA Validation, and Final Hyperparameters

To isolate the individual contribution and synergy of Q-Seeding (Phase 1), Q-Guided Frontier Mutation with online Q-updates (Phase 2), and Single-Point Crossover (Phase 2), we evaluate eight distinct algorithm configurations under the same fixed interaction budget $B$ ($B = 3{,}000$ for the four original benchmarks and $B = 10{,}000$ for the three large v2 benchmarks, with $K = 20$):

**TABLE II: Eight-Configuration Experimental and Ablation Design (RQ1–RQ3)**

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

Across all seven Automata Wiki protocol benchmarks (13--66 states, 1,680 independent runs over 30 random seeds `101--130`, strictly disjoint from the `1--5` tuning seeds [12]), statistical significance is evaluated using the two-sided Mann--Whitney U test ($\alpha = 0.05$) with global Holm--Bonferroni correction across $m = 672$ primary hypothesis tests ($m = 168$ auxiliary tests for `ms_change_output` and `steps_to_max_cov`) and Vargha--Delaney $\hat{A}_{12}$ effect sizes, including `Deep-MS` (`min_depth_to_kill >= 5`).

#### Independent Mutation-Rate Validation for Pure GA (`ga_tuned`)
To address potential hyperparameter-fairness concerns that locking $p_m = 1.0$ could handicap the standalone `Pure GA` baseline, we conducted an independent grid search over $p_m \in \{0.1, 0.2, 0.3, 0.5, 0.8, 1.0\}$ strictly on the disjoint tuning seeds `1--5` across all seven v2 benchmarks ($210$ runs, recorded in `results/tuning_n3_ga_pm.csv`):

**TABLE III: Independent Pure GA Mutation-Rate Validation (`ga_tuned`, Disjoint Seeds `1–5`, 210 Runs)**

| $p_m$ | Mean TC (7 models) | Mean TPC (7 models) | Pooled TC (`mean ± std`) | Pooled TPC (`mean ± std`) | Avg. Suite $\to$ Compacted |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | 29.90% | 12.52% | 29.90% ± 22.79% | 12.52% ± 8.57% | 85.7 $\to$ 63.6 |
| 0.2 | 33.57% | 14.57% | 33.57% ± 24.43% | 14.57% ± 9.61% | 106.6 $\to$ 78.7 |
| 0.3 | 34.83% | 16.23% | 34.83% ± 25.92% | 16.23% ± 11.35% | 118.7 $\to$ 86.5 |
| 0.5 | 38.16% | 18.52% | 38.16% ± 26.38% | 18.52% ± 12.93% | 143.8 $\to$ 105.8 |
| 0.8 | 40.98% | 21.00% | 40.98% ± 27.77% | 21.00% ± 15.00% | 168.8 $\to$ 126.3 |
| **1.0** | **43.22%** | **22.59%** | **43.22% ± 28.03%** | **22.59% ± 15.90%** | **184.6 $\to$ 140.2** |

Pure GA performance increases monotonically with $p_m$, reaching its optimum at $p_m = 1.0$ (ranking first on **7/7** benchmarks for TPC and **4/7** for TC). Because mutation is paired with suffix truncation and Online Dynamic Repair, higher $p_m$ prevents wasting steps replaying identical parent trajectories. Consequently, `ga_tuned` locks $p_m = 1.0$, confirming that the shared `Pure GA` configuration ($p_m = 1.0$) is already optimal for the evolutionary baseline and requires no redundant official runs.

#### Post-hoc Greedy Set-Cover Suite Compaction
Because the environment collects every episode that yields at least one new discovery, the raw test suite $T$ approaches the upper bound $B / K$ (e.g., $\approx 150$ test cases at $B = 3{,}000$, or $\approx 470$ at $B = 10{,}000$), accumulating earlier cases whose coverage is subsumed by later trajectories. To reduce suite size without consuming any additional SUT interaction budget, we apply an offline post-processing compaction procedure (`compact_test_suite`, **0 `env.step()` cost**):

1. **Static Coverage Extraction:** Each candidate test case $\mathbf{a}_j \in T$ is statically simulated from $s_0$ on the transition map $\delta$ (stopping if an invalid event is encountered) to compute its covered transition set $U(\mathbf{a}_j)$ and, when `preserve_pairs=True`, its covered transition-pair set $P(\mathbf{a}_j)$. Let $\mathcal{U}_{\text{rem}} = \bigcup_j U(\mathbf{a}_j)$ and $\mathcal{P}_{\text{rem}} = \bigcup_j P(\mathbf{a}_j)$.
2. **Greedy Selection with Deterministic Tie-Breaking:** While $\mathcal{U}_{\text{rem}} \neq \emptyset$ or $\mathcal{P}_{\text{rem}} \neq \emptyset$, select the unused test case $\mathbf{a}_j$ maximizing the uncovered coverage gain:
   $$\operatorname{gain}(\mathbf{a}_j) = |U(\mathbf{a}_j) \cap \mathcal{U}_{\text{rem}}| + |P(\mathbf{a}_j) \cap \mathcal{P}_{\text{rem}}|$$
   breaking ties first in favor of shorter sequence length ($-|\mathbf{a}_j|$) and then earlier index order ($-j$) to guarantee determinism. Add $\mathbf{a}_j$ to $T_{\text{comp}}$ and remove $U(\mathbf{a}_j)$ and $P(\mathbf{a}_j)$ from $\mathcal{U}_{\text{rem}}$ and $\mathcal{P}_{\text{rem}}$.

This procedure guarantees $|T_{\text{comp}}| \le |T|$ while preserving **100%** of the achieved transition and transition-pair coverage at zero online interaction cost.

#### Final Locked Hyperparameters

**TABLE IV: Final Locked Hyperparameters for Official Evaluation (`seeds 101–130`)**

| Symbol | Parameter Description | Locked Value | Configuration Basis |
|---|---|---|---|
| $B$ | Maximum interaction step budget | 3,000 (13--21 states) / 10,000 (37--66 states) | Fixed per benchmark scale |
| $K$ | Maximum test case / episode length | 20 steps | Fixed across all experiments |
| $\rho$ | Phase 1 Q-Seeding budget ratio | 0.5 (`Q-GA`) / $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$ (`Q-GA-Adap`, $W = 200$, $d_W < 0.085$, $r_{\text{reset}} \ge 0.02$, `T1`) | Tuned on disjoint seeds `1--5` |
| $N$ | GA population size | 12 individuals | Tuned on disjoint seeds `1--5` |
| $k_{\text{tour}}$ | Tournament selection size | 3 individuals | Standard GA setting |
| $p_c$ | Single-point crossover rate | 0.8 (`0.0` in `Q-GA-NoCross`) | Standard GA setting / Ablation 3 |
| $p_m$ | Individual-level mutation rate | 1.0 (validated for `Pure GA` too) | Tuned on disjoint seeds `1--5` [6] |
| $N_e$ | Elitism size | 2 individuals | Standard GA setting |
| $\alpha, \gamma, \epsilon, q_{\text{init}}$ | Q-Learning rate, discount, exploration, optimistic init | 0.5, 0.9, 0.2, 2.0 | Synchronized with Q-Learning [13] |
| $\epsilon_{\text{rep}}$ | Exploration rate in Q-guided Dynamic Repair | 0.2 | Synchronized with Phase 1 $\epsilon$ |

---

## V. Experimental Setup

### A. Benchmark Systems and Experimental Environment

To evaluate external validity across both medium- and large-scale stateful software, we selected seven learned Mealy machine benchmarks from Automata Wiki [20] covering four industrial protocol families: `TCP_Windows8_Client` and `TCP_Linux_Server` (TCP) [21], `GnuTLS_3.3.8_client_full` (TLS) [22], `ActiveMQ__two_client_will_retain` (MQTT) [23], and `Dropbear-v2020.81`, `OpenSSH-8.8p1`, and `BitVise2` (SSH) [24]. Note that three of the seven benchmarks are SSH implementations and two are TCP stacks, reflecting the availability of large, input-complete learned models in the public repository; we acknowledge this protocol skew in Section VII-B. Each Graphviz `.dot` model (archived in `raw_dot/` for provenance) was parsed into a unified deterministic JSON representation that separates `input / output` Mealy labels, preserves explicit initial states (e.g., state `5` in `GnuTLS_3.3.8_client_full`), and enforces determinism. Together, the seven models span 13–66 states, 130–858 transitions, and 1,300–11,154 transition pairs, combining multi-step protocol flows with reset and session-closing traps. Table V summarizes their structural properties and five-operator audited mutant counts.

**TABLE V: Structural Properties and Five-Operator Audited Mutant Counts of the Seven Official Benchmarks ($K = 20$)**

| Benchmark System | Protocol | Source | $B$ | States ($\|S\|$) | Inputs ($\|I\|$) | Outputs ($\|O\|$) | Transitions ($\|E\|$) | Pairs | Valid Mutants (5 ops) | Deep Mutants (`depth >= 5`) | Max Dist. Depth |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TCP_Windows8_Client` | TCP | [21] | 3,000 | 13 | 10 | 12 | 130 | 1,300 | 3,120 | 1,203 | 6 |
| `GnuTLS_3.3.8_client_full` | TLS | [22] | 3,000 | 15 | 12 | 8 | 180 | 2,160 | 3,960 | 1,578 | 8 |
| `ActiveMQ__two_client_will_retain` | MQTT | [23] | 3,000 | 18 | 9 | 21 | 162 | 1,458 | 6,156 | 2,525 | 10 |
| `Dropbear-v2020.81` | SSH | [24] | 3,000 | 21 | 12 | 14 | 252 | 3,024 | 8,568 | 6,370 | 11 |
| `OpenSSH-8.8p1` | SSH | [24] | 10,000 | 37 | 12 | 17 | 444 | 5,328 | 23,532 | 20,148 | 15 |
| `TCP_Linux_Server` | TCP | [21] | 10,000 | 57 | 12 | 9 | 684 | 8,208 | 44,460 | 40,192 | 17 |
| `BitVise2` | SSH | [24] | 10,000 | 66 | 13 | 16 | 858 | 11,154 | 69,498 | 61,716 | 17 |

*Note: All seven benchmarks are input-complete deterministic Mealy machines; therefore, `change_event = 0`, `add_transition = 0`, and BFS equivalence auditing removes `0` equivalent mutants on every model. The breakdown of valid mutants (`change_target / delete_transition / change_output`) is `1,560/130/1,430` (`TCP_Windows8_Client`), `2,520/180/1,260` (`GnuTLS`), `2,754/162/3,240` (`ActiveMQ`), `5,040/252/3,276` (`Dropbear`), `15,984/444/7,104` (`OpenSSH-8.8p1`), `38,304/684/5,472` (`TCP_Linux_Server`), and `55,770/858/12,870` (`BitVise2`).*

All experiments were executed in Python (3.9–3.12) using NumPy, Pandas, SciPy, and Matplotlib on standard Windows personal computers; because evaluation is budgeted strictly by deterministic interaction steps rather than wall-clock time, results are hardware-independent. We compare eight configurations (`Random Walk`, `Pure GA` with validated $p_m = 1.0$, `Q-Learning`, `Q-GA-Seed`, `Q-GA-Mut`, `Q-GA-NoCross` with $p_c = 0.0$, fixed-split `Q-GA` with $\rho = 0.5$, and adaptive-handover `Q-GA-Adap`) across two scale-tiered budgets: $B = 3,000$ steps for the four original benchmarks (13–21 states) and $B = 10,000$ steps for the three larger models (37–66 states). The maximum episode length is kept fixed at $K = 20$ steps across all seven benchmarks: this exceeds the BFS reachability depth of every large model (9–13 steps) without introducing $K$ as a confounding factor, avoids wasting steps inside disconnect/sink states (all three large models have zero non-self resets to `s0`), and yields up to 500 episodes at $B = 10,000$. Convergence is logged every 50 steps. Following empirical guidelines for randomized software engineering algorithms [12], each `(system, algorithm)` pair is executed across $n = 30$ independent seeds (101–130), totaling 1,680 runs, strictly disjoint from the tuning seeds (1–5). The complete replication package is publicly available at https://github.com/hongtc08/state-test-gen.

### B. System Under Test (SUT) and Mealy Output Oracle
To evaluate the fault-revealing effectiveness of test suites collected from `Environment`, each generated suite $T = \{w_1, \dots, w_m\}$ is replayed independently against the reference model $M$ and each faulty copy (*mutant*) $M'$ via our black-box SUT module.
- **Mealy Output Oracle:** At each step executing $(s_t, a_t)$, if the transition is valid, SUT appends the externally observable output $\lambda(s_t, a_t)$ (falling back to target state $\delta(s_t, a_t)$ for models without explicit output labels) to the execution trace. Comparing external Mealy outputs rather than internal state IDs requires test cases to append distinguishing suffixes to reveal state-transfer faults that produce identical immediate outputs.
- **"INVALID" Convention:** Whenever an event $a_t \notin A(s_t)$ is undefined at the current state (e.g., on mutants created by deleting transitions or changing triggering events), SUT leaves the current state unchanged and records `"INVALID"` in the output trace instead of raising an exception, allowing all behavioral discrepancies to be detected without interrupting evaluation.

### C. Five FSM Mutation Operators, Equivalence Filtering, `Deep-MS`, and Mutation Score
From the reference model $M = (S, s_0, I, O, \delta, \lambda)$, five FSM mutation operators are applied [11]:
1. *change_target*: redirecting a transition $(s, a, s')$ to a different state $s'' \in S \setminus \{s'\}$.
2. *delete_transition*: removing an existing transition from $M$.
3. *change_event*: replacing the triggering event $a$ with an unused event $a' \in I \setminus A(s)$ at source state $s$.
4. *add_transition*: inserting an extra transition back to $s_0$ for an undefined pair $(s, a)$ with $a \notin A(s)$.
5. *change_output* (added in v2): preserving the target state $s'$ while replacing $\lambda(s, a)$ with another label $o' \in O \setminus \{\lambda(s, a)\}$ (supporting optional deterministic seeded sampling via `max_per_edge` / `max_total` for scalability).

A test case $w$ kills mutant $M'$ iff $\text{trace}_M(w) \neq \text{trace}_{M'}(w)$. Following standard mutation testing guidelines [11], we perform an exact breadth-first search (BFS) over the product automaton $(s, s')$ starting from $(s_0, s_0)$ along valid input sequences within length $K = 20$ to exclude equivalent or valid-path unkillable mutants. To scale to large industrial automata, we implement an exact single-delta product-BFS acceleration that skips the shared prefix via precomputed shortest state distances and prunes merged diagonal pairs ($s_1 = s_2$), auditing all nine repository models (including `BitVise2` with 69,498 mutants) in under 1 second with verified parity against general product BFS.

Because all seven Automata Wiki benchmarks are input-complete Mealy machines ($A(s) = I$ at every state, yielding zero *change_event* and *add_transition* mutants), the audit confirms that **100% of generated mutants across all five operators (3,120 to 69,498) are distinguishable within depths 6 to 17** (`0` equivalent mutants). On partial internal FSMs such as `login` (1,034 five-operator mutants), the filter cleanly excludes the 116 *add_transition* mutants that cannot be triggered by valid-action sequences, retaining 918 killable mutants. Table V (Section V-A) summarizes the structural properties and audited mutant counts across all seven official benchmarks.

The overall Mutation Score ($\text{MS}$) is computed over $\mathcal{M}_{\text{valid}}$ as in (3):
$$\text{MS}(T) = \frac{|\{M' \in \mathcal{M}_{\text{valid}} \mid \exists w \in T:\ \text{trace}_M(w) \neq \text{trace}_{M'}(w)\}|}{|\mathcal{M}_{\text{valid}}|} \times 100\% \qquad (3)$$
where $T$ is the test suite, $w \in T$ is an individual test case, and $\text{trace}_M(w)$ and $\text{trace}_{M'}(w)$ denote the observable Mealy output traces produced on $M$ and $M'$. To sharpen fault-detection diagnostics, `evaluate_suite_mutation_breakdown()` additionally reports:
- **`ms_structural`:** MS restricted to the four structural operators (*change_target*, *delete_transition*, *change_event*, *add_transition*).
- **`ms_change_output`:** MS restricted to *change_output* mutants.
- **`Deep-MS` (`deep_ms`):** MS restricted to hard mutants requiring at least 5 steps to distinguish (`min_depth_to_kill >= 5`), isolating deep state-transfer and multi-step suffix-dependent faults.

### D. Statistical Evaluation Protocol (30 Seeds, Holm–Bonferroni `m = 672`, and MS–TC Correlations)
Following Arcuri and Briand [12], we execute **1,680 independent runs** (`7` benchmarks $\times$ `8` distinct algorithms $\times$ `n = 30` seeds `101–130`, strictly disjoint from tuning seeds `1–5` used to configure `Q-GA`, `Q-GA-Adap`, and validate `Pure GA` at $p_m = 1.0$). The four original benchmarks (13–21 states) run under $B = 3,000$, while the three large benchmarks (37–66 states) run under $B = 10,000$; all models share $K = 20$ and 50-step convergence logging to compute Normalized Area Under the Transition Coverage Curve (`Norm. AUC-TC`, 0–100%). Offline Greedy Set-Cover compaction runs post-hoc at zero `env.step()` cost to report `compacted_suite_size` and `compacted_ms`.

Results are summarized as mean $\pm$ standard deviation alongside convergence curves (4+3 multi-panel layout) and Mutation Score boxplots. Pairwise differences are evaluated using the two-sided **Mann–Whitney U test** with global **Holm–Bonferroni multiple-testing correction** across all **`m = 672` primary hypothesis tests** (`7` benchmarks $\times$ `12` comparison pairs $\times$ `8` primary metrics: `TC`, `TPC`, `Norm. AUC-TC`, `MS`, `Deep-MS`, `Suite Size`, `Compacted Suite Size`, and `Compacted MS`) at family-wise significance level $\alpha_{\text{sig}} = 0.05$, with auxiliary metrics (`ms_change_output` and `steps_to_max_cov`) adjusted separately (`m = 168`). Each test is paired with the non-parametric **Vargha–Delaney $\hat{A}_{12}$ effect size**: higher values win for `TC`, `TPC`, `Norm. AUC-TC`, `MS`, `Deep-MS`, and `Compacted MS` ($\hat{A}_{12} > 0.5$), whereas lower values win for `Suite Size`, `Compacted Suite Size`, and `steps_to_max_cov` ($\hat{A}_{12} < 0.5$). An algorithm is claimed to outperform another only when it achieves both a superior direction and $p_{\text{adj}} < 0.05$. Finally, we compute Pearson $r$ and Spearman $\rho$ correlations between `final_trans_cov` and each mutation metric both across `(system, algo)` means (`n = 56`) and across individual runs (`n = 1,680`).

---

## VI. Results

This section presents the empirical evaluation of **Q-GA** and its adaptive-handover variant **Q-GA-Adap** against three standalone baselines (**Random Walk**, **Pure GA** with independently validated $p_m = 1.0$, and **Q-Learning**) and three component ablations (**Q-GA-Seed**, **Q-GA-Mut**, and **Q-GA-NoCross**) across all seven Automata Wiki protocol benchmarks (**1,680 independent runs**: 30 seeds `101–130` $\times$ 8 configurations $\times$ 7 systems). The four original benchmarks (13–21 states) run under $B = 3,000$, while the three large benchmarks (37–66 states) run under $B = 10,000$; all runs share episode cap $K = 20$ and five-operator BFS-audited mutation evaluation (3,120 to 69,498 non-equivalent mutants, including `change_output` and `Deep-MS` at `min_depth >= 5`).

All statistics are derived directly from `results/v2_summary.csv`, `results/v2_stats_summary.csv`, and `results/v2_mannwhitney_results.csv`. Tables VI-A and VI-B summarize the mean $\pm$ standard deviation across all 56 benchmark–algorithm pairs, and Table VII reports key two-sided Mann–Whitney U tests with global **Holm–Bonferroni correction (`m = 672` primary tests, $\alpha_{\text{sig}} = 0.05$)** and **Vargha–Delaney $\hat{A}_{12}$** effect sizes. Across the 672 primary tests, **569** raw comparisons satisfy $p < 0.05$, of which **492** remain statistically significant after global correction ($p_{\text{adj}} < 0.05$, including **447** at $p_{\text{adj}} < 0.001$). Fig. 1 and Fig. 2 visualize the convergence trajectories and Mutation Score distributions across all seven benchmarks (`B = 3,000` top block; `B = 10,000` bottom block).

**TABLE VI-A: Structural Coverage, Convergence AUC, Five-Operator MS, Deep-MS, and Offline Compaction on the Four Original Benchmarks ($B = 3,000$, $K = 20$, $n = 30$ seeds)**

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

**TABLE VI-B: Structural Coverage, Convergence AUC, Five-Operator MS, Deep-MS, and Offline Compaction on the Three Large Benchmarks ($B = 10,000$, $K = 20$, $n = 30$ seeds)**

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

**TABLE VII: Two-Sided Mann–Whitney U Test (Global Holm–Bonferroni Adjusted $p_{\text{adj}}$, $m = 672$) and Vargha–Delaney $\hat{A}_{12}$ ($\alpha_{\text{sig}} = 0.05$)**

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

![Fig. 1. Convergence trajectories of Transition Coverage (TC) and Transition-Pair Coverage (TPC) across seven Automata Wiki benchmarks (top block: B = 3,000; bottom block: B = 10,000; K = 20; shaded bands show ±1 std over 30 seeds 101–130).](../results/plots_v2/convergence_curve.png)

*Fig. 1. Convergence trajectories of Transition Coverage (TC) and Transition-Pair Coverage (TPC) across seven Automata Wiki benchmarks (top: $B = 3{,}000$; bottom: $B = 10{,}000$; $K = 20$; shading denotes $\pm 1$ std over 30 seeds `101–130`).*

![Fig. 2. Mutation Score (MS) distributions across all eight configurations and seven Automata Wiki benchmarks under five-operator BFS-audited mutation testing (n = 30 seeds, 101–130).](../results/plots_v2/mutation_score_boxplot.png)

*Fig. 2. Five-operator Mutation Score (MS) distributions across eight configurations and seven Automata Wiki benchmarks ($n = 30$ seeds `101–130`).*


---

### A. RQ1: Exploration Capability

Across all six non-saturating or trap-prone benchmarks (TCP_Win8, GnuTLS, Dropbear, OpenSSH, TCP_Linux, and BitVise2), both **Q-GA** and **Q-GA-Adap** decisively outperform **Random Walk** and **Pure GA** in TC, TPC, and Norm. AUC-TC ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.930, 1.000]$). On the largest benchmark (**BitVise2**, 66 states, 858 transitions), Q-GA and Q-GA-Adap reach **45.63%** and **45.76%** TC (73.28%–73.74% SC), over **3.3$\times$** Pure GA (13.70%) and **3.9$\times$** Random Walk (11.68%), while significantly outperforming standalone **Q-Learning** (+5.08 / +5.21 pp TC, $p_{\text{adj}} < 0.001$, $\hat{A}_{12} \ge 0.876$; Q-GA also leads TPC at 17.12% vs. 16.57%, $p_{\text{adj}} = 0.008$).

On the two hardest medium-scale protocols (**Dropbear** and **GnuTLS**), Q-GA leads Dropbear (53.70% TC, 22.70% TPC, 27.73% AUC-TC; +5.95 pp TC over Q-Learning, $p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.892$), while Q-GA-Adap leads both hybrids on GnuTLS (78.67% TC, 21.86% TPC, 40.61% AUC-TC; +14.91 pp TC over Q-Learning, $p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 1.000$). On **TCP_Win8**, Q-GA, Q-GA-Adap, and Q-Learning are statistically tied near saturation (97.87%–98.33% TC, 100.00% SC, $p_{\text{adj}} = 1.000$).

Two instructive patterns emerge on the remaining benchmarks. On shallow, reset-rich **ActiveMQ**, fixed $\rho = 0.5$ Q-GA trails Q-Learning (91.17% vs. 96.13% TC, $p_{\text{adj}} < 0.001$); however, **Q-GA-Adap** recovers +3.39 pp TC ($p_{\text{adj}} = 0.002$, $\hat{A}_{12} = 0.829$) and +4.83 pp TPC ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.999$) over Q-GA, becoming **statistically tied with Q-Learning in TC** ($p_{\text{adj}} = 0.062$) and AUC-TC ($p_{\text{adj}} = 1.000$). Conversely, on the two 0-reset large graphs (**OpenSSH-8.8p1** and **TCP_Linux_Server**), single-phase Q-Learning retains a slight lead (statistically tied with Q-GA/Q-GA-Adap in TC/AUC-TC on OpenSSH, $p_{\text{adj}} = 1.000$; ahead on TCP_Linux_Server, where Q-GA-Adap narrows the TC gap from -6.32 to -2.81 pp vs. Q-GA).

**Summary for RQ1:** Q-GA and Q-GA-Adap significantly outperform unguided baselines on 6/7 benchmarks ($p_{\text{adj}} < 0.001$), beat Q-Learning on the three deepest/largest trap-heavy benchmarks (**GnuTLS**, **Dropbear**, and **BitVise2**, +4.01 to +14.91 pp TC), tie Q-Learning on **TCP_Win8** and **OpenSSH** (TC), and eliminate Q-GA's fixed-handover deficit on **ActiveMQ** via adaptive handover (`Q-GA-Adap`).

---

### B. RQ2: Fault Revelation, Deep-MS, MS–TC Correlation, and Suite Compaction

**Five-operator MS and Deep-MS.** Under the expanded 5-operator mutant suite (3,120 to 69,498 valid mutants), Q-GA and Q-GA-Adap significantly outperform Random Walk and Pure GA in both overall MS and Deep-MS on 6/7 benchmarks ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.990, 1.000]$). The separation is sharpest on **Deep-MS (`min_depth >= 5`)**:
- On **GnuTLS**, Q-GA-Adap and Q-GA kill **61.03%** and **58.01%** of deep mutants versus **22.74%** for Q-Learning (**2.68$\times$ / 2.55$\times$**), **0.64%** for Random Walk, and **0.45%** for Pure GA ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 1.000$).
- On **Dropbear**, Q-GA reaches **33.36%** Deep-MS versus **26.01%** for Q-Learning (+7.35 pp, $p_{\text{adj}} < 0.001$), **1.71%** for Pure GA, and **0.67%** for Random Walk.
- On **BitVise2** (61,716 deep mutants), Q-GA and Q-GA-Adap attain **36.46%** and **36.42%** Deep-MS versus **31.47%** for Q-Learning (+4.98 / +4.95 pp, $p_{\text{adj}} \le 0.001$), **3.87%** for Pure GA (**9.4$\times$**), and **1.53%** for Random Walk (**23.8$\times$**).

**MS–TC Correlation Analysis.** Across `n = 56` group means (`n = 1,680` runs):
- Overall 5-operator `mutation_score` vs. TC: Pearson **$r = 0.9974$** (`0.9972`), Spearman **$\rho = 0.9959$** (`0.9963`).
- Structural 4-operator `ms_structural` vs. TC: Pearson **$r = 0.9955$** (`0.9948`), Spearman **$\rho = 0.9914$** (`0.9923`).
- Output-label `ms_change_output` vs. TC: Pearson **$r = 1.0000$**, Spearman **$\rho = 1.0000$** — confirming mathematically that on deterministic Mealy machines, changing a transition's output label is detected immediately whenever that transition is executed.
- **Deep-MS (`min_depth >= 5`) vs. TC:** drops noticeably to Pearson **$r = 0.9467$** (`0.9434`) and Spearman **$\rho = 0.9279$** (`0.9339`), demonstrating that Deep-MS captures non-redundant multi-step fault-detection capability beyond single-transition coverage.

**Offline Suite Compaction (`0 env.step()`).** Across all 56 benchmark–algorithm pairs, Greedy Set-Cover compaction reduces test-suite size by **3.10%** (`GnuTLS`, Random Walk: `109.8 -> 106.4`) up to **32.64%** (`Dropbear`, Pure GA: `91.3 -> 61.5`), and reduces `Q-GA` / `Q-GA-Adap` suites by **3.17%–15.69%** (e.g., `Q-GA` up to **14.39%** on `OpenSSH`: `462.9 -> 396.3`, `BitVise2`: `474.1 -> 420.4`, `TCP_Linux`: `474.0 -> 423.5`; `Q-GA-Adap` up to **15.69%** on `OpenSSH`: `460.7 -> 388.4`). Because compaction preserves 100% of covered transitions and transition-pairs, Mutation Score drops by only **0.00 to 0.11 percentage points** across all 56 pairs (at most **0.07 pp** for `Q-GA` / `Q-GA-Adap`).

**Summary for RQ2:** Q-GA and Q-GA-Adap achieve superior fault detection on **GnuTLS**, **Dropbear**, and **BitVise2**, dramatically amplifying **Deep-MS** (up to **2.68$\times$** Q-Learning and **23.8$\times$** Random Walk). While `change_output` correlates perfectly with TC ($r = 1.0000$), `Deep-MS` exhibits meaningfully lower correlation ($r = 0.9467, \rho = 0.9279$). Offline Greedy Set-Cover trims suite sizes by up to **32.64%** while retaining virtually identical MS ($\le 0.11$ pp loss) at zero SUT cost.

---

### C. RQ3: Ablation Study & Adaptive Handover

**Seeding vs. Frontier Mutation.** Across the six deep/large protocols, **Q-GA-Mut** outperforms **Pure GA** significantly, confirming that Q-Guided Frontier Mutation is the primary driver of deep-branch exploration (even leading full-budget **GnuTLS** at **81.50%** TC / **65.81%** Deep-MS). Conversely, **Q-GA-Seed** prevents cold-start degradation on reset-rich **ActiveMQ** (93.21% vs. 81.79% for Q-GA-Mut) and boosts full **Q-GA** significantly above both single-component ablations on **Dropbear** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.858, 1.000]$) and **OpenSSH** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \in [0.857, 0.984]$).

**Single-Point Crossover (`Q-GA` vs. `Q-GA-NoCross`).** Full **Q-GA** (`p_c = 0.8`) achieves higher mean TC, TPC, AUC-TC, MS, and Deep-MS than **Q-GA-NoCross** (`p_c = 0.0`) on **all 7/7 benchmarks** (`+0.37` to `+1.76` pp TC; `+0.08` to `+3.45` pp Deep-MS; `+0.11` to `+2.29` pp TPC). After strict global Holm–Bonferroni correction ($m = 672$), the **TPC** advantage is statistically significant on **ActiveMQ** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.849$), **OpenSSH-8.8p1** ($p_{\text{adj}} = 0.009$, $\hat{A}_{12} = 0.808$), and **BitVise2** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.862$), whereas TC, MS, and Deep-MS gains show consistent positive effect sizes ($\hat{A}_{12} \in [0.491, 0.656]$) without crossing $p_{\text{adj}} < 0.05$.

**Fixed vs. Adaptive Handover (`Q-GA-Adap` vs. `Q-GA`).** On **ActiveMQ**, `Q-GA-Adap` significantly surpasses fixed-ratio `Q-GA` in TC (`+3.39` pp, $p_{\text{adj}} = 0.002$), TPC (`+4.83` pp, $p_{\text{adj}} < 0.001$), MS (`+3.52` pp, $p_{\text{adj}} < 0.001$), and Deep-MS (`+6.34` pp, $p_{\text{adj}} = 0.036$). On **TCP_Linux_Server**, it significantly lifts TPC (`+2.30` pp, $p_{\text{adj}} < 0.001$), MS (`+3.76` pp, $p_{\text{adj}} = 0.008$), and Deep-MS (`+4.14` pp, $p_{\text{adj}} = 0.009$). On **GnuTLS**, it lifts TPC ($p_{\text{adj}} = 0.025$) and AUC-TC ($p_{\text{adj}} = 0.002$), while remaining statistically indistinguishable from `Q-GA` on **TCP_Win8**, **Dropbear**, **OpenSSH**, and **BitVise2**.

**Summary for RQ3:** Q-Guided Frontier Mutation drives deep exploration, Q-Seeding prevents cold-start loss and synergizes across phases on deep protocols, Single-Point Crossover consistently benefits **TPC** (+0.11 to +2.29 pp, significant on 3/7 benchmarks) with small positive TC/Deep-MS trends, and **Adaptive Handover (`Q-GA-Adap`)** provides the strongest overall robustness by resolving the fixed-ratio bottleneck on **ActiveMQ** and **TCP_Linux_Server** without forfeiting deep-protocol gains on **GnuTLS** and **BitVise2**.

---

## VII. Discussion and Threats to Validity

### A. Discussion

The empirical outcomes across all seven Automata Wiki protocol benchmarks ($1{,}680$ independent runs spanning 13--66 states) reveal clear mechanistic links between FSM graph topology, phase-handover timing, and fault-detection depth, clarifying both where `Q-GA` and `Q-GA-Adap` excel and where single-phase Q-Learning remains competitive.

**Why Q-GA and Q-GA-Adap Excel on Deep, Trap-Prone, and Large Protocols (RQ1 and RQ2).** On deep or trap-prone security protocols—`Dropbear-v2020.81` (21 states, BFS depth 8, 252 transitions), `GnuTLS_3.3.8_client_full` (15 states with the connection-closing sink-like trap at state 14), and the largest model `BitVise2` (66 states, 858 transitions, 69,498 valid mutants)—`Pure GA` collapses to `13.70%--22.58%` $\text{TC}$ and `0.45%--3.87%` `Deep-MS` because random initialization and undirected mutation fracture valid handshake prefixes and deflect offspring into closing loops. Standalone `Q-Learning` avoids shallow traps through Optimistic Initial Values ($q_{\text{init}} = 2.0$, $\alpha = 0.5$; Section IV-B worked example), where depleted transitions drop below $2.0$ within two revisits. However, standalone `Q-Learning` must still re-traverse from $s_0$ on every episode, where $\epsilon = 0.2$ stochastic exploration frequently triggers traps before reaching depths of 5--17 steps. Both `Q-GA` and `Q-GA-Adap` overcome this bottleneck by combining Phase 1 Q-Seeding (valid deep prefixes plus a pre-shaped $Q$-table) with Phase 2 **Q-Guided Frontier Mutation** and Q-guided Dynamic Repair, branching directly at the highest-potential frontier state ($Q \approx 2.0$) without discarding productive prefixes. Consequently:
- On **`BitVise2`** (66 states, $B = 10{,}000$), `Q-GA` (`45.63%` $\text{TC}$, `17.12%` $\text{TPC}$, `43.56%` $\text{MS}$, `36.46%` `Deep-MS`) and `Q-GA-Adap` (`45.76%` $\text{TC}$, `16.53%` $\text{TPC}$, `43.52%` $\text{MS}$, `36.42%` `Deep-MS`) dominate `Q-Learning` (`40.54%` $\text{TC}$, `39.14%` $\text{MS}$, `31.47%` `Deep-MS`) by **`+5.08` and `+5.21` percentage points in $\text{TC}$** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.9189$ and $0.8761$) and **`+4.98` and `+4.95` points in `Deep-MS`** ($p_{\text{adj}} < 0.001$ and $p_{\text{adj}} = 0.001$), while exceeding `Pure GA` by over $3.3\times$ in $\text{TC}$ and $9.4\times$ in `Deep-MS`.
- On **`Dropbear-v2020.81`**, fixed-ratio `Q-GA` ranks first overall (`53.70%` $\text{TC}$, `22.70%` $\text{TPC}$, `49.53%` $\text{MS}$, `33.36%` `Deep-MS`), outperforming `Q-Learning` by `+5.95` points in $\text{TC}$ and `+7.35` points in `Deep-MS` ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 0.8922$ and $0.8889$), with `Q-GA-Adap` also significantly ahead of `Q-Learning` (`+4.01` $\text{TC}$, `+4.75` `Deep-MS`, $p_{\text{adj}} < 0.001$).
- On **`GnuTLS_3.3.8_client_full`**, `Q-GA-Adap` leads all two-phase variants (`78.67%` $\text{TC}$, `21.86%` $\text{TPC}$, `76.60%` $\text{MS}$, `61.03%` `Deep-MS`), surpassing `Q-Learning` by `+14.91` points in $\text{TC}$ and **`+38.30` points ($2.68\times$) in `Deep-MS`** ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} = 1.0000$) and significantly improving $\text{TPC}$ ($p_{\text{adj}} = 0.025$) and Norm. AUC-TC ($p_{\text{adj}} = 0.002$) over fixed `Q-GA` (`76.98%` $\text{TC}$, `58.01%` `Deep-MS`) by handing over early once Q-Learning stalls near the closing trap. On `TCP_Windows8_Client`, `Q-GA` (`98.33%` $\text{TC}$, `84.99%` `Deep-MS`), `Q-GA-Adap` (`97.87%` $\text{TC}$, `50.12%` $\text{TPC}$), and `Q-Learning` (`98.00%` $\text{TC}$) statistically tie near saturation ($p_{\text{adj}} = 1.000$).

**Adaptive Handover Rescuing Shallow Reset-Rich Graphs (`ActiveMQ`) and Honest Exceptions (`OpenSSH-8.8p1`, `TCP_Linux_Server`).** On shallow, reset-rich `ActiveMQ__two_client_will_retain` (BFS depth 5, seven non-self reset edges to $s_0$), unguided `Random Walk` (`95.68%` $\text{TC}$) and `Q-Learning` (`96.13%` $\text{TC}$, `86.87%` `Deep-MS`) saturate quickly without prefix preservation. Switching rigidly at $\rho = 0.5$ leaves fixed `Q-GA` trailing `Q-Learning` (`91.17%` $\text{TC}$, `76.96%` `Deep-MS`, $p_{\text{adj}} < 0.001$) due to Phase 2 prefix-replay overhead on an already well-mapped graph. **`Q-GA-Adap` directly resolves this trade-off**: detecting both high discovery and $r_{\text{reset}} \ge 0.02$ halves its handover threshold to `0.0425`, extending Phase 1 to $\rho_{\max} = 0.80$ and recovering **`+3.39` points in $\text{TC}$** (`94.57%`, $p_{\text{adj}} = 0.002$, $\hat{A}_{12} = 0.8289$), **`+4.83` in $\text{TPC}$** (`58.13%`, $p_{\text{adj}} < 0.001$), **`+3.53` in $\text{MS}$** (`92.86%`, $p_{\text{adj}} < 0.001$), and **`+6.34` in `Deep-MS`** (`83.30%`, $p_{\text{adj}} = 0.036$, $\hat{A}_{12} = 0.7806$) over `Q-GA`, restoring statistical parity with `Q-Learning` in $\text{TC}$ ($p_{\text{adj}} = 0.062$), Norm. AUC-TC ($p_{\text{adj}} = 1.000$), and `Deep-MS` ($p_{\text{adj}} = 0.165$).

Conversely, our expanded 37--66-state evaluation exposes an important, honest boundary on **`OpenSSH-8.8p1`** and **`TCP_Linux_Server`** ($B = 10{,}000$), where standalone `Q-Learning` leads (`70.32%` vs. `68.53%` `Q-GA` / `67.65%` `Q-GA-Adap` $\text{TC}$ on `OpenSSH-8.8p1`, statistically tied in $\text{TC}$, $\text{MS}$, and `Deep-MS` at $p_{\text{adj}} = 1.000$ while ahead in $\text{TPC}$ at $p_{\text{adj}} < 0.001$; and `65.66%` vs. `62.85%` `Q-GA-Adap` / `59.34%` `Q-GA` $\text{TC}$ on `TCP_Linux_Server`, $p_{\text{adj}} \le 0.035$). Structurally, both protocols contain **zero non-self reset edges to $s_0$** and open, self-loop-heavy topologies (`55.7%--66.7%` self-loops) without the narrow deep chokepoints of `Dropbear` or `BitVise2`. Under a `10,000`-step budget, uninterrupted Optimistic Q-Learning sweeps local frontier edges continuously without paying Phase 2 prefix-replay cost. Even in this regime, `Q-GA-Adap` stays close to `Q-Learning` and significantly outperforms fixed `Q-GA` on `TCP_Linux_Server` (`+3.51` $\text{TC}$, `+2.30` $\text{TPC}$ at $p_{\text{adj}} < 0.001$, `+3.77` $\text{MS}$ at $p_{\text{adj}} = 0.008$, and `+4.14` `Deep-MS` at $p_{\text{adj}} = 0.009$).

**Component Synergy, Crossover Role, `Deep-MS` Signal, and Suite Compaction (RQ2 and RQ3).** The expanded ablation study clarifies the distinct contribution of each mechanism:
- *Frontier Mutation vs. Seeding:* `Q-GA-Mut` supplies the dominant deep-exploration gain (even reaching `81.50%` $\text{TC}$ and `65.81%` `Deep-MS` on `GnuTLS` when given 100% frontier evolution), yet suffers severe cold-start loss on reset-rich `ActiveMQ` (`81.79%` $\text{TC}$) without Phase 1 Q-Seeding. Combining both phases allows `Q-GA` to significantly beat both `Q-GA-Seed` and `Q-GA-Mut` on `Dropbear` and `OpenSSH-8.8p1` ($p_{\text{adj}} < 0.001$, $\hat{A}_{12} \ge 0.857$).
- *Role of Single-Point Crossover (`Q-GA` vs. `Q-GA-NoCross`):* Retaining crossover ($p_c = 0.8$) yields higher mean $\text{TC}$ (`+0.37` to `+1.76` points), $\text{MS}$ (`+0.44` to `+2.03`), and `Deep-MS` (`+0.08` to `+3.45`) than crossover-free `Q-GA-NoCross` ($p_c = 0.0$) across **all 7/7 benchmarks**. Under strict global Holm--Bonferroni correction ($m = 672$), the $\text{TC}$, $\text{MS}$, and `Deep-MS` margins do not cross $p_{\text{adj}} < 0.05$ and are therefore interpreted conservatively as consistent positive trends, whereas **$\text{TPC}$** gains reach statistical significance on **3/7** benchmarks (`ActiveMQ` `+2.81`, $p_{\text{adj}} < 0.001$; `OpenSSH-8.8p1` `+1.91`, $p_{\text{adj}} = 0.009$; `BitVise2` `+1.06`, $p_{\text{adj}} < 0.001$). Thus, **Q-Guided Frontier Mutation** is the primary driver of deep reachability, while **Single-Point Crossover** provides complementary suffix recombination that strengthens transition-pair coverage.
- *`Deep-MS` Non-Redundancy and Offline Suite Compaction:* While `ms_change_output` correlates identically with $\text{TC}$ ($r = 1.0000$, $\rho = 1.0000$) because output-label faults on deterministic Mealy machines fail immediately upon edge traversal, **`Deep-MS` (`min_depth >= 5`) drops to Pearson $r = 0.9467$ (Spearman $\rho = 0.9279$)** across the 56 group means, confirming that deep mutants capture multi-step distinguishing-suffix capability beyond edge coverage. Finally, larger raw suites for `Q-GA` and `Q-GA-Adap` (`144.97--148.47` tests at $B = 3{,}000$; `460.67--474.13` at $B = 10{,}000$) arise naturally from retaining every discovery episode ($D(x) \ge 1$). Post-hoc **Greedy Set-Cover compaction** (`0 env.step()`) removes subsumed early episodes—shrinking `Q-GA` and `Q-GA-Adap` suites by `3.17%--15.69%` (e.g., `OpenSSH-8.8p1`: `462.93 -> 396.30` for `Q-GA` and `460.67 -> 388.40` for `Q-GA-Adap`; `BitVise2`: `474.13 -> 420.43`) while keeping `compacted_ms` within `0.00--0.07` percentage points of full-suite $\text{MS}$ (`0.00--0.11` across all 56 pairs).

### B. Threats to Validity

**Internal Validity.** Threats to internal validity concern potential defects in algorithm orchestration, budget accounting across phases, hyperparameter fairness, or environmental state leakage. To ensure strict budget parity, `Environment` enforces a global `total_steps <= B` ceiling ($B = 3,000$ or $10,000$), static reconstruction and prefix tracing operate on $\delta$ at zero `env.step()` cost, and resets never consume budget. Each `(system, algorithm, seed)` run uses an isolated `Environment` and local `random.Random(seed)` generator, verified by an automated **35-case `pytest` suite** covering budget enforcement, reward calculation, deterministic reproducibility, adaptive handover, offline compaction (`0 env.step()`), and exact fast-vs-general BFS parity. To rule out hyperparameter bias against `Pure GA`, an independent grid search over $p_m \in \{0.1, 0.2, 0.3, 0.5, 0.8, 1.0\}$ strictly on disjoint seeds `1–5` across all seven benchmarks (`results/tuning_n3_ga_pm.csv`, 210 runs) confirmed that `Pure GA` peaks monotonically at $p_m = 1.0$ (ranking first on 7/7 benchmarks for TPC and 4/7 for TC). Likewise, `Q-GA-NoCross` ($p_c = 0.0$) directly isolates single-point crossover, and post-hoc Greedy Set-Cover compaction incurs zero online SUT cost. Finally, defining $Q(s, a)$ directly over FSM states rather than history-augmented states ($\mathcal{O}(|S| \cdot 2^{|E|})$) remains a shared approximate MDP trade-off across `Q-Learning`, `Q-GA`, and `Q-GA-Adap` [13].

**External Validity.** Relative to our initial four-model evaluation (13–21 states), v2 expands the benchmark suite to **seven real-world Automata Wiki protocols** spanning **13 to 66 states** and **130 to 858 transitions** (BFS depths 4 to 13) under two scaled budgets ($B = 3,000$ and $B = 10,000$, $K = 20$): `TCP_Windows8_Client` and `TCP_Linux_Server` [21], `GnuTLS_3.3.8_client_full` [22], `ActiveMQ__two_client_will_retain` [23], and `Dropbear-v2020.81`, `OpenSSH-8.8p1`, and `BitVise2` [24]. Nevertheless, three boundaries remain: (i) protocol distribution leans toward SSH (3/7) and TCP (2/7) rather than broader application-layer domains; (ii) all models are deterministic, guard-free Mealy machines without data variables or non-deterministic transitions; and (iii) scaling beyond tabular Q-tables to hundreds or thousands of states will require Extended FSMs (EFSMs), non-deterministic handling, or function approximation—all explicitly reserved for future work.

**Construct Validity.** Using synthetic Mutation Score ($\text{MS}$) as a proxy for real fault detection requires guarding against equivalent mutants and narrow operator bias [11]. In v2, we expanded the mutant suite with a fifth operator (`change_output`) and introduced **`Deep-MS`** (`min_depth_to_kill >= 5`), auditing all **3,120 to 69,498** mutants per benchmark via exact product-BFS within $K = 20$ (`0` equivalent mutants; maximum minimum distinguishing depths `6–17`). Because all seven Automata Wiki models are input-complete Mealy machines ($A(s) = I$), `change_event` and `add_transition` still yield zero mutants; furthermore, `ms_change_output` exhibits exact unit correlation with Transition Coverage ($r = 1.0000$, $\rho = 1.0000$) because altering a transition's output label on a deterministic Mealy machine is killed immediately upon executing that edge. We mitigate this transparently by reporting `ms_structural` separately ($r = 0.9955$) and highlighting **`Deep-MS`** ($r = 0.9467$, $\rho = 0.9279$ across `n = 56` group means), which isolates multi-step suffix-dependent faults beyond single-transition reachability.

**Conclusion Validity.** To control stochastic variance, we execute $n = 30$ independent random seeds (`101–130`, **1,680 runs total**) kept strictly disjoint from all hyperparameter-tuning seeds (`1–5`), freezing code and thresholds prior to official runs [12]. All statistical claims apply the non-parametric two-sided Mann–Whitney U test ($\alpha_{\text{sig}} = 0.05$) with global **Holm–Bonferroni correction** across all **`m = 672` primary hypothesis tests** paired with **Vargha–Delaney $\hat{A}_{12}$** effect sizes (569 raw comparisons satisfy $p < 0.05$, of which 492 remain significant at $p_{\text{adj}} < 0.05$ and 447 at $p_{\text{adj}} < 0.001$; the remaining 77 conservatively revert to ties, explaining why modest positive differences such as `Q-GA` vs. `Q-GA-NoCross` in TC/Deep-MS are reported as consistent trends rather than statistically significant wins).

---

## VIII. Conclusion

We presented Q-GA and its adaptive handover extension Q-GA-Adap, a two-phase hybrid architecture pairing Optimistic Q-Learning with evolutionary search via Q-Guided Frontier Mutation and Dynamic Repair, complemented by independent Pure GA mutation-rate validation ($p_m = 1.0$), the Q-GA-NoCross ablation ($p_c = 0.0$), and zero-step offline Greedy Set-Cover suite compaction. Across seven Automata Wiki protocol benchmarks (13--66 states, 1,680 runs over seeds 101--130 at $B = 3,000$ and $B = 10,000$, $K = 20$) evaluated with five mutation operators and Deep-MS, Q-GA and Q-GA-Adap lead on deep, trap-prone protocols and the largest model—achieving up to 78.67% TC / 61.03% Deep-MS on GnuTLS, 53.70% / 33.36% on Dropbear, and 45.76% / 36.46% on BitVise2—while Q-GA-Adap resolves the shallow-graph weakness on ActiveMQ (94.57% TC, statistically matching Q-Learning) and offline compaction trims suite size with at most 0.07 percentage points Mutation Score loss. Conversely, standalone Q-Learning retains a modest edge on OpenSSH-8.8p1 (70.32% vs. 68.53%) and TCP_Linux_Server (65.66% vs. 62.85%), where reset-free, open-branching graphs favor uninterrupted single-phase exploration.

Our current evaluation is scoped to deterministic, guard-free Mealy FSMs of 13 to 66 states and synthetic mutants. Future work will extend Q-GA-Adap to Extended Finite State Machines (EFSMs) with data variables and path guards, handle non-deterministic FSMs, and replace tabular Q-learning with Deep RL or representation learning to scale to larger state spaces.

---

## References

[1] D. Lee and M. Yannakakis, "Principles and Methods of Testing Finite State Machines—A Survey,", *Proceedings of the IEEE*, vol. 84, no. 8, pp. 1090–1123, 1996. doi: 10.1109/5.533956.
[2] V. Rechtberger, M. Bureš, and B. S. Ahmed, "Overview of Test Coverage Criteria for Test Case Generation from Finite State Machines Modelled as Directed Graphs,", in *2022 IEEE 15th International Conference on Software Testing, Verification and Validation Workshops (ICSTW)*, pp. 207–214, 2022. doi: 10.1109/ICSTW55395.2022.00044.
[3] R. M. Hierons and M. R. Mousavi, "Complete FSM Testing Using Strong Separability,", in *Foundations of Software Science and Computation Structures (FoSSaCS 2026)*, Lecture Notes in Computer Science, vol. 16503, pp. 328–349, 2026. doi: 10.1007/978-3-032-22730-0_16.
[4] T. S. Chow, "Testing Software Design Modeled by Finite-State Machines,", *IEEE Transactions on Software Engineering*, vol. SE-4, no. 3, pp. 178–187, 1978. doi: 10.1109/TSE.1978.231496.
[5] B. K. Aichernig, M. Tappler, and F. Wallner, "Benchmarking Combinations of Learning and Testing Algorithms for Automata Learning,", *Formal Aspects of Computing*, vol. 36, no. 1, pp. 3:1–3:37, 2024. doi: 10.1145/3605360.
[6] A. Turlea, "Testing Extended Finite State Machines using NSGA-III,", in *Proceedings of the 10th ACM SIGSOFT International Workshop on Automating TEST Case Design, Selection, and Evaluation (A-TEST '19)*, pp. 1–7, 2019. doi: 10.1145/3340433.3342820.
[7] M. Benito-Parejo, M. Méndez, and M. G. Merayo, "An Evolutionary Algorithm and a Clustering Technique to Select Good Subsets of Test for Finite State Machines,", in *Computational Collective Intelligence (ICCCI 2024), Communications in Computer and Information Science*, vol. 2166, pp. 168–182, 2024. doi: 10.1007/978-3-031-70259-4_13.
[8] S. Khadka and K. Tumer, "Evolution-Guided Policy Gradient in Reinforcement Learning,", in *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*, pp. 1188–1200, 2018.
[9] Y. Zheng, X. Xie, T. Su, L. Ma, J. Hao, Z. Meng, Y. Liu, R. Shen, Y. Chen, and C. Fan, "Wuji: Automatic Online Combat Game Testing Using Evolutionary Deep Reinforcement Learning,", in *Proceedings of the 34th IEEE/ACM International Conference on Automated Software Engineering (ASE 2019)*, pp. 772–784, 2019. doi: 10.1109/ASE.2019.00077.
[10] M. Esnaashari and A. H. Damia, "Automation of Software Test Data Generation Using Genetic Algorithm and Reinforcement Learning,", *Expert Systems with Applications*, vol. 183, Article 115446, 2021. doi: 10.1016/j.eswa.2021.115446.
[11] M. Papadakis, M. Kintis, J. Zhang, Y. Jia, Y. Le Traon, and M. Harman, "Mutation Testing Advances: An Analysis and Survey,", in *Advances in Computers*, vol. 112, pp. 275–378, 2019. doi: 10.1016/bs.adcom.2018.03.015.
[12] A. Arcuri and L. Briand, "A Practical Guide for Using Statistical Tests to Assess Randomized Algorithms in Software Engineering,", in *Proceedings of the 33rd ACM/IEEE International Conference on Software Engineering (ICSE)*, pp. 1–10, 2011. doi: 10.1145/1985793.1985795.
[13] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed.. MIT Press, 2018.
[14] C. J. C. H. Watkins and P. Dayan, "Q-Learning,", *Machine Learning*, vol. 8, no. 3–4, pp. 279–292, 1992. doi: 10.1007/BF00992698.
[15] G. Guizzo, F. Califano, F. Sarro, F. Ferrucci, and M. Harman, "Inferring Test Models from User Bug Reports Using Multi-Objective Search,", *Empirical Software Engineering*, vol. 28, no. 4, Article 95, 2023. doi: 10.1007/s10664-023-10333-8.
[16] M. Veanes, P. Roy, and C. Campbell, "Online Testing with Reinforcement Learning,", in *Formal Approaches to Software Testing and Runtime Verification (FATES/RV 2006)*, Lecture Notes in Computer Science, vol. 4262, pp. 240–253, 2006. doi: 10.1007/11940197_16.
[17] L. Mariani, M. Pezzè, O. Riganelli, and M. Santoro, "AutoBlackTest: Automatic Black-Box Testing of Interactive Applications,", in *2012 IEEE Fifth International Conference on Software Testing, Verification and Validation (ICST)*, pp. 81–90, 2012. doi: 10.1109/ICST.2012.88.
[18] Y. Köroğlu, A. Sen, {. Muslu, Y. Mete, C. Ülker, T. Tanriverdi, and Y. Dönmez, "QBE: QLearning-Based Exploration of Android Applications,", in *2018 IEEE 11th International Conference on Software Testing, Verification and Validation (ICST)*, pp. 105–115, 2018. doi: 10.1109/ICST.2018.00020.
[19] R. Bai, R. Chen, X. Lei, and K. Wu, "A Test Report Optimization Method Fusing Reinforcement Learning and Genetic Algorithms,", *Electronics*, vol. 13, no. 21, Article 4281, 2024. doi: 10.3390/electronics13214281.
[20] D. Neider, R. Smetsers, F. W. Vaandrager, and H. Kuppens, "Benchmarks for Automata Learning and Conformance Testing,", in *Models, Mindsets, Meta: The What, the How, and the Why Not?*, Lecture Notes in Computer Science, vol. 11200, pp. 390–416, 2019.
[21] P. Fiterău-Broştean, R. Janssen, and F. W. Vaandrager, "Combining Model Learning and Model Checking to Analyze TCP Implementations,", in *Computer Aided Verification (CAV 2016)*, Lecture Notes in Computer Science, vol. 9780, pp. 454–471, 2016. doi: 10.1007/978-3-319-41540-6_25.
[22] J. de Ruiter and E. Poll, "Protocol State Fuzzing of TLS Implementations,", in *Proceedings of the 24th USENIX Security Symposium (USENIX Security '15)*, pp. 193–206, 2015.
[23] B. K. Aichernig, E. Muškardin, and A. Pferscher, "Learning-Based Fuzzing of IoT Message Brokers,", in *2021 14th IEEE Conference on Software Testing, Verification and Validation (ICST)*, pp. 47–58, 2021. doi: 10.1109/ICST49551.2021.00017.
[24] P. Fiterău-Broştean, B. Jonsson, K. Sagonas, and F. Tåquist, "Automata-Based Automated Detection of State Machine Bugs in Protocol Implementations,", in *Network and Distributed System Security Symposium (NDSS 2023)*, 2023. doi: 10.14722/ndss.2023.23068.
