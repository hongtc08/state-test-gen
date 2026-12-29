# IV. Methodology (Part I: Tabular Q-Learning with Optimistic Initialization, Algorithm 1, Phase 1 Q-Seeding, and Adaptive Phase Handover)

## A. Approximate MDP Formulation for FSM Exploration

Consider a deterministic Mealy/FSM model $M = (S, s_0, I, O, \delta, \lambda)$ accessed as a black box under a fixed global interaction budget $B \in \{3{,}000, 10{,}000\}$ steps ($B = 3{,}000$ for the four 13--21-state benchmarks and $B = 10{,}000$ for the three 37--66-state benchmarks) and a per-episode horizon of $K = 20$ steps, where $E = \{(s, a, \delta(s, a)) \mid (s, a) \in \operatorname{dom}(\delta)\}$ denotes the set of valid transitions. At each step $t \in \{0, 1, \dots, K-1\}$ of an episode, the agent observes the current state $s_t \in S$, queries the valid input set $A(s_t) = \{a \in I \mid (s_t, a) \in \operatorname{dom}(\delta)\}$, executes an action $a_t \in A(s_t)$, and receives the next state $s_{t+1} = \delta(s_t, a_t)$ along with a scalar reward $r_t \in \mathbb{R}$. An episode terminates upon reaching $K$ steps, entering a terminal (sink) state ($A(s_{t+1}) = \emptyset$), or exhausting the global step budget ($\text{total\_steps} = B$), whereas resetting the environment to $s_0$ between episodes incurs zero interaction cost.

Because test generation seeks to maximize cumulative structural coverage across the entire run, the immediate reward $r_t$ depends on the global history of previously visited transitions and consecutive transition pairs ($E_{\text{vis}}, P_{\text{vis}}$), which is not encoded directly in $s_t$. Augmenting the state space with the subset of visited elements to restore strict Markovian dynamics would induce an exponential state blow-up of $\mathcal{O}(|S| \cdot 2^{|E|})$. Defining the action-value table $Q: S \times I \to \mathbb{R}$ directly over the FSM states $S$ therefore serves as a pragmatic Markov Decision Process (MDP) approximation \cite{sutton2018reinforcement} that keeps space complexity at $\mathcal{O}(|E|)$ while providing responsive step-level guidance across the protocol graph.

---

## B. Depleting Coverage Rewards and Optimistic Initialization

To jointly drive Transition Coverage ($\text{TC}$) and Transition-Pair Coverage ($\text{TPC}$), the environment assigns a three-tier shaped reward to each executed transition $\tau_t = (s_t, a_t, s_{t+1}) \in E$ and (for $t \ge 1$) consecutive transition pair $\pi_t = (\tau_{t-1}, \tau_t)$:
- **$+1.0$** if $\tau_t \notin E_{\text{vis}}$ (discovering a previously unvisited transition);
- **$+0.5$** if $\tau_t \in E_{\text{vis}}$ and $\pi_t \notin P_{\text{vis}}$ (revisiting a known transition that forms a new consecutive transition pair);
- **$-0.05$** otherwise (repeating an already covered traversal or attempting an invalid event).

Crucially, this exploration reward is **depleting**: positive discovery bonuses ($+1.0$ or $+0.5$) are granted only once per element, after which subsequent traversals incur $-0.05$. Under standard zero initialization $Q_0(s, a) = 0.0$ with a conservative learning rate (e.g., $\alpha = 0.1$), a newly traversed transition acquires a positive estimate ($Q(s, a) > 0.0$) that exceeds all untried actions ($0.0$) at the same state, creating a **stale positive Q-value trap**: greedy exploitation repeatedly re-selects known edges—and if the target state $s_{t+1}$ already carries downstream value $V(s_{t+1}) > 0.05 / \gamma \approx 0.056$, the Bellman target $-0.05 + \gamma V(s_{t+1})$ remains strictly positive, preventing $Q(s, a)$ from ever dropping below $0.0$ under greedy selection.

To eliminate this pathology, we adopt **Optimistic Initial Values** \cite{sutton2018reinforcement} by initializing all valid state--action pairs $(s, a) \in S \times A(s)$ to $Q_0(s, a) = q_{\text{init}} = 2.0$ (strictly above the maximum immediate reward $+1.0$), paired with learning rate $\alpha = 0.5$ and discount factor $\gamma = 0.9$. Once an edge's one-time discovery bonus is exhausted, its Bellman target against an unexplored frontier state ($V(s_{t+1}) = 2.0$) drops to $-0.05 + 0.9 \times 2.0 = 1.75 < 2.0$, pulling $Q(s, a)$ below the optimistic ceiling of untried actions within just two revisits.

**Worked Example:** Suppose initial state $s_0$ has two valid actions $A(s_0) = \{a_1, a_2\}$, where $\delta(s_0, a_1) = s_1$ ($s_1 \neq s_0$, retaining at least one untried outgoing action so $V(s_1) = 2.0$) while $a_2$ remains untried at $Q_0(s_0, a_2) = 2.0$:
1. *First traversal (discovery, $r = +1.0$):* Tie-breaking at $t = 0$ selects $a_1$, discovering $\tau_1 = (s_0, a_1, s_1) \notin E_{\text{vis}}$. With Bellman target $1.0 + 0.9 \times 2.0 = 2.80$ and $\alpha = 0.5$, the action value updates from $Q_0(s_0, a_1) = 2.0$ to $Q_1(s_0, a_1) = 2.0 + 0.5 \times (2.80 - 2.0) = 2.40$.
2. *First revisit ($r = -0.05$):* At $t = 0$ of a subsequent episode (no preceding transition), greedy selection picks $a_1$ ($2.40 > 2.00$) and incurs $r = -0.05$. Because the target falls to $-0.05 + 0.9 \times 2.0 = 1.75 < 2.0$, the estimate contracts sharply to $Q_2(s_0, a_1) = 2.40 + 0.5 \times (1.75 - 2.40) = 2.075$.
3. *Second revisit ($r = -0.05$):* One additional revisit at $t = 0$ updates the estimate to $Q_3(s_0, a_1) = 2.075 + 0.5 \times (1.75 - 2.075) = 1.9125 < 2.0 = Q_0(s_0, a_2)$. At the very next visit to $s_0$, $\arg\max_{a \in A(s_0)} Q(s_0, a)$ switches deterministically to the untried branch $a_2$, systematically sweeping unexplored transitions before routing through deeper states.

---

## C. Bellman Update Rule and Epsilon-Greedy Exploration

Following each interaction tuple $(s_t, a_t, r_t, s_{t+1})$, the tabular Q-Learning agent \cite{watkins1992qlearning} updates its action-value table via `(1)`:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma V(s_{t+1}) - Q(s_t, a_t) \right], \quad V(s_{t+1}) = \begin{cases} \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a'), & \text{if } A(s_{t+1}) \neq \emptyset \\ 0.0, & \text{if } A(s_{t+1}) = \emptyset \end{cases} \tag{1}$$
where unvisited valid pairs $(s, a)$ default on lookup to $q_{\text{init}} = 2.0$, $\alpha = 0.5$ is the learning rate, $\gamma = 0.9$ propagates downstream exploration potential backward from deeper protocol states, and $V(s_{t+1}) = 0.0$ enforces the zero boundary condition at sink states ($A(s_{t+1}) = \emptyset$).

At each non-terminal state $s_t$ ($A(s_t) \neq \emptyset$), actions are chosen under an **$\epsilon$-greedy** policy with $\epsilon = 0.2$: with probability $\epsilon$, the agent samples $a_t \sim \mathcal{U}(A(s_t))$ uniformly at random to sustain stochastic exploration; with probability $1 - \epsilon = 0.8$, it exploits the learned table by sampling uniformly among near-tied maximizers $\{a \in A(s_t) \mid \max_{a' \in A(s_t)} Q(s_t, a') - Q(s_t, a) < 10^{-9}\}$.

---

## D. Algorithm 1 and Fixed-Ratio Phase 1 (Q-Seeding) Handover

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

## E. Adaptive Phase Handover (`Q-GA-Adap`)

While a fixed 50%/50% split ($\rho = 0.5$) provides strong cross-protocol robustness, protocol topologies vary widely in when tabular Q-Learning begins to stall. On deep or trap-heavy protocols (e.g., `GnuTLS_3.3.8_client_full`, `BitVise2`), single-phase Q-Learning exhausts reachable shallow edges early and benefits from handing over sooner to Phase 2 Q-Guided Frontier Mutation; conversely, on shallow, reset-rich or open-branching graphs (e.g., `ActiveMQ__two_client_will_retain`, `TCP_Linux_Server`), Q-Learning sustains high step-level discovery past 50% of the budget, making a rigid $\rho = 0.5$ switch premature.

To adapt the handover point online using only black-box interaction feedback (**0 extra `env.step()` cost** and no static graph inspection), `Q-GA-Adap` bounds Phase 1 between $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$, corresponding to minimum step floor $B_{1,\min} = \min(B_{\text{avail}}, \max(1, \lfloor \rho_{\min} B_{\text{avail}} \rfloor))$ and ceiling $B_{1,\max} = \min(B_{\text{avail}}, \max(B_{1,\min}, \lfloor \rho_{\max} B_{\text{avail}} \rfloor))$. During Phase 1, Algorithm 1 maintains two lightweight online statistics:
1. **Sliding-Window Discovery Rate ($d_W$):** A fixed-length sliding window of $W = 200$ steps tracks the positive coverage reward $\max(r_u, 0) \in \{0.0, 0.5, 1.0\}$ at each interaction step:
   $$d_W = \frac{1}{W}\left(\#\text{new\_trans} + 0.5 \cdot \#\text{new\_pair}\right)$$
   Measuring positive discovery reward per step directly reflects how productively Phase 1 continues expanding both transitions ($+1.0$) and transition pairs ($+0.5$).
2. **Observed Non-Self Reset Rate ($r_{\text{reset}}$):** The cumulative fraction of Phase 1 steps that transition back to the initial state $s_0$ from a non-initial state:
   $$r_{\text{reset}} = \frac{\#\{(s_u, a_u, s_{u+1}) \mid s_u \neq s_0 \land s_{u+1} = s_0\}}{\max(1, \text{phase\_steps})}$$
   A non-trivial reset rate identifies shallow, reset-rich protocols where online Q-Learning naturally revisits $s_0$ frequently and stays productive longer without prefix-preservation overhead.

At the end of each episode once Phase 1 has executed at least $B_{1,\min}$ steps and populated the window, `Q-GA-Adap` computes a reset-aware effective handover threshold:
$$\theta_{\text{eff}} = \begin{cases} 0.5 \cdot \theta_d, & \text{if } r_{\text{reset}} \ge \theta_{\text{reset}} \\ \theta_d, & \text{otherwise} \end{cases}$$
Whenever $d_W < \theta_{\text{eff}}$, an episode-level patience counter increments (`low_disc_streak += 1`); otherwise it resets to zero. Once `low_disc_streak` reaches `patience_episodes` ($P_{\text{pat}}$) consecutive episodes—or Phase 1 reaches its upper cap $B_{1,\max}$—Phase 1 terminates immediately and hands over $(Q, \mathcal{E}_{\text{raw}})$ to Phase 2 with the full remaining budget $B_2 = B - B_1^{\text{actual}}$.

**Disjoint Hyperparameter Tuning (`T1`).** Six candidate handover configurations (`T1`--`T6`) were evaluated strictly on the disjoint tuning seeds `1--5` across all seven v2 benchmarks ($210$ runs, logged in `results/tuning_n2_adap.csv`) before locking official evaluation on seeds `101--130` \cite{arcuri2011practical}. Configuration **`T1`** ($W = 200$, $[\rho_{\min}, \rho_{\max}] = [0.20, 0.80]$, $\theta_d = 0.085$, $P_{\text{pat}} = 2$, $\theta_{\text{reset}} = 0.02$) achieved the highest seven-benchmark mean Transition Coverage (`72.10%`) and Norm. AUC-TC (`42.59%`) with an overall mean realized Phase 1 share of $\bar{\rho} = 0.5335$. Crucially, `T1` automatically separated protocol regimes without model-specific tuning: handing over early on `GnuTLS` ($\bar{\rho} = 0.2787$), `BitVise2` ($\bar{\rho} = 0.2824$), and `OpenSSH-8.8p1` ($\bar{\rho} = 0.2884$), while extending Phase 1 on reset-rich `ActiveMQ` ($\bar{\rho} = 0.8000$) and open-branching `TCP_Linux_Server` ($\bar{\rho} = 0.7212$).
