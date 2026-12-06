# IV. Methodology (Part I: Tabular Q-Learning with Optimistic Initialization, Algorithm 1, and Phase 1 Q-Seeding)

## A. Approximate MDP Formulation for FSM Exploration

Consider a deterministic Mealy/FSM model $M = (S, s_0, I, O, \delta, \lambda)$ accessed as a black box under a fixed global interaction budget of $B = 3{,}000$ steps and a per-episode horizon of $K = 20$ steps, where $E = \{(s, a, \delta(s, a)) \mid (s, a) \in \operatorname{dom}(\delta)\}$ denotes the set of valid transitions. At each step $t \in \{0, 1, \dots, K-1\}$ of an episode, the agent observes the current state $s_t \in S$, queries the valid input set $A(s_t) = \{a \in I \mid (s_t, a) \in \operatorname{dom}(\delta)\}$, executes an action $a_t \in A(s_t)$, and receives the next state $s_{t+1} = \delta(s_t, a_t)$ along with a scalar reward $r_t \in \mathbb{R}$. An episode terminates upon reaching $K$ steps, entering a terminal (sink) state ($A(s_{t+1}) = \emptyset$), or exhausting the global step budget ($\text{total\_steps} = B$), whereas resetting the environment to $s_0$ between episodes incurs zero interaction cost.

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
where unvisited valid pairs $(s, a)$ default on lookup to $q_{\text{init}} = 2.0$, $\alpha = 0.5$ is the learning rate, $\gamma = 0.9$ propagates downstream exploration potential backward from deeper protocol states, and $V(s_{t+1}) = 0.0$ enforces the zero boundary condition at sink states.

At each non-terminal state $s_t$ ($A(s_t) \neq \emptyset$), actions are chosen under an **$\epsilon$-greedy** policy with $\epsilon = 0.2$: with probability $\epsilon$, the agent samples $a_t \sim \mathcal{U}(A(s_t))$ uniformly at random to sustain stochastic exploration; with probability $1 - \epsilon = 0.8$, it exploits the learned table by sampling uniformly among near-tied maximizers $\{a \in A(s_t) \mid \max_{a' \in A(s_t)} Q(s_t, a') - Q(s_t, a) < 10^{-9}\}$.

---

## D. Algorithm 1 and Phase 1 (Q-Seeding) Handover

```text
Algorithm 1: Tabular Q-Learning with Optimistic Initialization (Standalone & Phase 1 Q-Seeding)
--------------------------------------------------------------------------------
Input : Deterministic FSM environment M = (S, s0, I, O, delta, lambda) with run budget B_run,
        max episode length K, learning rate alpha, discount factor gamma,
        exploration rate epsilon, optimistic initial value q_init.
Output: Learned action-value table Q and collected episode records E_raw
        (or collected test suite T when executed in standalone Q-Learning mode).

 1: target_budget <- min(M.budget, M.total_steps + B_run)
 2: Initialize sparse table Q <- empty map (unseen valid pairs default to q_init)
 3: Initialize episode log E_raw <- empty list
 4: while M.total_steps < target_budget do
 5:     s <- M.reset()                                                     // 0 env steps
 6:     a_ep <- empty list; R_ep <- 0.0; U_ep <- empty set
 7:     steps_before <- M.total_steps
 8:     for t = 0 to K - 1 do
 9:         if M.total_steps >= target_budget then break
10:         A_valid <- M.get_valid_actions(s)
11:         if A_valid is empty then break
12:         if rand() < epsilon then
13:             a <- UniformChoice(A_valid)
14:         else
15:             q_max <- max_{x in A_valid} LookupQ(Q, s, x, q_init)
16:             A_best <- { x in A_valid : |LookupQ(Q, s, x, q_init) - q_max| < 1e-9 }
17:             a <- UniformChoice(A_best)
18:         end if
19:         (s_next, r, done, info) <- M.step(a)                           // total_steps += 1
20:         A_next <- M.get_valid_actions(s_next)
21:         V_next <- max_{x in A_next} LookupQ(Q, s_next, x, q_init) if A_next != empty else 0.0
22:         q_old <- LookupQ(Q, s, a, q_init)
23:         Q[(s, a)] <- q_old + alpha * (r + gamma * V_next - q_old)
24:         Append a to a_ep; R_ep <- R_ep + r; U_ep <- U_ep U {(s, a, s_next)}
25:         s <- s_next
26:         if done or info.budget_exhausted or M.total_steps >= target_budget then break
27:     end for
28:     if a_ep is not empty then
29:         Append (R_ep, |U_ep|, a_ep) to E_raw
30:     end if
31:     if M.total_steps == steps_before then break
32: end while
33: return (Q, E_raw)   // or M.get_test_suite() -> T in standalone Q-Learning mode
--------------------------------------------------------------------------------
```

Algorithm 1 serves two unified roles in our experimental framework:
1. **Standalone Q-Learning:** Executes across the full interaction budget $B_{\text{run}} = B = 3{,}000$ steps and returns the test suite $T$ automatically collected by the environment from all episodes that uncover at least one new transition or transition pair.
2. **Phase 1 – Population Seeding (Q-Seeding in Q-GA and Q-GA-Seed):** Executes for $B_1 = \min(B_{\text{avail}}, \max(1, \lfloor \rho \cdot B_{\text{avail}} \rfloor))$ steps with locked seeding ratio $\rho = 0.5$ ($B_1 = 1{,}500$ steps when $B = 3{,}000$). Upon completing Phase 1, Algorithm 1 directly hands over two artifacts to Phase 2 (Algorithm 2) without relying on any surrogate value estimate: (a) the **learned action-value table $Q(s, a)$**, which already encodes high optimistic values on unvisited frontier transitions and depressed estimates on exhausted loops and reset traps, and (b) the **episode trajectory log $\mathcal{E}_{\text{raw}}$** containing $(R_{\text{ep}}, |U_{\text{ep}}|, \mathbf{a}_{\text{ep}})$ records. Phase 2 merges $\mathcal{E}_{\text{raw}}$ with newly recorded suite cases, ranks unique sequences lexicographically by $(|U(\mathbf{a})|, R_{\text{ep}}(\mathbf{a}), |\mathbf{a}|)$ to select up to $N = 12$ high-coverage seed individuals, and statically reconstructs them on $\delta$ at **zero `env.step()` cost**, preserving all $B_2 = B - B_1 = 1{,}500$ remaining steps for Q-Guided Frontier Mutation and evolutionary search.
