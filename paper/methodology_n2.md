# Phương pháp đề xuất (Phần của N2): Q-Learning Dạng Bảng với Khởi tạo Lạc quan, Algorithm 1 và Pha 1 Q-Seeding

> **[EDITORIAL NOTE]:** Văn bản dưới đây là nửa đầu của Mục **Proposed Methodology**, được thiết kế khớp toàn bộ ký hiệu hình thức ($M, S, I, \delta, A(s), B = 3{,}000, K = 20$) và thứ tự đánh số công thức **(1)** + giả mã **Algorithm 1** để nối liền mạch ngay trước `paper/methodology_n3.md` (nơi bắt đầu công thức **(2)** và **Algorithm 2**).

---

## Phần I: Phiên bản Tiếng Việt

### 1. Biểu diễn MDP Xấp xỉ cho Khám phá Máy trạng thái

Xét mô hình máy trạng thái hữu hạn xác định $M = (S, s_0, I, O, \delta, \lambda)$ được truy cập hộp đen qua môi trường thực thi với trần ngân sách $B = 3{,}000$ bước tương tác và độ dài tối đa mỗi lượt chạy (*episode*) là $K = 20$ bước. Tại mỗi bước thời gian $t \in \{0, 1, \dots, K-1\}$, tác tử quan sát trạng thái hiện hành $s_t \in S$, truy vấn tập sự kiện hợp lệ $A(s_t) = \{a \in I \mid (s_t, a) \in \operatorname{dom}(\delta)\}$, lựa chọn một hành động $a_t \in A(s_t)$ và nhận về trạng thái kế tiếp $s_{t+1} = \delta(s_t, a_t)$ cùng tín hiệu thưởng vô hướng $r_t \in \mathbb{R}$. Một lượt chạy kết thúc khi đạt đủ $K$ bước, rơi vào trạng thái kết thúc ($A(s_{t+1}) = \emptyset$), hoặc chạm trần ngân sách toàn cục ($\text{total\_steps} = B$); thao tác đặt lại môi trường về $s_0$ giữa các lượt chạy không tiêu tốn ngân sách tương tác.

Cần lưu ý một cách tường minh rằng: do mục tiêu sinh kiểm thử hướng tới tối đa hóa độ bao phủ toàn cục trên toàn bộ phiên chạy, phần thưởng $r_t$ phụ thuộc vào lịch sử các chuyển tiếp và cặp chuyển tiếp đã ghé thăm tính đến thời điểm $t$ ($\mathcal{T}_{\text{vis}}, \mathcal{P}_{\text{vis}}$) vốn không được mã hóa trực tiếp vào trạng thái $s_t$. Nếu ghép toàn bộ tập con đã thăm vào không gian trạng thái để bảo toàn tính chất Markov chặt, kích thước không gian trạng thái sẽ bùng nổ theo cấp số mũ $O(|S| \cdot 2^{|E|})$. Do đó, việc định nghĩa bảng giá trị trực tiếp trên tập trạng thái $S$ của FSM đóng vai trò một **xấp xỉ thực dụng của Quá trình quyết định Markov (MDP)** [@sutton2018reinforcement], giữ chi phí bộ nhớ ở mức $O(|E|)$ mà vẫn cung cấp tín hiệu định hướng cục bộ hiệu quả trên đồ thị.

### 2. Hàm thưởng Khám phá và Khởi tạo Giá trị Đầu Lạc quan

Để dẫn dắt tác tử đồng thời mở rộng độ bao phủ chuyển tiếp ($\text{TC}$) và độ bao phủ cặp chuyển tiếp liên tiếp ($\text{TPC}$), môi trường cấp phần thưởng phân tầng cho chuyển tiếp vừa thực thi $\tau_t = (s_t, a_t, s_{t+1})$ và (khi $t \ge 1$) cặp chuyển tiếp kề nhau $\pi_t = (\tau_{t-1}, \tau_t)$:
- **$+1.0$** nếu $\tau_t \notin \mathcal{T}_{\text{vis}}$ (khám phá một chuyển tiếp mới chưa từng đi qua);
- **$+0.5$** nếu $\tau_t \in \mathcal{T}_{\text{vis}}$ nhưng $\pi_t \notin \mathcal{P}_{\text{vis}}$ (đi lại cạnh cũ nhưng tạo thành một cặp chuyển tiếp liên tiếp mới);
- **$-0.05$** trong các trường hợp còn lại (lặp lại hoàn toàn đường đi đã biết hoặc gặp sự kiện không hợp lệ).

Tuy nhiên, cấu trúc phần thưởng khám phá trên mang tính **cạn kiệt** (*depleting reward*): mức thưởng dương ($+1.0$ hoặc $+0.5$) chỉ xuất hiện duy nhất một lần khi nhánh mới vừa mở, sau đó chuyển thành mức phạt nhẹ $-0.05$. Nếu khởi tạo bảng giá trị ở mức trung tính $Q_0(s, a) = 0.0$ với tốc độ học nhỏ, một cạnh vừa đi qua lần đầu sẽ mang giá trị dương ($Q(s, a) > 0.0$) lớn hơn mọi cạnh chưa từng thử tại cùng trạng thái ($0.0$), gây ra **bẫy giá trị $Q$ dương cũ** (*stale positive Q-value trap*): nhánh khai thác tham lam liên tục chọn lại cạnh cũ qua nhiều bước cho tới khi mức phạt $-0.05$ tích lũy đủ để kéo $Q(s, a)$ xuống dưới $0.0$. Để khắc phục triệt để hiện tượng này, nhóm áp dụng kỹ thuật **Khởi tạo giá trị đầu lạc quan (*Optimistic Initial Values*)** [@sutton2018reinforcement] bằng cách gán giá trị khởi đầu $Q_0(s, a) = q_{\text{init}} = 2.0$ (cao hơn phần thưởng tức thời cực đại $+1.0$) cho mọi cặp hợp lệ $(s, a) \in S \times A(s)$, kết hợp tốc độ học $\alpha = 0.5$. Khi phần thưởng khám phá một lần của một chuyển tiếp đã cạn kiệt về $-0.05$, giá trị mục tiêu Bellman $r + \gamma q_{\text{init}} = -0.05 + 0.9 \times 2.0 = 1.75$ nhỏ hơn nghiêm ngặt mức $q_{\text{init}} = 2.0$; với $\alpha = 0.5$, chỉ sau một vài lượt lặp lại, $Q(s, a)$ nhanh chóng suy giảm xuống dưới mức trần lạc quan của các nhánh chưa thử, buộc tác tử chuyển hướng có hệ thống sang khám phá các chuyển tiếp mới trước khi quay lại khai thác các đường dẫn sâu tới vùng biên chưa mở.

### 3. Quy tắc Cập nhật Bellman và Chiến lược $\epsilon$-greedy

Sau mỗi bước tương tác $(s_t, a_t, r_t, s_{t+1})$, tác tử cập nhật bảng giá trị hành động theo phương trình Bellman của `Q-Learning` [@watkins1992qlearning]:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma V(s_{t+1}) - Q(s_t, a_t) \right], \quad V(s_{t+1}) = \begin{cases} \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a'), & \text{nếu } A(s_{t+1}) \neq \emptyset \\ 0, & \text{nếu } A(s_{t+1}) = \emptyset \end{cases} \qquad (1)$$

trong đó:
- $Q(s, a) \in \mathbb{R}$ là giá trị kỳ vọng hiện hành của hành động $a$ tại trạng thái $s$ (mặc định bằng $q_{\text{init}} = 2.0$ nếu cặp $(s, a)$ chưa từng được cập nhật);
- $\alpha \in (0, 1]$ là tốc độ học (*learning rate*, chốt $\alpha = 0.5$ để phản ánh nhanh sự suy giảm phần thưởng trên cạnh đã đi qua);
- $\gamma \in [0, 1]$ là hệ số chiết khấu (*discount factor*, chốt $\gamma = 0.9$ để lan truyền giá trị từ các nhánh chưa mở ở độ sâu lớn ngược về các trạng thái trung gian);
- $V(s_{t+1})$ là giá trị ước lượng tốt nhất tại trạng thái kế tiếp, nhận giá trị biên bằng $0$ nếu $s_{t+1}$ là trạng thái kết thúc không còn hành động hợp lệ đi ra.

Tại mỗi trạng thái $s_t$ có $A(s_t) \neq \emptyset$, hành động $a_t$ được chọn theo chính sách **$\epsilon$-greedy** với $\epsilon = 0.2$: với xác suất $\epsilon$, tác tử chọn ngẫu nhiên đồng đều $a_t \sim \mathcal{U}(A(s_t))$ để duy trì khám phá ngẫu nhiên; với xác suất $1 - \epsilon$, tác tử khai thác bằng cách chọn đồng đều một hành động trong tập cực đại $\arg\max_{a \in A(s_t)} Q(s_t, a)$ (phá hòa ngẫu nhiên giữa các hành động chênh lệch dưới $10^{-9}$).

### 4. Giả mã Algorithm 1 và Cơ chế Bàn giao sang Pha 1 (`Q-Seeding`)

```text
Algorithm 1: Tabular Q-Learning with Optimistic Initialization (Standalone & Phase 1 Q-Seeding)
--------------------------------------------------------------------------------
Input : Deterministic FSM environment M with transition step budget B_run,
        max episode length K, learning rate alpha, discount factor gamma,
        exploration rate epsilon, optimistic initial value q_init.
Output: Trained action-value table Q and collected episode records E_raw
        (or collected test suite TS when executed in standalone mode).

 1: target_budget <- min(M.budget, M.total_steps + B_run)
 2: Initialize sparse table Q <- empty map (unseen valid pairs default to q_init)
 3: Initialize episode log E_raw <- empty list
 4: while M.total_steps < target_budget do
 5:     s <- M.reset()                                                    // costs 0 steps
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
19:         (s_next, r, done, info) <- M.step(a)                          // total_steps += 1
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
33: return (Q, E_raw)   // or M.get_test_suite() in standalone Q-Learning mode
--------------------------------------------------------------------------------
```

Thuật toán `Algorithm 1` đảm nhiệm hai vai trò thống nhất trong khung thực nghiệm:
1. **Chế độ độc lập (`Q-Learning`):** Chạy xuyên suốt toàn bộ ngân sách $B_{\text{run}} = B = 3{,}000$ bước và xuất bộ kiểm thử $T$ được `Environment` tự động thu nạp từ mọi lượt chạy mở được ít nhất một chuyển tiếp hoặc cặp chuyển tiếp mới.
2. **Pha 1 – Khởi tạo quần thể (`Q-Seeding` trong `Q-GA` và `Q-GA-Seed`):** Chạy trong phần ngân sách khởi động $B_1 = \min(B_{\text{avail}}, \max(1, \lfloor \rho \cdot B_{\text{avail}} \rfloor))$ với $\rho = 0.2$ (tức $600$ bước đầu khi $B = 3{,}000$). Kết thúc Pha 1, thuật toán bàn giao trực tiếp hai cấu trúc dữ liệu sang Pha 2 mà không cần dùng bảng ước lượng đại diện (*surrogate Q-table*): (a) **bảng giá trị thực $Q(s, a)$** đã phản ánh cấu trúc nhánh mở và các bẫy quay lui của FSM, và (b) **nhật ký lượt chạy $\mathcal{E}_{\text{raw}}$** chứa bộ ba $(R_{\text{ep}}, |U_{\text{ep}}|, \mathbf{a}_{\text{ep}})$ của từng episode. Pha 2 hợp nhất $\mathcal{E}_{\text{raw}}$ với các ca kiểm thử mới thu được trong Pha 1, xếp hạng giảm dần theo thứ tự từ điển $(|U(\mathbf{a})|, R_{\text{ep}}(\mathbf{a}), |\mathbf{a}|)$ để trích xuất tối đa $N = 20$ chuỗi hạt giống chất lượng cao, rồi tái dựng tĩnh trên $\delta$ tốn **0 bước `env.step()`**, bảo toàn trọn vẹn $B_2 = 2{,}400$ bước còn lại cho quá trình tiến hóa GA có định hướng.

---

## Part II: English Version

### 1. Approximate MDP Formulation for FSM Exploration

Consider a deterministic FSM/Mealy model $M = (S, s_0, I, O, \delta, \lambda)$ accessed as a black box under a total interaction budget of $B = 3{,}000$ steps and a per-episode horizon of $K = 20$ steps. At each step $t \in \{0, 1, \dots, K-1\}$, the agent observes the current state $s_t \in S$, queries the valid input set $A(s_t) = \{a \in I \mid (s_t, a) \in \operatorname{dom}(\delta)\}$, executes an action $a_t \in A(s_t)$, and receives the next state $s_{t+1} = \delta(s_t, a_t)$ along with a scalar reward $r_t \in \mathbb{R}$. An episode terminates upon reaching $K$ steps, entering a sink state ($A(s_{t+1}) = \emptyset$), or exhausting the global step budget ($\text{total\_steps} = B$), whereas resetting the environment to $s_0$ incurs zero interaction cost.

We explicitly note that because test generation aims to maximize cumulative structural coverage across the entire run, $r_t$ depends on the global history of previously visited transitions and transition pairs ($\mathcal{T}_{\text{vis}}, \mathcal{P}_{\text{vis}}$), which is not encoded in $s_t$. Augmenting the state space with the subset of visited elements to restore strict Markovian dynamics would cause an exponential state blow-up of $O(|S| \cdot 2^{|E|})$. Defining the action-value table directly over $S$ therefore serves as a **pragmatic Markov Decision Process (MDP) approximation** [@sutton2018reinforcement] that keeps space complexity at $O(|E|)$ while providing effective step-level guidance across the FSM graph.

### 2. Exploration Reward Shaping and Optimistic Initialization

To jointly drive Transition Coverage ($\text{TC}$) and Transition-Pair Coverage ($\text{TPC}$), the environment assigns a three-tier reward to each traversed transition $\tau_t = (s_t, a_t, s_{t+1})$ and (for $t \ge 1$) consecutive pair $\pi_t = (\tau_{t-1}, \tau_t)$:
- **$+1.0$** if $\tau_t \notin \mathcal{T}_{\text{vis}}$ (discovering a previously unvisited transition);
- **$+0.5$** if $\tau_t \in \mathcal{T}_{\text{vis}}$ and $\pi_t \notin \mathcal{P}_{\text{vis}}$ (revisiting a known transition that forms a new consecutive transition pair);
- **$-0.05$** otherwise (repeating an already covered traversal or attempting an invalid event).

Crucially, this coverage reward is **depleting**: positive rewards ($+1.0$ or $+0.5$) are granted only once upon first discovery, after which subsequent traversals incur a $-0.05$ penalty. Under standard zero initialization $Q_0(s, a) = 0.0$ with a small learning rate, a newly traversed edge acquires a positive value ($Q(s, a) > 0.0$) that exceeds all untried actions ($0.0$) at the same state, inducing a **stale positive Q-value trap** in which greedy exploitation repeatedly re-selects already visited edges until enough $-0.05$ penalties accumulate to push $Q(s, a)$ below zero. To eliminate this pathology, we adopt **Optimistic Initial Values** [@sutton2018reinforcement] by setting $Q_0(s, a) = q_{\text{init}} = 2.0$ (strictly above the maximum immediate reward $+1.0$) for all valid pairs $(s, a) \in S \times A(s)$, paired with a responsive learning rate $\alpha = 0.5$. Once an edge's one-time discovery bonus depletes to $-0.05$, its Bellman target $r + \gamma q_{\text{init}} = -0.05 + 0.9 \times 2.0 = 1.75$ falls strictly below $q_{\text{init}} = 2.0$; with $\alpha = 0.5$, a few subsequent revisits rapidly drive $Q(s, a)$ below the optimistic ceiling of untried edges, compelling the agent to systematically explore unvisited transitions before routing through deeper states toward uncovered frontiers.

### 3. Bellman Update Rule and $\epsilon$-greedy Policy

Following each transition tuple $(s_t, a_t, r_t, s_{t+1})$, the action-value table is updated according to the tabular `Q-Learning` Bellman rule [@watkins1992qlearning]:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma V(s_{t+1}) - Q(s_t, a_t) \right], \quad V(s_{t+1}) = \begin{cases} \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a'), & \text{if } A(s_{t+1}) \neq \emptyset \\ 0, & \text{if } A(s_{t+1}) = \emptyset \end{cases} \qquad (1)$$

where $Q(s, a) \in \mathbb{R}$ denotes the estimated value of executing $a$ in state $s$ (defaulting to $q_{\text{init}} = 2.0$ prior to its first update), $\alpha = 0.5$ is the learning rate, $\gamma = 0.9$ is the discount factor propagating future exploration potential backward from deeper states, and $V(s_{t+1})$ enforces the terminal boundary condition $V(s_{t+1}) = 0$ whenever $s_{t+1}$ is a sink state. Action selection at each non-terminal state $s_t$ follows an **$\epsilon$-greedy** policy ($\epsilon = 0.2$), choosing $a_t \sim \mathcal{U}(A(s_t))$ with probability $\epsilon$ and breaking ties uniformly at random within $\arg\max_{a \in A(s_t)} Q(s_t, a)$ (within tolerance $10^{-9}$) with probability $1 - \epsilon$.

### 4. Algorithm 1 and Phase 1 (`Q-Seeding`) Hand-off

`Algorithm 1` serves two unified roles in our framework:
1. **Standalone `Q-Learning`:** Executes across the full budget $B_{\text{run}} = B = 3{,}000$ steps and returns the test suite $T$ automatically collected by `Environment` from episodes that discover at least one new transition or transition pair.
2. **Phase 1 – Population Seeding (`Q-Seeding` in `Q-GA` and `Q-GA-Seed`):** Executes for $B_1 = \min(B_{\text{avail}}, \max(1, \lfloor \rho \cdot B_{\text{avail}} \rfloor))$ steps with $\rho = 0.2$ ($600$ steps when $B = 3{,}000$). At the end of Phase 1, it directly hands off (a) the **trained action-value table $Q(s, a)$** (encoding discovered frontier potential and negative penalties on reset traps without resorting to any surrogate Q-table) and (b) the **episode log $\mathcal{E}_{\text{raw}}$** containing $(R_{\text{ep}}, |U_{\text{ep}}|, \mathbf{a}_{\text{ep}})$ tuples. Phase 2 merges $\mathcal{E}_{\text{raw}}$ with newly recorded suite cases, ranks unique sequences lexicographically by $(|U(\mathbf{a})|, R_{\text{ep}}(\mathbf{a}), |\mathbf{a}|)$ to select up to $N = 20$ seed individuals, and reconstructs them statically over $\delta$ at **zero `env.step()` cost**, preserving all $B_2 = 2{,}400$ remaining steps for guided evolutionary search.
