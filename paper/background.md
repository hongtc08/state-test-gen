## Phần 1: Bản tiếng Việt

### 2. Cơ sở lý thuyết (Background)

Phần này trình bày ba nền tảng lý thuyết cốt lõi làm cơ sở cho bài toán sinh ca kiểm thử tự động trên phần mềm hướng trạng thái: mô hình máy trạng thái hữu hạn xác định (chủ yếu dưới dạng máy Mealy cho các giao thức thực tế), học tăng cường với thuật toán Q-Learning, và thuật toán di truyền (Genetic Algorithm – GA). Các định nghĩa hình thức và hệ thống ký hiệu thống nhất dưới đây sẽ được sử dụng xuyên suốt phần Phương pháp đề xuất (Mục 3) và Thiết lập thực nghiệm (Mục 4).

#### 2.1. Mô hình Máy trạng thái hữu hạn (Finite State Machines)

- **Định nghĩa hình thức:** Trong kiểm thử dựa trên mô hình (_Model-Based Testing_), hành vi của hệ thống phản ứng hoặc giao thức truyền thông thường được mô tả bằng **Máy trạng thái hữu hạn xác định (Deterministic FSM)** dưới dạng **Máy Mealy** (_Mealy Machine_, Mealy 1955; Lee & Yannakakis 1996):
  $$M = (S, s_0, I, O, \delta, \lambda)$$
  trong đó:
  - $S$ là tập hữu hạn các trạng thái (_states_), với $s_0 \in S$ là trạng thái khởi tạo (_initial state_);
  - $I$ là tập hữu hạn các ký hiệu sự kiện đầu vào (_input alphabet_);
  - $O$ là tập hữu hạn các ký hiệu đầu ra quan sát được (_output alphabet_);
  - $\delta: S \times I \rightharpoonup S$ là hàm chuyển trạng thái đơn trị (_deterministic transition function_, có thể là hàm từng phần nếu một số sự kiện không hợp lệ tại trạng thái đang xét, khi đó tập hành động hợp lệ tại $s$ là $A(s) = \{a \in I \mid \delta(s, a) \text{ xác định}\}$);
  - $\lambda: S \times I \rightharpoonup O$ là hàm đầu ra ánh xạ cặp $(s, a)$ sang phản hồi quan sát được từ bên ngoài (trường hợp mô hình thuần chuyển trạng thái không gắn nhãn đầu ra, $\lambda(s, a)$ được quy ước bằng trạng thái đích $\delta(s, a)$).

- **Chuỗi thực thi và các độ đo bao phủ:** Một ca kiểm thử (_test case_) là một chuỗi hữu hạn các sự kiện đầu vào độ dài $k \le K$ bắt đầu từ $s_0$:
  $$w = (a_1, a_2, \dots, a_k) \in I^*, \quad k \le K$$
  (với $K = 20$ trong thiết lập thực nghiệm của nghiên cứu này). Một bộ kiểm thử (_test suite_) $T = \{w_1, w_2, \dots, w_m\}$ là tập hợp các ca kiểm thử được thu nạp. Khi xem cấu trúc chuyển trạng thái của $M$ như một đồ thị có hướng, hiệu quả khám phá được đánh giá qua ba độ đo bao phủ có quan hệ bao hàm chặt chẽ tăng dần ($\text{TPC} \succ \text{TC} \succ \text{SC}$) theo phân cấp chuẩn đồ thị FSM (Lee & Yannakakis 1996; Rechtberger et al. 2022):
  - **Độ bao phủ trạng thái (_State Coverage_ – $\text{SC}$, hay _Node Coverage / All States Coverage_):** Tỷ lệ phần trăm các trạng thái trong $S$ được ghé thăm ít nhất một lần:
    $$\text{SC}(T) = \frac{|S_{\text{visited}}|}{|S|} \times 100\%$$
  - **Độ bao phủ chuyển trạng thái (_Transition Coverage_ – $\text{TC}$, hay _Edge Coverage / 0-Switch / All Transitions Coverage_):** Tỷ lệ phần trăm các chuyển tiếp hợp lệ $e = (s, a, \delta(s, a)) \in E$ đã được kích hoạt ít nhất một lần:
    $$\text{TC}(T) = \frac{|E_{\text{visited}}|}{|E|} \times 100\%$$
  - **Độ bao phủ cặp chuyển tiếp (_Transition-Pair Coverage_ – $\text{TPC}$, hay _Edge-Pair Coverage / 1-Switch / All Transition Pairs Coverage_):** Tỷ lệ phần trăm các cặp hai chuyển tiếp kề nhau $\mathcal{P}_{\text{pair}} = \{((s_1, a_1, s_2), (s_2, a_2, s_3)) \in E \times E\}$ đã được đi qua liên hoàn, phản ánh khả năng kiểm thử chuỗi tương tác sâu và bao hàm chặt chẽ $\text{TC}$ (Rechtberger et al. 2022):
    $$\text{TPC}(T) = \frac{|\mathcal{P}_{\text{visited}}|}{|\mathcal{P}_{\text{pair}}|} \times 100\%$$
    Do độ bao phủ chuyển tiếp cấu trúc đơn lẻ chỉ đảm bảo phát hiện lỗi đầu ra mà có thể bỏ sót lỗi chuyển trạng thái (Lee & Yannakakis 1996; Hierons & Mousavi 2025), chất lượng phát hiện lỗi tổng thể của $T$ được đánh giá bổ sung bằng **Điểm đột biến (_Mutation Score_ – $\text{MS}$)** thông qua việc thực thi $T$ trên các bản sao cài lỗi (_mutants_) của $M$ sinh bởi các toán tử đột biến FSM chuẩn (Papadakis et al. 2019).

#### 2.2. Học tăng cường và Q-learning (Reinforcement Learning & Q-learning)

- **Ánh xạ sang bài toán MDP:** Bài toán tương tác tuần tự để khám phá FSM có thể được mô hình hóa xấp xỉ dưới dạng **Quá trình quyết định Markov (MDP)** gồm bộ 5 thành phần $(S, A, P, R, \gamma)$ (Sutton & Barto 2018):
  - Tập trạng thái $S$ tương ứng trực tiếp với các trạng thái của mô hình FSM;
  - Tập hành động tại mỗi trạng thái $s$ là tập sự kiện hợp lệ $A(s) \subseteq I$;
  - Xác suất chuyển $P(s' \mid s, a)$ là tất định ($1$ tại $s' = \delta(s, a)$ và $0$ ở các trạng thái khác);
  - Hàm thưởng tức thời $r_{t+1} = R(s_t, a_t, s_{t+1})$ khuyến khích khám phá các nhánh mới chưa từng thăm: $+1.0$ khi đi qua một chuyển tiếp mới, $+0.5$ khi chuyển tiếp đã cũ nhưng tạo thành một _transition-pair_ mới, và $-0.05$ khi lặp lại hoàn toàn đường đi cũ hoặc gặp hành động không hợp lệ;
  - Hệ số chiết khấu $\gamma \in [0, 1)$ phản ánh mức độ ưu tiên phần thưởng tương lai. _(Lưu ý: do phần thưởng khám phá phụ thuộc lịch sử các cạnh đã thăm trong toàn phiên chạy, mô hình MDP trên trạng thái FSM đóng vai trò xấp xỉ thực dụng cho tác tử học)._

- **Công thức cập nhật Q-value:** Thuật toán **Q-Learning** (Watkins & Dayan 1992) học hàm giá trị hành động $Q(s, a)$ mà không cần biết trước cấu trúc đầy đủ của $M$ (_model-free_), cập nhật sau mỗi bước tương tác $(s_t, a_t, r_{t+1}, s_{t+1})$ theo phương trình Bellman:
  $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma \max_{a \in A(s_{t+1})} Q(s_{t+1}, a) - Q(s_t, a_t) \right]$$
  trong đó $\alpha \in (0, 1]$ là tốc độ học (_learning rate_) và $\gamma \in [0, 1)$ là hệ số chiết khấu (_discount factor_). Trong dự án, bộ tham số mặc định theo hợp đồng giao diện là $\alpha = 0.1$ và $\gamma = 0.9$.

- **Chính sách cân bằng Khám phá – Khai thác:** Để tránh kẹt sớm ở các nhánh nông, tác tử áp dụng chiến lược **$\epsilon$-greedy** (Sutton & Barto 2018): tại trạng thái $s_t$, tác tử chọn ngẫu nhiên một hành động hợp lệ trong $A(s_t)$ với xác suất $\epsilon$ (khám phá, mặc định $\epsilon = 0.2$) và chọn hành động tối đa hóa $Q(s_t, a)$ với xác suất $1 - \epsilon$ (khai thác, phá hòa ngẫu nhiên).

> **[NOTE — Bổ sung sau cho `src/algos/qlearn.py` (N2)]:** Hiện tại file `src/algos/qlearn.py` mới dừng ở phần mô tả hợp đồng API (`alpha=0.1, gamma=0.9, epsilon=0.2`), chưa có mã nguồn cài đặt chính thức từ N2. Sau khi N2 hoàn thiện và merge `qlearn.py`, cần rà soát lại xem thuật toán Q-Learning độc lập có dùng cơ chế khởi tạo bảng Q đặc biệt, giảm dần $\epsilon$ (_epsilon decay_), hay xử lý trạng thái kết thúc khác với mô tả trên hay không để bổ sung vào mục 2.2 (hoặc Mục 3).

#### 2.3. Thuật toán Di truyền (Genetic Algorithms)

- **Biểu diễn bài toán:** **Thuật toán di truyền (GA)** là phương pháp tìm kiếm metaheuristic mô phỏng tiến hóa tự nhiên (Holland 1975; Goldberg 1989). Khi áp dụng cho bài toán sinh kiểm thử FSM, mỗi cá thể (_individual / chromosome_) $x$ biểu diễn một ca kiểm thử hợp lệ — gồm chuỗi sự kiện thực thi $w = (a_1, \dots, a_k)$ với $k \le K$, vết trạng thái tương ứng và giá trị thích nghi $f(x)$ (_fitness_). Ở thế hệ $t$, GA duy trì một quần thể $P(t)$ gồm $N$ cá thể ($N = 20$ trong `src/algos/ga.py`).

- **Chu trình tiến hóa chuẩn trên FSM:** Khác với GA trên miền số hay chuỗi tự do, mỗi bước tiến hóa trên FSM cần đảm bảo tính hợp lệ của chuỗi hành động trên đồ thị chuyển tiếp:
  1. **Khởi tạo quần thể (_Initialization_):** Ở GA thuần túy, $N$ cá thể ban đầu được sinh hoàn toàn ngẫu nhiên bằng cách thực thi (_rollout_) các chuỗi hành động hợp lệ trên môi trường $M$ với độ dài tối đa $K$ (tiền đề để so sánh với cơ chế gieo mầm có định hướng _Q-Seeding_ ở `Q-GA`).
  2. **Chọn lọc (_Selection_) & Bảo tồn ưu tú (_Elitism_):** Đánh giá các cá thể bằng hàm thích nghi $f(x)$, giữ lại $E$ cá thể tốt nhất sang thế hệ sau (_Elitism_, $E = 2$), đồng thời dùng **Chọn lọc đấu loại (_Tournament Selection_)** kích thước $k_{\text{tour}}$ ($k_{\text{tour}} = 3$) để chọn cặp cha mẹ.
  3. **Lai ghép (_Crossover_):** Trao đổi đoạn gen giữa hai cá thể cha mẹ bằng lai ghép một điểm cắt (_single-point crossover_) với xác suất $p_c$ ($p_c = 0.8$).
  4. **Đột biến (_Mutation_) & Sửa lỗi động (_Dynamic Repair_):** Với xác suất $p_m$ ($p_m = 0.2$), một vị trí gen được đột biến ngẫu nhiên sang một sự kiện hợp lệ khác tại trạng thái tương ứng; do cả lai ghép lẫn đột biến đều có thể làm sai lệch phần đuôi chuỗi sự kiện trên FSM, cơ chế **Sửa lỗi động (_Dynamic Repair_)** tự động thay thế hoặc sinh tiếp các bước hợp lệ từ $A(s)$ trong quá trình thực thi. _(Cơ chế đột biến hoàn toàn ngẫu nhiên này là điểm đối chiếu trực tiếp với Q-Guided Mutation của `Q-GA` trình bày ở Mục 3)._

> **[NOTE — Về code & nguồn trích dẫn cho mục 2.3]:**
>
> - Code `src/algos/ga.py` hiện đã có sẵn trên `main` với `pop_size=20, tournament_k=3, crossover_rate=0.8, mutation_rate=0.2, elite_size=2`. Công thức hàm thích nghi chi tiết và cơ chế hiệu chỉnh _Structural Fitness_ cho Elite thuộc về **Mục 3 (Methodology)**; nếu nhóm có tinh chỉnh siêu tham số trước mốc Code Freeze (29/11), cần đồng bộ lại các con số trong mục này.
> - `[NOTE nguồn]`: Đã có nguồn gốc `Holland (1975)` và `Goldberg (1989)`. Nếu muốn trích dẫn nguồn riêng cho _Tournament Selection_ hoặc _Dynamic Repair_ trên FSM, cần tự tìm thêm nguồn học thuật phù hợp và bổ sung vào `paper/references.bib`.

#### 2.4. Bảng tóm tắt ký hiệu (Notation Table)

| Ký hiệu                             | Ý nghĩa                                                            | Giá trị / Ghi chú trong hệ thống                       |
| ----------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------ |
| $M$                                 | Mô hình máy Mealy / FSM xác định $(S, s_0, I, O, \delta, \lambda)$ | Đọc từ JSON (`src/env.py`, `src/sut.py`)               |
| $S, s_0$                            | Tập trạng thái và trạng thái khởi tạo                              | Đủ 100% trạng thái trong JSON                          |
| $I, O$                              | Tập sự kiện đầu vào và tập ký hiệu đầu ra Mealy                    | Tách từ nhãn `input / output`                          |
| $\delta, \lambda$                   | Hàm chuyển trạng thái và hàm đầu ra                                | $\delta(s, a) \to s'$, $\lambda(s, a) \to o$           |
| $A(s)$                              | Tập hành động (sự kiện) hợp lệ tại trạng thái $s$                  | `env.get_valid_actions(s)`                             |
| $E, \mathcal{P}_{\text{pair}}$      | Tập chuyển tiếp hợp lệ và tập cặp chuyển tiếp liên tiếp            | Dùng cho tính $\text{TC}$ và $\text{TPC}$              |
| $w, K$                              | Một ca kiểm thử (chuỗi sự kiện) và độ dài tối đa của 1 episode     | $K = 20$ bước (`max_steps_per_ep`)                     |
| $T$                                 | Bộ kiểm thử (_Test Suite_) thu thập được                           | Lưu tự động trong `Environment`                        |
| $B$                                 | Ngân sách tương tác tối đa (tổng số lần gọi `env.step()`)          | $B = 3.000$ bước                                       |
| $\text{SC}, \text{TC}, \text{TPC}$  | Độ bao phủ trạng thái, chuyển tiếp và cặp chuyển tiếp (%)          | Thang `0.0 – 100.0`                                    |
| $\text{MS}$                         | Điểm đột biến (_Mutation Score_, %)                                | Chấm bởi `src/mutation.py`                             |
| $Q(s, a), \alpha, \gamma, \epsilon$ | Giá trị Q, tốc độ học, hệ số chiết khấu, xác suất khám phá         | Mặc định $\alpha = 0.1, \gamma = 0.9, \epsilon = 0.2$  |
| $r_t$                               | Phần thưởng môi trường trả về tại bước $t$                         | `+1.0` (cạnh mới), `+0.5` (cặp mới), `-0.05` (lặp/lỗi) |
| $P(t), N, f(x)$                     | Quần thể GA ở thế hệ $t$, kích thước quần thể và hàm thích nghi    | $N = 20$ (`pop_size`)                                  |
| $k_{\text{tour}}, p_c, p_m, E$      | Kích thước đấu loại, xác suất lai ghép, đột biến, số lượng Elite   | $k_{\text{tour}} = 3, p_c = 0.8, p_m = 0.2, E = 2$     |

#### 2.5. Phát biểu bài toán và Cầu nối sang Phương pháp đề xuất

- **Phát biểu bài toán:** Cho trước một hệ thống mô phỏng máy trạng thái hữu hạn xác định $M$ (tương tác hộp đen thông qua giao diện `reset()`, `get_valid_actions(s)` và `step(a)`), với độ dài mỗi ca kiểm thử bị giới hạn tối đa $K = 20$ bước và tổng ngân sách tương tác bị giới hạn ở $B = 3.000$ lần gọi `step()`. Mục tiêu là tự động sinh ra một bộ kiểm thử $T = \{w_1, \dots, w_m\}$ sao cho tối đa hóa đồng thời độ bao phủ cấu trúc (đặc biệt là $\text{TC}$ và $\text{TPC}$) và khả năng phát hiện lỗi ($\text{MS}$) với tốc độ hội tụ nhanh và độ ổn định cao qua nhiều lần chạy độc lập.

- **Cầu nối sang Phương pháp đề xuất:** Trên các giao thức thực tế có nhiều nhánh sâu và các trạng thái bẫy quay lui/đóng kết nối, các phương pháp đứng độc lập đều bộc lộ hạn chế rõ rệt: _Random Walk_ suy giảm xác suất theo hàm mũ khi độ sâu nhánh tăng; _Q-Learning_ thuần túy dễ hội tụ chậm hoặc bị kẹt khai thác các vòng lặp cục bộ khi phần thưởng khám phá suy giảm; trong khi _GA thuần túy_ lại khởi tạo quần thể và đột biến hoàn toàn ngẫu nhiên, lãng phí ngân sách tương tác ở giai đoạn đầu và khi sửa chuỗi sai lệch. Để khắc phục hai điểm yếu bổ trợ này, Mục 3 trình bày thuật toán lai ghép **Q-GA** cùng hai biến thể thành phần **Q-GA-Seed** (gieo mầm quần thể từ Q-Learning) và **Q-GA-Mut** (đột biến và sửa lỗi động có định hướng bảng Q).

---

## Part 2: English Version

### 2. Background

This section introduces the three foundational pillars underlying automated test generation for stateful software systems: deterministic finite state machines (specifically Mealy machines for real-world protocols), reinforcement learning via Q-Learning, and standard Genetic Algorithms (GAs). The formal definitions and notation established here are used consistently throughout the Proposed Methodology (Section 3) and Experimental Setup (Section 4).

#### 2.1. Finite State Machines

- **Formal Definition:** In model-based testing, the behavior of reactive systems and network protocols is commonly modeled as a **Deterministic Finite State Machine (Deterministic FSM)** formulated as a **Mealy Machine** (Mealy 1955; Lee & Yannakakis 1996):
  $$M = (S, s_0, I, O, \delta, \lambda)$$
  where:
  - $S$ is a finite set of states, with $s_0 \in S$ denoting the initial state;
  - $I$ is a finite input alphabet representing triggering events;
  - $O$ is a finite output alphabet representing observable responses;
  - $\delta: S \times I \rightharpoonup S$ is the deterministic (possibly partial) state-transition function, inducing the set of valid actions at state $s$ as $A(s) = \{a \in I \mid \delta(s, a) \text{ is defined}\}$;
  - $\lambda: S \times I \rightharpoonup O$ is the output function mapping each valid pair $(s, a)$ to its externally observable output (when explicit output labels are absent, $\lambda(s, a)$ defaults to the target state $\delta(s, a)$).

- **Execution Sequences and Coverage Criteria:** A test case is a finite input sequence of length $k \le K$ executed from $s_0$:
  $$w = (a_1, a_2, \dots, a_k) \in I^*, \quad k \le K$$
  (with $K = 20$ in our experimental setup). A test suite $T = \{w_1, w_2, \dots, w_m\}$ is a collection of such test cases. Viewing the transition structure of $M$ as a directed graph, exploration effectiveness is evaluated through three structural coverage criteria obeying a strict subsumption hierarchy ($\text{TPC} \succ \text{TC} \succ \text{SC}$) (Lee & Yannakakis 1996; Rechtberger et al. 2022):
  - **State Coverage ($\text{SC}$, also known as _Node Coverage / All States Coverage_):** The percentage of states in $S$ visited at least once:
    $$\text{SC}(T) = \frac{|S_{\text{visited}}|}{|S|} \times 100\%$$
  - **Transition Coverage ($\text{TC}$, also known as _Edge Coverage / 0-Switch / All Transitions Coverage_):** The percentage of valid transitions $e = (s, a, \delta(s, a)) \in E$ traversed at least once:
    $$\text{TC}(T) = \frac{|E_{\text{visited}}|}{|E|} \times 100\%$$
  - **Transition-Pair Coverage ($\text{TPC}$, also known as _Edge-Pair Coverage / 1-Switch / All Transition Pairs Coverage_):** The percentage of adjacent transition pairs $\mathcal{P}_{\text{pair}} = \{((s_1, a_1, s_2), (s_2, a_2, s_3)) \in E \times E\}$ exercised sequentially, capturing deep multi-step interactions while strictly subsuming $\text{TC}$ (Rechtberger et al. 2022):
    $$\text{TPC}(T) = \frac{|\mathcal{P}_{\text{visited}}|}{|\mathcal{P}_{\text{pair}}|} \times 100\%$$
    Because structural transition coverage alone guarantees detecting only output faults and may miss state-transfer faults (Lee & Yannakakis 1996; Hierons & Mousavi 2025), overall fault-detection capability is evaluated via the **Mutation Score ($\text{MS}$)** by executing $T$ against faulty copies (_mutants_) of $M$ generated by standard FSM mutation operators (Papadakis et al. 2019).

#### 2.2. Reinforcement Learning and Q-Learning

- **MDP Formulation:** Sequential interaction for exploring an FSM can be approximated as a **Markov Decision Process (MDP)** defined by the 5-tuple $(S, A, P, R, \gamma)$ (Sutton & Barto 2018):
  - The state set $S$ corresponds directly to the FSM states;
  - The action set at state $s$ is the set of valid input events $A(s) \subseteq I$;
  - The transition kernel $P(s' \mid s, a)$ is deterministic ($1$ if $s' = \delta(s, a)$ and $0$ otherwise);
  - The immediate reward $r_{t+1} = R(s_t, a_t, s_{t+1})$ incentivizes discovering unexplored paths: $+1.0$ for a newly traversed transition, $+0.5$ for an already-visited transition that forms a new transition-pair, and $-0.05$ for a fully repeated traversal or an invalid action;
  - The discount factor $\gamma \in [0, 1)$ weights future rewards. _(Note: because exploration rewards depend on the history of previously visited transitions and pairs across the run, using FSM states as MDP states serves as a pragmatic approximation for online exploration)._

- **Q-Value Update Rule:** **Q-Learning** (Watkins & Dayan 1992) is a model-free algorithm that learns an action-value table $Q(s, a)$ through interaction tuples $(s_t, a_t, r_{t+1}, s_{t+1})$ using the Bellman update:
  $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma \max_{a \in A(s_{t+1})} Q(s_{t+1}, a) - Q(s_t, a_t) \right]$$
  where $\alpha \in (0, 1]$ is the learning rate (default $\alpha = 0.1$) and $\gamma \in [0, 1)$ is the discount factor (default $\gamma = 0.9$).

- **Exploration–Exploitation Policy:** To prevent premature convergence on shallow branches, the agent employs an **$\epsilon$-greedy** policy (Sutton & Barto 2018): at state $s_t$, it selects a valid action from $A(s_t)$ uniformly at random with probability $\epsilon$ (exploration, default $\epsilon = 0.2$), and selects an action maximizing $Q(s_t, a)$ with probability $1 - \epsilon$ (exploitation, breaking ties uniformly at random).

> **[NOTE — To be finalized after N2 completes `src/algos/qlearn.py`]:** Currently `src/algos/qlearn.py` only contains a stub docstring and the API contract (`alpha=0.1, gamma=0.9, epsilon=0.2`). Once N2 merges the full implementation in Sprint 2, verify whether standalone Q-Learning uses any specific Q-table initialization, $\epsilon$-decay schedule, or episode termination rule and update Section 2.2 (or Section 3) accordingly.

#### 2.3. Genetic Algorithms

- **Problem Representation:** A **Genetic Algorithm (GA)** is a population-based metaheuristic inspired by natural evolution (Holland 1975; Goldberg 1989). In FSM test generation, each individual (chromosome) $x$ encodes a valid test case—comprising an executed input sequence $w = (a_1, \dots, a_k)$ with $k \le K$, its corresponding state trace, and a scalar fitness score $f(x)$. At generation $t$, the GA maintains a population $P(t)$ of $N$ individuals ($N = 20$ in `src/algos/ga.py`).

- **Evolutionary Cycle on FSMs:** Unlike unconstrained sequence optimization, each evolutionary generation on an FSM must preserve path feasibility:
  1. **Initialization:** In pure GA, the initial $N$ individuals are generated entirely at random via valid rollouts of up to $K$ steps on the FSM environment (providing the baseline contrast for Q-Learning-based _Q-Seeding_ in Q-GA).
  2. **Selection & Elitism:** Individuals are evaluated by a fitness function $f(x)$; the top $E$ individuals are preserved unchanged into the next generation (_Elitism_, $E = 2$), while parent pairs are chosen via **Tournament Selection** of size $k_{\text{tour}}$ ($k_{\text{tour}} = 3$).
  3. **Crossover:** Parent event sequences exchange tails through **Single-point Crossover** with probability $p_c$ ($p_c = 0.8$).
  4. **Mutation & Dynamic Repair:** With probability $p_m$ ($p_m = 0.2$), a randomly chosen gene is mutated to another valid event at its corresponding state. Because crossover and mutation can invalidate subsequent actions along the FSM graph, **Dynamic Repair** replaces invalid genes and completes truncated suffixes using valid actions from $A(s)$ during rollout. _(This purely random mutation operator serves as the direct baseline for Q-Guided Mutation in Section 3)._

> **[NOTE — Implementation & Citation Notes for Section 2.3]:**
>
> - `src/algos/ga.py` is already implemented on `main` with `pop_size=20, tournament_k=3, crossover_rate=0.8, mutation_rate=0.2, elite_size=2`. The exact composite fitness formula and Elite structural fitness re-evaluation belong in **Section 3 (Methodology)**; re-check parameter values if tuned before Code Freeze (29/11).
> - `[Citation Note]`: Holland (1975) and Goldberg (1989) cover foundational GA theory; if dedicated citations are desired for _Tournament Selection_ or _Dynamic Repair_ on FSMs, please look up and add those entries to `paper/references.bib`.

#### 2.4. Notation Summary

| Symbol                              | Meaning                                                            | Value / Role in This Work                                      |
| ----------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------- |
| $M$                                 | Deterministic Mealy / FSM model $(S, s_0, I, O, \delta, \lambda)$  | Loaded from JSON (`src/env.py`, `src/sut.py`)                  |
| $S, s_0$                            | State set and initial state                                        | Complete state list in JSON                                    |
| $I, O$                              | Input event alphabet and observable Mealy output alphabet          | Parsed from `input / output` labels                            |
| $\delta, \lambda$                   | Transition function and output function                            | $\delta(s, a) \to s'$, $\lambda(s, a) \to o$                   |
| $A(s)$                              | Set of valid input events at state $s$                             | `env.get_valid_actions(s)`                                     |
| $E, \mathcal{P}_{\text{pair}}$      | Set of valid transitions and consecutive transition pairs          | Used for $\text{TC}$ and $\text{TPC}$                          |
| $w, K$                              | Test case (input sequence) and max episode length                  | $K = 20$ steps (`max_steps_per_ep`)                            |
| $T$                                 | Collected test suite                                               | Automatically stored by `Environment`                          |
| $B$                                 | Total interaction budget (`env.step()` calls)                      | $B = 3,000$ steps                                              |
| $\text{SC}, \text{TC}, \text{TPC}$  | State, Transition, and Transition-Pair Coverage (%)                | Range `0.0 – 100.0`                                            |
| $\text{MS}$                         | Mutation Score (%)                                                 | Computed by `src/mutation.py`                                  |
| $Q(s, a), \alpha, \gamma, \epsilon$ | Action-value table, learning rate, discount, exploration rate      | Defaults $\alpha = 0.1, \gamma = 0.9, \epsilon = 0.2$          |
| $r_t$                               | Step reward returned by `Environment`                              | `+1.0` (new edge), `+0.5` (new pair), `-0.05` (repeat/invalid) |
| $P(t), N, f(x)$                     | GA population at generation $t$, population size, fitness function | $N = 20$ (`pop_size`)                                          |
| $k_{\text{tour}}, p_c, p_m, E$      | Tournament size, crossover rate, mutation rate, elite count        | $k_{\text{tour}} = 3, p_c = 0.8, p_m = 0.2, E = 2$             |

#### 2.5. Problem Formulation and Bridge to Proposed Methodology

- **Problem Formulation:** Given a deterministic FSM/Mealy simulation environment $M$ accessed as a black box via `reset()`, `get_valid_actions(s)`, and `step(a)`, with a per-episode horizon $K = 20$ and a fixed total interaction budget $B = 3,000$ `step()` calls, the objective is to automatically construct a test suite $T = \{w_1, \dots, w_m\}$ that maximizes structural coverage (particularly $\text{TC}$ and $\text{TPC}$) and fault-detection effectiveness ($\text{MS}$) with fast convergence and low variance across independent runs.

- **Bridge to Proposed Methodology:** On real-world protocol FSMs featuring deep branches and reset or connection-closing traps, standalone strategies exhibit complementary weaknesses: _Random Walk_ suffers exponential decay in probability along deep paths; standalone _Q-Learning_ converges slowly or becomes trapped exploiting local loops once exploration rewards deplete; and pure _GA_ lacks guidance during random population initialization and undirected mutation. To overcome these limitations, Section 3 introduces **Q-GA**, a hybrid framework combining Q-Learning and GA, alongside two ablation variants—**Q-GA-Seed** (Q-table-guided population seeding) and **Q-GA-Mut** (Q-table-guided mutation and dynamic repair).

---

## Checklist nguồn trích dẫn cần bổ sung vào `paper/references.bib`

- **Đã có sẵn trong `paper/references.bib`:** `lee1996principles`, `rechtberger2022overview`, `hierons2025complete`, `watkins1992qlearning`, `papadakis2019mutation`.
- **Đã kiểm chứng (cần thêm entry BibTeX vào `paper/references.bib` khi hoàn thiện bản thảo):**
  1. George H. Mealy (1955), _"A Method for Synthesizing Sequential Circuits,"_ _The Bell System Technical Journal_, vol. 34, no. 5, pp. 1045–1079, DOI: `10.1002/j.1538-7305.1955.tb03788.x`.
  2. Richard S. Sutton & Andrew G. Barto (2018), _"Reinforcement Learning: An Introduction,"_ 2nd ed., The MIT Press, ISBN: `978-0262039246`.
  3. John H. Holland (1975), _"Adaptation in Natural and Artificial Systems"_ và David E. Goldberg (1989), _"Genetic Algorithms in Search, Optimization, and Machine Learning"_ _(cần tự tra bổ sung `publisher/isbn`)_.
- **Chưa có nguồn riêng (tự tìm thêm nếu muốn trích dẫn cụ thể):** nguồn gốc cho _Tournament Selection_ và kỹ thuật _Dynamic Repair_ trên FSM.
