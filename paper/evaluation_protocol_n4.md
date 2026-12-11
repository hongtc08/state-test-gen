# Giao thức Đánh giá Lỗi Đột biến và Kiểm định Thống kê (N4)

> **Mục đích:** Bản nháp chuẩn bị cho Tiểu mục **Evaluation Protocol** (thuộc Mục *Experimental Setup*) và khung phân tích của bài báo, đồng bộ hoàn toàn với [src/sut.py](../src/sut.py), [src/mutation.py](../src/mutation.py), [src/run.py](../src/run.py) và [analysis/analyze_results.py](../analysis/analyze_results.py).

---

## Phần I: Bản Tiếng Việt

### 1. Hệ thống thử nghiệm (SUT) và Oracle đầu ra Mealy
Để đánh giá khả năng phát hiện lỗi thực tế của các bộ kiểm thử sinh ra từ Environment, mỗi bộ kiểm thử $T = \{w_1, \dots, w_m\}$ được thực thi độc lập trên hệ thống thử nghiệm (SUT) của mô hình gốc $M$ và từng bản đột biến $M'$ (mutant).
- **Oracle đầu ra Mealy:** Tại mỗi bước kích hoạt cặp $(s_t, a_t)$, nếu chuyển tiếp hợp lệ, SUT ghi nhận ký hiệu đầu ra quan sát được $\lambda(s_t, a_t)$ (hoặc trạng thái đích $\delta(s_t, a_t)$ đối với mô hình không gắn nhãn đầu ra tường minh) vào vết đầu ra (trace). Việc so sánh theo đầu ra ngoài thay vì phơi bày trực tiếp trạng thái nội bộ buộc bộ kiểm thử phải nối tiếp các chuỗi phân biệt phía sau mới phát hiện được lỗi chuyển sai đích có cùng đầu ra tức thời.
- **Quy ước "INVALID":** Khi gặp một sự kiện $a_t \notin A(s_t)$ không hợp lệ tại trạng thái hiện tại trên mutant (ví dụ do cạnh bị xóa hoặc đổi sự kiện kích hoạt), SUT giữ nguyên trạng thái $s_t$ và ghi nhận mã đặc biệt "INVALID" vào vị trí tương ứng trong trace thay vì ném ngoại lệ, giúp phát hiện mọi sai khác hành vi mà không làm gián đoạn quá trình chấm điểm.

### 2. Toán tử đột biến FSM, Kiểm định tương đương và Mutation Score
Từ mô hình gốc $M = (S, s_0, I, O, \delta, \lambda)$, bộ sinh lỗi tự động tạo tập mutant theo 4 toán tử đột biến chuẩn trên máy trạng thái \cite{papadakis2019mutation}:
1. **Đổi đích chuyển tiếp (*change_target*):** Đổi trạng thái đích của một chuyển tiếp $(s, a, s')$ sang một trạng thái khác $s'' \in S \setminus \{s'\}$.
2. **Xóa chuyển tiếp (*delete_transition*):** Loại bỏ một chuyển tiếp khỏi bảng chuyển tiếp của $M$.
3. **Đổi sự kiện kích hoạt (*change_event*):** Thay sự kiện $a$ bằng một sự kiện $a' \in I \setminus A(s)$ chưa được định nghĩa tại trạng thái nguồn $s$.
4. **Thêm chuyển tiếp sai (*add_transition*):** Bổ sung một chuyển tiếp dẫn về $s_0$ tại cặp $(s, a)$ vốn chưa được định nghĩa trong $M$ ($a \notin A(s)$).

Một ca kiểm thử $w$ **giết** được mutant $M'$ nếu $\text{trace}_M(w) \neq \text{trace}_{M'}(w)$. Để mẫu số đánh giá không bị sai lệch bởi các bản đột biến bất khả phân biệt (*equivalent / unkillable mutants*) \cite{papadakis2019mutation}, nghiên cứu thực hiện kiểm toán bằng thuật toán duyệt theo chiều rộng (BFS) trên máy tích $(s, s')$ từ $(s_0, s_0)$ theo các hành động hợp lệ trong tầm sâu $K = 20$:
- Trên **4 mô hình benchmark chính thức từ Automata Wiki** (đều là máy Mealy đầy đủ đầu vào, tức $A(s) = I$ tại mọi trạng thái nên *change_event* = 0 và *add_transition* = 0), kết quả kiểm toán xác nhận **100% mutant đều phân biệt được** trong phạm vi $K = 20$ (0 equivalent mutant). Ngược lại, trên các mô hình bộ phận (*partial FSM*) chỉ dùng cho kiểm thử nội bộ như login (683 mutant, lọc 116 *add_transition*, còn 567 mutant hợp lệ) và login_mini (82 mutant, lọc 16 *add_transition*, còn 66 mutant hợp lệ), bộ lọc tự động loại bỏ toàn bộ nhóm *add_transition* bất khả kích hoạt bằng chuỗi đầu vào hợp lệ để bảo toàn *Construct Validity*. Bảng dưới đây tổng hợp đặc trưng cấu trúc và số lượng mutant hợp lệ của 4 hệ thống benchmark chính thức.

**TABLE [X]: Đặc trưng cấu trúc và số lượng mutant hợp lệ của 4 hệ thống benchmark chính thức**

| Hệ thống benchmark | States ($\|S\|$) | Events ($\|I\|$) | Transitions ($\|E\|$) | Pairs ($\|\mathcal{P}_{\text{pair}}\|$) | change_target | delete_transition | change_event | add_transition *(lọc)* | Tổng mutant hợp lệ ($\|\mathcal{M}_{\text{valid}}\|$) | Độ sâu tối thiểu lớn nhất |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TCP_Windows8_Client | 13 | 10 | 130 | 1.300 | 1.560 | 130 | 0 | 0 *(0)* | **1.690** | 6 bước |
| GnuTLS_3.3.8_client_full | 15 | 12 | 180 | 2.160 | 2.520 | 180 | 0 | 0 *(0)* | **2.700** | 8 bước |
| ActiveMQ__two_client_will_retain | 18 | 9 | 162 | 1.458 | 2.754 | 162 | 0 | 0 *(0)* | **2.916** | 10 bước |
| Dropbear-v2020.81 | 21 | 12 | 252 | 3.024 | 5.040 | 252 | 0 | 0 *(0)* | **5.292** | 11 bước |

Điểm đột biến (**Mutation Score**, $\text{MS}$) được tính trên tập mutant hợp lệ $\mathcal{M}_{\text{valid}}$ theo (3):
$$\text{MS}(T) = \frac{|\{M' \in \mathcal{M}_{\text{valid}} \mid \exists w \in T:\ \text{trace}_M(w) \neq \text{trace}_{M'}(w)\}|}{|\mathcal{M}_{\text{valid}}|} \times 100\% \qquad (3)$$
trong đó:
- $T$: bộ kiểm thử thu thập được từ Environment;
- $w \in T$: một ca kiểm thử thuộc $T$;
- $M, M'$: mô hình gốc và một bản đột biến thuộc tập mutant phân biệt được $\mathcal{M}_{\text{valid}}$;
- $\text{trace}_M(w), \text{trace}_{M'}(w)$: chuỗi phản hồi đầu ra Mealy thu được khi thực thi $w$ lần lượt trên SUT của $M$ và $M'$.

### 3. Giao thức Thực nghiệm 30 Seeds & Kiểm định Thống kê
Do các thuật toán tìm kiếm và học tăng cường đều chứa yếu tố ngẫu nhiên, thực nghiệm tuân thủ hướng dẫn thống kê của Arcuri và Briand \cite{arcuri2011practical}:
- Mỗi cặp (hệ thống, thuật toán) được thực thi độc lập $n = 30$ lần với hạt giống ngẫu nhiên seed từ 101 đến 130 (tách biệt hoàn toàn với tập hạt giống 1–5 dùng khi tinh chỉnh siêu tham số), trong cùng ngân sách $B = 3.000$ bước gọi `env.step()`.
- Kết quả được tổng hợp theo trung bình $\pm$ độ lệch chuẩn (mean $\pm$ std) kèm biểu đồ đường hội tụ (Step Budget (steps) vs. Transition Coverage (%) / Transition-Pair Coverage (%)) và biểu đồ hộp (Mutation Score (%)).
- Dùng kiểm định phi tham số **Mann–Whitney U hai phía** ở mức ý nghĩa $\alpha = 0.05$ kết hợp kích thước hiệu ứng **Vargha–Delaney $\hat{A}_{12}$** \cite{arcuri2011practical} cho các cặp so sánh trong **RQ1, RQ2** (Q-GA vs. Random Walk, Pure GA, Q-Learning) và **RQ3** (Q-GA vs. Q-GA-Seed, Q-GA-Mut; Q-GA-Seed vs. Pure GA; Q-GA-Mut vs. Pure GA).
- Chiều tối ưu hóa được áp dụng nhất quán: đối với Transition Coverage, Transition-Pair Coverage và Mutation Score, giá trị **cao hơn** ($\hat{A}_{12} > 0.5$) là tốt hơn; đối với `steps_to_max_cov` (tốc độ đạt đỉnh bao phủ) và `suite_size` (độ tinh gọn bộ test), giá trị **nhỏ hơn** ($\hat{A}_{12} < 0.5$) là tốt hơn. Một thuật toán chỉ được kết luận vượt trội hơn khi vừa đạt chiều tốt hơn vừa có khác biệt có ý nghĩa thống kê ($p < 0.05$).

---

## Part II: English Version

### 1. System Under Test (SUT) and Mealy Output Oracle
To evaluate the fault-revealing effectiveness of test suites collected from Environment, each generated suite $T = \{w_1, \dots, w_m\}$ is replayed independently against the original model $M$ and each faulty copy (*mutant*) $M'$ via our SUT module.
- **Mealy Output Oracle:** At each step executing $(s_t, a_t)$, if the transition is valid, SUT appends the externally observable output $\lambda(s_t, a_t)$ (falling back to target state $\delta(s_t, a_t)$ for models without explicit output labels) to the execution trace. Relying on external Mealy outputs rather than exposing internal states requires test cases to append distinguishing suffixes to reveal state-transfer faults that produce identical immediate outputs.
- **"INVALID" Convention:** Whenever an event $a_t \notin A(s_t)$ is undefined at the current state (e.g., on mutants produced by deleting transitions or changing triggering events), SUT keeps the current state unchanged and records "INVALID" in the output trace instead of raising an exception, allowing all behavioral discrepancies to be detected without interrupting evaluation.

### 2. FSM Mutation Operators, Equivalence Filtering, and Mutation Score
From the reference model $M = (S, s_0, I, O, \delta, \lambda)$, four standard FSM mutation operators are applied \cite{papadakis2019mutation}: (1) *change_target* (redirecting a transition to a different state $s'' \in S \setminus \{s'\}$), (2) *delete_transition* (removing an existing transition), (3) *change_event* (replacing the triggering event with an unused event $a' \in I \setminus A(s)$ at source state $s$), and (4) *add_transition* (inserting an extra transition back to $s_0$ for an undefined pair $(s, a)$).

A test case $w$ kills mutant $M'$ iff $\text{trace}_M(w) \neq \text{trace}_{M'}(w)$. Following standard mutation testing guidelines \cite{papadakis2019mutation}, we perform an exact breadth-first search (BFS) over the product automaton $(s, s')$ starting from $(s_0, s_0)$ along valid input sequences within length $K = 20$ to identify and exclude equivalent or valid-path unkillable mutants. Because all four official Automata Wiki benchmarks (TCP_Windows8_Client, GnuTLS_3.3.8_client_full, ActiveMQ__two_client_will_retain, and Dropbear-v2020.81) are input-complete Mealy machines ($A(s) = I$ at every state, yielding zero *change_event* and *add_transition* mutants), the audit confirms that **100% of generated mutants (1,690, 2,700, 2,916, and 5,292, respectively) are distinguishable within depths 6 to 11** (0 equivalent mutants). For Construct Validity on partial internal FSMs such as login (used solely for internal smoke testing), the filter cleanly removes the 116 *add_transition* mutants that cannot be triggered by valid-action sequences, retaining 567 killable mutants out of 683. Table [X] summarizes the structural properties and valid mutant counts of the four official benchmarks.

**TABLE [X]: Structural Properties and Valid Mutant Counts of the Four Official Automata Wiki Benchmarks**

| System | States ($\|S\|$) | Events ($\|I\|$) | Transitions ($\|E\|$) | Pairs ($\|\mathcal{P}_{\text{pair}}\|$) | change_target | delete_transition | change_event | add_transition *(filtered)* | Valid Mutants ($\|\mathcal{M}_{\text{valid}}\|$) | Max Min-Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TCP_Windows8_Client | 13 | 10 | 130 | 1,300 | 1,560 | 130 | 0 | 0 *(0)* | **1,690** | 6 steps |
| GnuTLS_3.3.8_client_full | 15 | 12 | 180 | 2,160 | 2,520 | 180 | 0 | 0 *(0)* | **2,700** | 8 steps |
| ActiveMQ__two_client_will_retain | 18 | 9 | 162 | 1,458 | 2,754 | 162 | 0 | 0 *(0)* | **2,916** | 10 steps |
| Dropbear-v2020.81 | 21 | 12 | 252 | 3,024 | 5,040 | 252 | 0 | 0 *(0)* | **5,292** | 11 steps |

The Mutation Score ($\text{MS}$) is then computed over the valid non-equivalent mutant set $\mathcal{M}_{\text{valid}}$ as in (3):
$$\text{MS}(T) = \frac{|\{M' \in \mathcal{M}_{\text{valid}} \mid \exists w \in T:\ \text{trace}_M(w) \neq \text{trace}_{M'}(w)\}|}{|\mathcal{M}_{\text{valid}}|} \times 100\% \qquad (3)$$
where $T$ is the generated test suite, $w \in T$ is an individual test case, $M$ and $M'$ denote the original model and a distinguishable mutant in $\mathcal{M}_{\text{valid}}$, and $\text{trace}_M(w)$ and $\text{trace}_{M'}(w)$ denote the observable Mealy output traces produced by SUT on $M$ and $M'$, respectively.

### 3. Statistical Evaluation Protocol (30 Seeds, Mann–Whitney U, and Vargha–Delaney $\hat{A}_{12}$)
To account for stochastic variance in randomized search and reinforcement learning algorithms, experiments follow the statistical guidelines of Arcuri and Briand \cite{arcuri2011practical}. Every (system, algorithm) configuration is executed over $n = 30$ independent random seeds (101–130, strictly disjoint from the hyperparameter-tuning seeds 1–5) under the same fixed budget of $B = 3,000$ `env.step()` calls. Results are reported as mean $\pm$ standard deviation alongside convergence curves and Mutation Score boxplots. Pairwise differences for RQ1–RQ2 (Q-GA against Random Walk, Pure GA, and Q-Learning) and RQ3 (Q-GA against Q-GA-Seed and Q-GA-Mut, plus each variant against Pure GA) are assessed using the two-sided **Mann–Whitney U test** at significance level $\alpha = 0.05$ together with the non-parametric **Vargha–Delaney $\hat{A}_{12}$ effect size**. Higher values indicate better performance for Transition Coverage, Transition-Pair Coverage, and Mutation Score ($\hat{A}_{12} > 0.5$), whereas lower values indicate better efficiency and compactness for `steps_to_max_cov` and `suite_size` ($\hat{A}_{12} < 0.5$). An algorithm is concluded to outperform a baseline only when it achieves both a superior direction and statistical significance ($p < 0.05$).