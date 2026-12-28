# Giao thức Đánh giá Lỗi Đột biến và Kiểm định Thống kê (N4 — v2)

> **Mục đích:** Bản chuẩn bị cho Tiểu mục **Evaluation Protocol** (thuộc *Section V. Experimental Setup*, v2) và khung phân tích của bài báo, đồng bộ hoàn toàn với [src/sut.py](../src/sut.py), [src/mutation.py](../src/mutation.py), [src/run.py](../src/run.py), [analysis/analyze_results.py](../analysis/analyze_results.py) và bộ dữ liệu đã khóa **Data Freeze v2** (`1,680` runs, `seeds 101–130`).

---

## Phần I: Bản Tiếng Việt

### 1. Hệ thống thử nghiệm (SUT) và Oracle đầu ra Mealy
Để đánh giá khả năng phát hiện lỗi thực tế của các bộ kiểm thử sinh ra từ `Environment`, mỗi bộ kiểm thử $T = \{w_1, \dots, w_m\}$ được thực thi độc lập trên hệ thống thử nghiệm (SUT) của mô hình gốc $M$ và từng bản đột biến $M'$ (*mutant*).
- **Oracle đầu ra Mealy:** Tại mỗi bước kích hoạt cặp $(s_t, a_t)$, nếu chuyển tiếp hợp lệ, SUT ghi nhận ký hiệu đầu ra quan sát được $\lambda(s_t, a_t)$ (hoặc trạng thái đích $\delta(s_t, a_t)$ đối với mô hình không gắn nhãn đầu ra tường minh) vào vết đầu ra (*trace*). Việc so sánh theo đầu ra ngoài thay vì phơi bày trực tiếp trạng thái nội bộ buộc bộ kiểm thử phải nối tiếp các chuỗi phân biệt phía sau mới phát hiện được lỗi chuyển sai đích có cùng đầu ra tức thời.
- **Quy ước `"INVALID"`:** Khi gặp một sự kiện $a_t \notin A(s_t)$ không hợp lệ tại trạng thái hiện tại trên mutant (ví dụ do cạnh bị xóa hoặc đổi sự kiện kích hoạt), SUT giữ nguyên trạng thái $s_t$ và ghi nhận mã đặc biệt `"INVALID"` vào vị trí tương ứng trong trace thay vì ném ngoại lệ, giúp phát hiện mọi sai khác hành vi mà không làm gián đoạn quá trình chấm điểm.

### 2. Năm Toán tử Đột biến FSM, Kiểm định Tương đương, `Deep-MS` và Mutation Score
Từ mô hình gốc $M = (S, s_0, I, O, \delta, \lambda)$, bộ sinh lỗi tự động tạo tập mutant theo **5 toán tử đột biến** trên máy trạng thái \cite{papadakis2019mutation}:
1. **Đổi đích chuyển tiếp (*change_target*):** Đổi trạng thái đích của một chuyển tiếp $(s, a, s')$ sang một trạng thái khác $s'' \in S \setminus \{s'\}$.
2. **Xóa chuyển tiếp (*delete_transition*):** Loại bỏ một chuyển tiếp khỏi bảng chuyển tiếp của $M$.
3. **Đổi sự kiện kích hoạt (*change_event*):** Thay sự kiện $a$ bằng một sự kiện $a' \in I \setminus A(s)$ chưa được định nghĩa tại trạng thái nguồn $s$.
4. **Thêm chuyển tiếp sai (*add_transition*):** Bổ sung một chuyển tiếp dẫn về $s_0$ tại cặp $(s, a)$ vốn chưa được định nghĩa trong $M$ ($a \notin A(s)$).
5. **Đổi nhãn đầu ra Mealy (*change_output*, bổ sung ở v2):** Giữ nguyên trạng thái đích $s'$ nhưng đổi đầu ra $\lambda(s, a)$ sang một nhãn đầu ra khác $o' \in O \setminus \{\lambda(s, a)\}$ (hỗ trợ tham số lấy mẫu xác định theo `seed` qua `max_per_edge` / `max_total` khi cần giới hạn quy mô).

Một ca kiểm thử $w$ **giết** được mutant $M'$ nếu $\text{trace}_M(w) \neq \text{trace}_{M'}(w)$. Để loại bỏ các bản đột biến tương đương hoặc bất khả kích hoạt (*equivalent / unkillable mutants*) \cite{papadakis2019mutation}, nghiên cứu thực hiện kiểm toán bằng thuật toán **BFS trên máy tích $(s, s')$** từ $(s_0, s_0)$ theo các hành động hợp lệ trong tầm sâu $K = 20$ (có tối ưu hóa **single-delta product-BFS** cho mutant chỉ sửa 1 cạnh, chạy `< 1s` trên toàn bộ 9 mô hình kể cả `BitVise2` với 69,498 mutants):
- Trên cả **7 mô hình benchmark chính thức từ Automata Wiki** (đều là máy Mealy đầy đủ đầu vào, $A(s) = I$ nên *change_event* = 0 và *add_transition* = 0), kết quả kiểm toán xác nhận **100% mutant của cả 5 toán tử đều phân biệt được** trong phạm vi $K = 20$ (`0` equivalent mutant, độ sâu phân biệt tối thiểu lớn nhất `6–17` bước).
- Trên các mô hình bộ phận (*partial FSM*) chỉ dùng kiểm thử nội bộ như `login` (1,034 mutant gồm `change_output`, lọc 116 *add_transition*, còn 918 mutant hợp lệ) và `login_mini` (82 mutant, lọc 16 *add_transition*, còn 66 mutant hợp lệ), bộ lọc tự động loại bỏ nhóm *add_transition* bất khả kích hoạt bằng chuỗi đầu vào hợp lệ.

Ngoài **Mutation Score tổng ($\text{MS}$)** tính theo (3):
$$\text{MS}(T) = \frac{|\{M' \in \mathcal{M}_{\text{valid}} \mid \exists w \in T:\ \text{trace}_M(w) \neq \text{trace}_{M'}(w)\}|}{|\mathcal{M}_{\text{valid}}|} \times 100\% \qquad (3)$$
phiên bản v2 báo cáo thêm 3 chỉ số phân tách (tính đồng thời trong 1 lượt duyệt qua `evaluate_suite_mutation_breakdown()`):
- **`ms_structural`:** $\text{MS}$ trên 4 toán tử cấu trúc (*change_target*, *delete_transition*, *change_event*, *add_transition*).
- **`ms_change_output`:** $\text{MS}$ riêng trên toán tử *change_output*.
- **`Deep-MS` (`deep_ms`):** $\text{MS}$ trên tập mutant khó có độ sâu phân biệt tối thiểu `min_depth_to_kill >= 5`, nhằm cô lập năng lực phát hiện lỗi sâu đòi hỏi chuỗi khám phá và hậu tố phân biệt dài.

**TABLE [X]: Đặc trưng cấu trúc và kiểm toán mutant 5 toán tử của 7 hệ thống benchmark Automata Wiki ($K = 20$)**

| Hệ thống benchmark | States ($\|S\|$) | Events ($\|I\|$) | Outputs ($\|O\|$) | Transitions ($\|E\|$) | Pairs | `change_target` | `delete_transition` | `change_output` | Tổng hợp lệ ($\|\mathcal{M}_{\text{valid}}\|$) | Mutant sâu (`depth >= 5`) | Max Min-Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TCP_Windows8_Client` | 13 | 10 | 12 | 130 | 1,300 | 1,560 | 130 | 1,430 | **3,120** | 1,203 | 6 bước |
| `GnuTLS_3.3.8_client_full` | 15 | 12 | 8 | 180 | 2,160 | 2,520 | 180 | 1,260 | **3,960** | 1,578 | 8 bước |
| `ActiveMQ__two_client_will_retain` | 18 | 9 | 21 | 162 | 1,458 | 2,754 | 162 | 3,240 | **6,156** | 2,525 | 10 bước |
| `Dropbear-v2020.81` | 21 | 12 | 14 | 252 | 3,024 | 5,040 | 252 | 3,276 | **8,568** | 6,370 | 11 bước |
| `OpenSSH-8.8p1` | 37 | 12 | 17 | 444 | 5,328 | 15,984 | 444 | 7,104 | **23,532** | 20,148 | 15 bước |
| `TCP_Linux_Server` | 57 | 12 | 9 | 684 | 8,208 | 38,304 | 684 | 5,472 | **44,460** | 40,192 | 17 bước |
| `BitVise2` | 66 | 13 | 16 | 858 | 11,154 | 55,770 | 858 | 12,870 | **69,498** | 61,716 | 17 bước |

*(Cả 7 mô hình đều là máy Mealy đầy đủ đầu vào nên `change_event = 0`, `add_transition = 0`, và `0` equivalent mutant.)*

### 3. Giao thức Thực nghiệm 30 Seeds, Hiệu chỉnh Holm–Bonferroni & Phân tích Tương quan
Tuân thủ hướng dẫn thống kê cho thuật toán ngẫu nhiên của Arcuri và Briand \cite{arcuri2011practical}:
- **Quy mô thực nghiệm:** Thực thi **`1,680` lượt chạy độc lập** (`7` benchmark × `8` cấu hình phân biệt × `n = 30` seeds **`101–130`**, tách biệt hoàn toàn với `seeds 1–5` dùng khi tinh chỉnh tham số cho `Q-GA`, `Q-GA-Adap` và kiểm chứng `ga_tuned` tại `p_m = 1.0`).
- **Ngân sách theo quy mô:** Giữ **`B = 3,000, K = 20`** cho 4 benchmark gốc (`13–21` states) và **`B = 10,000, K = 20`** cho 3 benchmark lớn (`37–66` states); ghi log hội tụ mỗi `50` bước để tính diện tích dưới đường cong chuẩn hóa **`Norm. AUC-TC`** (`0–100%`).
- **Nén bộ kiểm thử hậu xử lý (offline):** Áp dụng `compact_test_suite` (*Greedy Set-Cover*, chi phí `0 env.step()`) sau khi hết ngân sách để đo `compacted_suite_size` và `compacted_ms`.
- **Kiểm định giả thuyết bội:** Dùng **Mann–Whitney U hai phía** ($\alpha_{\text{sig}} = 0.05$) kèm hiệu chỉnh toàn cục **Holm–Bonferroni** trên **`m = 672` phép thử chính** (`7` hệ thống × `12` cặp đối chiếu × `8` chỉ số chính: `TC`, `TPC`, `Norm. AUC-TC`, `MS`, `Deep-MS`, `Suite Size`, `Compacted Suite Size`, `Compacted MS`); tách riêng `m = 168` phép thử phụ cho `ms_change_output` và `steps_to_max_cov`.
- **Kích thước hiệu ứng & chiều thắng:** Kết hợp **Vargha–Delaney $\hat{A}_{12}$**: giá trị **cao hơn** ($\hat{A}_{12} > 0.5$) thắng cho `TC`, `TPC`, `Norm. AUC-TC`, `MS`, `Deep-MS`, `Compacted MS`; giá trị **nhỏ hơn** ($\hat{A}_{12} < 0.5$) thắng cho `Suite Size`, `Compacted Suite Size`, `steps_to_max_cov`. Chỉ kết luận vượt trội khi đồng thời thỏa chiều thắng và $p_{\text{adj}} < 0.05$.
- **Phân tích tương quan MS–TC:** Tính hệ số **Pearson $r$** và **Spearman $\rho$** giữa `final_trans_cov` và từng chỉ số MS (`mutation_score`, `ms_structural`, `ms_change_output`, `deep_ms`, `compacted_ms`) ở cả 2 cấp độ: trung bình nhóm (`n = 56`) và từng lượt chạy đơn lẻ (`n = 1,680`).

---

## Part II: English Version

### 1. System Under Test (SUT) and Mealy Output Oracle
To evaluate the fault-revealing effectiveness of test suites collected from `Environment`, each generated suite $T = \{w_1, \dots, w_m\}$ is replayed independently against the reference model $M$ and each faulty copy (*mutant*) $M'$ via our black-box SUT module.
- **Mealy Output Oracle:** At each step executing $(s_t, a_t)$, if the transition is valid, SUT appends the externally observable output $\lambda(s_t, a_t)$ (falling back to target state $\delta(s_t, a_t)$ for models without explicit output labels) to the execution trace. Comparing external Mealy outputs rather than internal state IDs requires test cases to append distinguishing suffixes to reveal state-transfer faults that produce identical immediate outputs.
- **"INVALID" Convention:** Whenever an event $a_t \notin A(s_t)$ is undefined at the current state (e.g., on mutants created by deleting transitions or changing triggering events), SUT leaves the current state unchanged and records `"INVALID"` in the output trace instead of raising an exception, allowing all behavioral discrepancies to be detected without interrupting evaluation.

### 2. Five FSM Mutation Operators, Equivalence Filtering, `Deep-MS`, and Mutation Score
From the reference model $M = (S, s_0, I, O, \delta, \lambda)$, five FSM mutation operators are applied \cite{papadakis2019mutation}:
1. *change_target*: redirecting a transition $(s, a, s')$ to a different state $s'' \in S \setminus \{s'\}$.
2. *delete_transition*: removing an existing transition from $M$.
3. *change_event*: replacing the triggering event $a$ with an unused event $a' \in I \setminus A(s)$ at source state $s$.
4. *add_transition*: inserting an extra transition back to $s_0$ for an undefined pair $(s, a)$ with $a \notin A(s)$.
5. *change_output* (added in v2): preserving the target state $s'$ while replacing $\lambda(s, a)$ with another label $o' \in O \setminus \{\lambda(s, a)\}$ (supporting optional deterministic seeded sampling via `max_per_edge` / `max_total` for scalability).

A test case $w$ kills mutant $M'$ iff $\text{trace}_M(w) \neq \text{trace}_{M'}(w)$. Following standard mutation testing guidelines \cite{papadakis2019mutation}, we perform an exact breadth-first search (BFS) over the product automaton $(s, s')$ starting from $(s_0, s_0)$ along valid input sequences within length $K = 20$ to exclude equivalent or valid-path unkillable mutants. To scale to large industrial automata, we implement an exact single-delta product-BFS acceleration that skips the shared prefix via precomputed shortest state distances and prunes merged diagonal pairs ($s_1 = s_2$), auditing all nine repository models (including `BitVise2` with 69,498 mutants) in under 1 second with verified parity against general product BFS.

Because all seven Automata Wiki benchmarks are input-complete Mealy machines ($A(s) = I$ at every state, yielding zero *change_event* and *add_transition* mutants), the audit confirms that **100% of generated mutants across all five operators (3,120 to 69,498) are distinguishable within depths 6 to 17** (`0` equivalent mutants). On partial internal FSMs such as `login` (1,034 five-operator mutants), the filter cleanly excludes the 116 *add_transition* mutants that cannot be triggered by valid-action sequences, retaining 918 killable mutants. Table [X] summarizes the structural properties and audited mutant counts across all seven official benchmarks.

**TABLE [X]: Structural Properties and Five-Operator Audited Mutant Counts of the Seven Automata Wiki Benchmarks ($K = 20$)**

| Benchmark System | States ($\|S\|$) | Events ($\|I\|$) | Outputs ($\|O\|$) | Transitions ($\|E\|$) | Pairs | `change_target` | `delete_transition` | `change_output` | Valid Mutants ($\|\mathcal{M}_{\text{valid}}\|$) | Deep (`depth >= 5`) | Max Min-Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TCP_Windows8_Client` | 13 | 10 | 12 | 130 | 1,300 | 1,560 | 130 | 1,430 | **3,120** | 1,203 | 6 |
| `GnuTLS_3.3.8_client_full` | 15 | 12 | 8 | 180 | 2,160 | 2,520 | 180 | 1,260 | **3,960** | 1,578 | 8 |
| `ActiveMQ__two_client_will_retain` | 18 | 9 | 21 | 162 | 1,458 | 2,754 | 162 | 3,240 | **6,156** | 2,525 | 10 |
| `Dropbear-v2020.81` | 21 | 12 | 14 | 252 | 3,024 | 5,040 | 252 | 3,276 | **8,568** | 6,370 | 11 |
| `OpenSSH-8.8p1` | 37 | 12 | 17 | 444 | 5,328 | 15,984 | 444 | 7,104 | **23,532** | 20,148 | 15 |
| `TCP_Linux_Server` | 57 | 12 | 9 | 684 | 8,208 | 38,304 | 684 | 5,472 | **44,460** | 40,192 | 17 |
| `BitVise2` | 66 | 13 | 16 | 858 | 11,154 | 55,770 | 858 | 12,870 | **69,498** | 61,716 | 17 |

*Note: All seven benchmarks are input-complete Mealy machines (`change_event = 0`, `add_transition = 0`, and `0` equivalent mutants filtered).*

The overall Mutation Score ($\text{MS}$) is computed over $\mathcal{M}_{\text{valid}}$ as in (3):
$$\text{MS}(T) = \frac{|\{M' \in \mathcal{M}_{\text{valid}} \mid \exists w \in T:\ \text{trace}_M(w) \neq \text{trace}_{M'}(w)\}|}{|\mathcal{M}_{\text{valid}}|} \times 100\% \qquad (3)$$
where $T$ is the test suite, $w \in T$ is an individual test case, and $\text{trace}_M(w)$ and $\text{trace}_{M'}(w)$ denote the observable Mealy output traces produced on $M$ and $M'$. To sharpen fault-detection diagnostics, `evaluate_suite_mutation_breakdown()` additionally reports:
- **`ms_structural`:** MS restricted to the four structural operators (*change_target*, *delete_transition*, *change_event*, *add_transition*).
- **`ms_change_output`:** MS restricted to *change_output* mutants.
- **`Deep-MS` (`deep_ms`):** MS restricted to hard mutants requiring at least 5 steps to distinguish (`min_depth_to_kill >= 5`), isolating deep state-transfer and multi-step suffix-dependent faults.

### 3. Statistical Evaluation Protocol (30 Seeds, Holm–Bonferroni `m = 672`, and MS–TC Correlations)
Following Arcuri and Briand \cite{arcuri2011practical}, we execute **1,680 independent runs** (`7` benchmarks $\times$ `8` distinct algorithms $\times$ `n = 30` seeds `101–130`, strictly disjoint from tuning seeds `1–5` used to configure `Q-GA`, `Q-GA-Adap`, and validate `Pure GA` at $p_m = 1.0$). The four original benchmarks (13–21 states) run under $B = 3,000$, while the three large benchmarks (37–66 states) run under $B = 10,000$; all models share $K = 20$ and 50-step convergence logging to compute Normalized Area Under the Transition Coverage Curve (`Norm. AUC-TC`, 0–100%). Offline Greedy Set-Cover compaction runs post-hoc at zero `env.step()` cost to report `compacted_suite_size` and `compacted_ms`.

Results are summarized as mean $\pm$ standard deviation alongside 7-panel convergence curves and Mutation Score boxplots. Pairwise differences are evaluated using the two-sided **Mann–Whitney U test** with global **Holm–Bonferroni multiple-testing correction** across all **`m = 672` primary hypothesis tests** (`7` benchmarks $\times$ `12` comparison pairs $\times$ `8` primary metrics: `TC`, `TPC`, `Norm. AUC-TC`, `MS`, `Deep-MS`, `Suite Size`, `Compacted Suite Size`, and `Compacted MS`) at family-wise significance level $\alpha_{\text{sig}} = 0.05$, with auxiliary metrics (`ms_change_output` and `steps_to_max_cov`) adjusted separately (`m = 168`). Each test is paired with the non-parametric **Vargha–Delaney $\hat{A}_{12}$ effect size**: higher values win for `TC`, `TPC`, `Norm. AUC-TC`, `MS`, `Deep-MS`, and `Compacted MS` ($\hat{A}_{12} > 0.5$), whereas lower values win for `Suite Size`, `Compacted Suite Size`, and `steps_to_max_cov` ($\hat{A}_{12} < 0.5$). An algorithm is claimed to outperform another only when it achieves both a superior direction and $p_{\text{adj}} < 0.05$. Finally, we compute Pearson $r$ and Spearman $\rho$ correlations between `final_trans_cov` and each mutation metric both across `(system, algo)` means (`n = 56`) and across individual runs (`n = 1,680`).
