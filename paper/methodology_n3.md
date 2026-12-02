# Phương pháp đề xuất: Thuật toán Di truyền, Đột biến định hướng bảng Q và Thiết kế Nghiên cứu Cắt bỏ thành phần

## 1. Biểu diễn cá thể và Khởi tạo quần thể (GA & Chuyển giao Q-Seeding)

Xét máy trạng thái hữu hạn xác định (_Deterministic FSM_) $M = (S, E, \delta, s_0)$, trong đó $S$ là tập hữu hạn các trạng thái, $E$ là tập hữu hạn các sự kiện đầu vào, $\delta: S \times E \rightharpoonup S$ là hàm chuyển trạng thái bộ phận xác định, và $s_0 \in S$ là trạng thái khởi tạo. Tại mỗi trạng thái $s \in S$, tập các hành động (sự kiện) hợp lệ được định nghĩa là $A(s) = \{e \in E \mid (s, e) \in \operatorname{dom}(\delta)\}$. Một trạng thái $s$ thỏa $A(s) = \emptyset$ được gọi là trạng thái kết thúc (_sink/terminal state_).

### Biểu diễn cá thể (Individual Encoding)

Trong không gian tìm kiếm của Thuật toán Di truyền (GA), mỗi **cá thể** (_individual_) biểu diễn một ca kiểm thử hợp lệ dưới dạng bộ ba:
$$x = (\mathbf{a}, \mathbf{s}, F(x))$$
trong đó:

- $\mathbf{a} = (a_0, a_1, \dots, a_{L-1}) \in E^L$ là chuỗi sự kiện có độ dài biến thiên $1 \le L \le K$ (với trần độ dài $K = 20$), thỏa điều kiện hợp lệ tuần tự $a_t \in A(s_t)$ tại mọi bước $0 \le t < L$;
- $\mathbf{s} = (s_0, s_1, \dots, s_{L-1}) \in S^L$ là vết trạng thái tương ứng ngay trước mỗi hành động, thỏa $s_{t+1} = \delta(s_t, a_t)$ với $s_0$ là trạng thái khởi tạo;
- $F(x) \in \mathbb{R}$ là điểm thích nghi (_fitness_) phản ánh chất lượng khám phá và độ đa dạng cấu trúc của cá thể.

Việc lưu đồng thời vết trạng thái $\mathbf{s}$ song song với chuỗi sự kiện $\mathbf{a}$ cho phép định vị tức thời trạng thái hiện hành tại bất kỳ vị trí gen nào khi áp dụng toán tử đột biến có định hướng bảng $Q$.

### Khởi tạo quần thể và Cơ chế chuyển giao Q-Seeding

Quần thể khởi tạo $P_0$ có kích thước $N$ (mặc định $N = 12$) được xây dựng theo hai cơ chế tùy thuộc cấu hình thuật toán:

1. **Khởi tạo ngẫu nhiên (`Pure GA` và `Q-GA-Mut`):** Mỗi cá thể $x \in P_0$ được sinh trực tiếp thông qua tương tác trực tuyến (_rollout_) với môi trường từ chuỗi ứng viên rỗng $\mathbf{a}_{\text{cand}} = ()$ kết hợp cơ chế Sửa lỗi động (Mục 2), tiêu tốn ngân sách bước chạy $B$.
2. **Khởi tạo có định hướng từ Pha 1 (`Q-GA` và `Q-GA-Seed`):** Trong Pha 1 (`Q-Seeding`), thuật toán Q-Learning (Algorithm 1) chạy trong phạm vi ngân sách:
   $$B_1 = \min\!\left(B_{\text{avail}},\, \max\!\left(1,\, \lfloor \rho \cdot B_{\text{avail}} \rfloor\right)\right)$$
   với tỷ lệ mặc định $\rho = 0.5$ (tương ứng $B_1 = 1{,}500$ bước khi $B = 3{,}000$), thu về bảng giá trị $Q: S \times E \to \mathbb{R}$ và tập các lượt chạy đã thu thập (hợp nhất giữa toàn bộ episode của Pha 1 và các ca kiểm thử mới được nạp vào bộ kiểm thử trong Pha 1). Các chuỗi trùng lặp được khử trùng (giữ mức tổng thưởng $R_{\text{ep}}$ cao nhất đã ghi nhận), sau đó xếp hạng giảm dần theo thứ tự từ điển của bộ ba tiêu chí:
   $$\operatorname{rank}(\mathbf{a}) = \left(|U(\mathbf{a})|,\, R_{\text{ep}}(\mathbf{a}),\, |\mathbf{a}|\right)$$
   trong đó $|U(\mathbf{a})|$ là số chuyển tiếp phân biệt hợp lệ mà $\mathbf{a}$ đi qua trên $\delta$, $R_{\text{ep}}(\mathbf{a})$ là tổng phần thưởng tích lũy của lượt chạy, và $|\mathbf{a}|$ là độ dài chuỗi. Tối đa $N$ chuỗi tốt nhất tạo thành tập hạt giống $\mathcal{E}_{\text{seed}}$.

Để bảo toàn toàn bộ ngân sách Pha 2 ($B_2 = B - B_1$) cho quá trình tiến hóa, mỗi chuỗi $\mathbf{a} \in \mathcal{E}_{\text{seed}}$ được tái dựng tĩnh thành cá thể $x \in P_0$ thông qua hàm chuyển $\delta$ mà **không tiêu tốn bất kỳ bước tương tác môi trường nào**, giữ lại tiền tố hợp lệ và gán điểm thích nghi cấu trúc nền $F_{\text{struct}}(x) = 0.2 \cdot |U(x)|$. Trong trường hợp $|\mathcal{E}_{\text{seed}}| < N$, các vị trí còn thiếu trong $P_0$ được sinh bù bằng rollout trực tuyến trong phạm vi ngân sách $B_2$.

---

## 2. Cơ chế Sửa lỗi động (Dynamic Repair)

Trên Deterministic FSM mà tập sự kiện hợp lệ phụ thuộc vào trạng thái hiện tại ($A(s) \subsetneq E$), các toán tử lai ghép một điểm cắt và đột biến thường làm gãy tính hợp lệ của chuỗi: khi sự kiện $a_i$ bị thay đổi, trạng thái kế tiếp $s_{i+1} = \delta(s_i, a_i)$ dịch chuyển sang nhánh khác, dẫn đến phần hậu tố $(a_{i+1}, \dots, a_{L-1})$ không còn thuộc $A(s_{t})$ hoặc sớm kết thúc chuỗi. Nếu thực thi trực tiếp chuỗi gãy trên môi trường, thuật toán sẽ lãng phí ngân sách bước chạy cho các hành động không hợp lệ (bị phạt $-0.05$).

Để giải quyết triệt để vấn đề này, đề xuất kết hợp **truy vết tiền tố hợp lệ tĩnh** trước đột biến và **cơ chế Sửa lỗi động (Dynamic Repair)** trong quá trình đánh giá:

1. **Truy vết tiền tố hợp lệ tĩnh (_Static Prefix Tracing_):** Sau bước lai ghép tạo chuỗi thô $\mathbf{a}_{\text{raw}}$, thuật toán mô phỏng tĩnh trên $\delta$ bắt đầu từ $s_0$ (không tốn bước tương tác) để trích xuất tiền tố hợp lệ dài nhất $\mathbf{a}_{\text{child}}$ cùng vết trạng thái chuẩn $\mathbf{s}_{\text{ref}}$ trước khi đột biến. Khi đột biến thay đổi gen tại vị trí $i$, toàn bộ hậu tố sau $i$ được cắt bỏ tường minh ($\mathbf{a}_{\text{child}} \leftarrow (a_0, \dots, a'_i)$) để nhường quyền tái mở rộng đường đi hợp lệ cho bước rollout.
2. **Sửa lỗi động trực tuyến (_Online Dynamic Repair_):** Khi đánh giá một chuỗi ứng viên $\mathbf{a}_{\text{cand}}$ từ $s_0$ trong tối đa $K$ bước ($t = 0, 1, \dots, K-1$, dừng sớm nếu $A(s_t) = \emptyset$ hoặc chạm trần ngân sách), hành động thực thi $a_t$ tại trạng thái $s_t$ được xác định theo quy tắc:
   $$a_t = \begin{cases} a_{\text{cand}, t}, & \text{nếu } t < |\mathbf{a}_{\text{cand}}| \text{ và } a_{\text{cand}, t} \in A(s_t) \\ \pi_{\text{rep}}(s_t, A(s_t)), & \text{ngược lại} \end{cases}$$
   trong đó chính sách sửa lỗi $\pi_{\text{rep}}$ được định nghĩa như sau:
   - Với `Pure GA` và `Q-GA-Seed` (tắt định hướng bảng $Q$): chọn đồng đều ngẫu nhiên $a_t \sim \mathcal{U}(A(s_t))$.
   - Với `Q-GA` và `Q-GA-Mut` (bật định hướng bảng $Q$): áp dụng chiến lược $\epsilon_{\text{rep}}$-greedy với $\epsilon_{\text{rep}} = 0.2$:
     $$\pi_{\text{rep}}(s_t, A(s_t)) = \begin{cases} \text{chọn } a \sim \mathcal{U}(A(s_t)), & \text{với xác suất } \epsilon_{\text{rep}} = 0.2 \\ \text{chọn } a \sim \mathcal{U}\!\left(\arg\max_{a' \in A(s_t)} Q(s_t, a')\right), & \text{với xác suất } 1 - \epsilon_{\text{rep}} = 0.8 \end{cases}$$

Vì $a_t$ luôn được kiểm tra và hiệu chỉnh _trước_ khi gửi vào môi trường, cơ chế Dynamic Repair **không tiêu tốn thêm bước chạy nào** và đảm bảo 100% hành động thực thi trên FSM gốc đều hợp lệ.

---

## 3. Đánh giá Hàm thích nghi Cấu trúc và Kiểm soát Ngân sách

### Hàm thưởng môi trường và Hàm thích nghi cấu trúc (Structural Fitness)

Tại mỗi bước $t$ của một lượt chạy, việc thực thi hành động $a_t \in A(s_t)$ đưa hệ thống sang $s_{t+1} = \delta(s_t, a_t)$, tạo thành chuyển tiếp $\tau_t = (s_t, a_t, s_{t+1})$ và (với $t \ge 1$) cặp chuyển tiếp liên tiếp $\pi_t = (\tau_{t-1}, \tau_t)$. Gọi $\mathcal{T}_{\text{vis}}$ và $\mathcal{P}_{\text{vis}}$ lần lượt là tập chuyển tiếp và tập cặp chuyển tiếp đã được bao phủ toàn cục tính đến trước bước $t$. Môi trường trả về phần thưởng vô hướng:
$$r_t = \begin{cases} +1.0, & \text{nếu } \tau_t \notin \mathcal{T}_{\text{vis}} \\ +0.5, & \text{nếu } \tau_t \in \mathcal{T}_{\text{vis}} \text{ và } \pi_t \notin \mathcal{P}_{\text{vis}} \\ -0.05, & \text{ngược lại (bước lặp hoặc không hợp lệ)} \end{cases}$$

Với một cá thể $x$ hoàn tất $L$ bước thực thi, gọi $R_{\text{ep}}(x) = \sum_{t=0}^{L-1} r_t$ là tổng phần thưởng lượt chạy, $U(x) = \{\tau_0, \dots, \tau_{L-1}\}$ là tập các chuyển tiếp phân biệt mà cá thể đi qua, và $D(x) = \sum_{t=0}^{L-1} \mathbb{I}\!\left[\tau_t \notin \mathcal{T}_{\text{vis}}^{(t)} \lor \left(t \ge 1 \land \pi_t \notin \mathcal{P}_{\text{vis}}^{(t)}\right)\right]$ là số lần phát hiện mới (chuyển tiếp mới hoặc cặp chuyển tiếp mới) trong lượt chạy đó. Hàm **Structural Fitness** của cá thể $x$ được xác định bởi:
$$F(x) = R_{\text{ep}}(x) + 0.2 \cdot |U(x)| + 0.5 \cdot D(x)$$

Hàm thích nghi này giải quyết bài toán suy giảm tín hiệu thưởng đặc thù của kiểm thử khám phá: ở các thế hệ sau, khi phần lớn nhánh nông đã được bao phủ, nhiều cá thể chỉ nhận thưởng phạt lặp ($-0.05$) trên mỗi bước. Thành phần cấu trúc $0.2 \cdot |U(x)|$ duy trì áp lực chọn lọc ưu tiên các chuỗi đi qua nhiều chuyển tiếp phân biệt thay vì rơi vào vòng lặp cục bộ hay dừng sớm, trong khi thành phần $0.5 \cdot D(x)$ khuếch đại ưu thế cho các cá thể khai phá được chuyển tiếp hoặc cặp chuyển tiếp mới.

### Hiệu chỉnh điểm thích nghi cho cá thể ưu tú (Elite Re-calibration)

Vì phần thưởng khám phá ($+1.0, +0.5$) chỉ được trao ở lần đầu tiên một nhánh được mở, nếu giữ nguyên điểm $F(x)$ lịch sử của cá thể ưu tú (_elite_) từ thế hệ đầu sang các thế hệ sau, những cá thể đi qua nhánh nông ban đầu sẽ vĩnh viễn áp đảo phép chọn lọc. Do đó, khi bảo tồn cá thể ưu tú sang thế hệ kế tiếp mà không đánh giá lại trên môi trường, điểm thích nghi của chúng được hiệu chỉnh về mức cấu trúc nền:
$$F_{\text{struct}}(x) = 0.2 \cdot |U(x)|$$

### Thu nạp Bộ kiểm thử và Kiểm soát trần ngân sách

Mỗi lượt chạy khi kết thúc (do đạt độ dài tối đa $K = 20$, chạm trạng thái kết thúc $A(s_t) = \emptyset$, gọi đặt lại môi trường, hoặc cạn ngân sách) sẽ được tự động nạp vào bộ kiểm thử $\mathcal{TS}$ (có khử trùng lặp) nếu và chỉ nếu lượt chạy đó đóng góp ít nhất một chuyển tiếp mới hoặc cặp chuyển tiếp mới ($D(x) \ge 1$). Toàn bộ các thuật toán đều chịu sự kiểm soát cứng theo bộ đếm bước tương tác toàn cục $\text{total\_steps} \le B$ với $B = 3{,}000$; mọi thao tác đặt lại trạng thái ban đầu và mô phỏng tĩnh trên $\delta$ đều không làm tăng $\text{total\_steps}$, đảm bảo công bằng tuyệt đối khi so sánh.

---

## 4. Các Toán tử Tiến hóa và Đột biến định hướng bảng Q (Q-Guided Mutation)

Tại mỗi thế hệ $g$, quần thể mới $P_{g+1}$ kích thước $N$ được kiến tạo thông qua bốn toán tử tuần tự sau:

1. **Giữ tinh hoa (Elitism):** Chọn $N_e = 2$ cá thể có $F(x)$ cao nhất từ $P_g$, sao chép sang $P_{g+1}$ và hiệu chỉnh điểm thích nghi về $F_{\text{struct}}(x)$ (tốn $0$ bước tương tác).
2. **Chọn lọc đấu loại (Tournament Selection):** Để chọn mỗi cá thể cha/mẹ, lấy mẫu ngẫu nhiên không hoàn lại một tập con $\mathcal{C} \subseteq P_g$ kích thước $k_{\text{tour}} = 3$ và chọn cá thể thắng cuộc $x^* = \arg\max_{x \in \mathcal{C}} F(x)$.
3. **Lai ghép một điểm cắt (Single-point Crossover):** Với xác suất $p_c = 0.8$, khi cả hai cha mẹ $x^{(1)}, x^{(2)}$ có độ dài $|\mathbf{a}^{(1)}|, |\mathbf{a}^{(2)}| \ge 2$, chọn ngẫu nhiên điểm cắt $c \sim \mathcal{U}\{1, \min(|\mathbf{a}^{(1)}|, |\mathbf{a}^{(2)}|) - 1\}$ và tạo chuỗi thô $\mathbf{a}_{\text{raw}} = \left(\mathbf{a}^{(1)}_{0:c} \mathbin{\|} \mathbf{a}^{(2)}_{c:}\right)[0:K]$; ngược lại sao chép $\mathbf{a}_{\text{raw}} = \mathbf{a}^{(1)}$. Chuỗi $\mathbf{a}_{\text{raw}}$ sau đó đi qua bước truy vết tiền tố hợp lệ tĩnh trên $\delta$ để thu $\mathbf{a}_{\text{child}}$ và vết trạng thái $\mathbf{s}_{\text{ref}}$.
5. **Đột biến định hướng điểm biên theo bảng $Q$ (Q-Guided Frontier Mutation) và Cập nhật $Q$ trực tuyến:** Với xác suất $p_m = 1.0$ (khi $|\mathbf{a}_{\text{child}}| > 0$, áp dụng tỷ lệ đột biến cấp cá thể cao theo thông lệ kiểm thử dựa trên tìm kiếm `\cite{turlea2019testing}`), gọi tập hành động thay thế ứng viên tại mỗi vị trí $t$ với trạng thái $s_t = s_{\text{ref}, t}$ là $A'(s_t) = A(s_t) \setminus \{a_{\text{child}, t}\}$ nếu tập này khác rỗng, ngược lại $A'(s_t) = A(s_t)$.
   - Trong `Pure GA` và `Q-GA-Seed`, vị trí đột biến được chọn ngẫu nhiên đều $i \sim \mathcal{U}\{0, |\mathbf{a}_{\text{child}}| - 1\}$ và hành động mới được chọn ngẫu nhiên $a'_i \sim \mathcal{U}(A'(s_i))$.
   - Trong `Q-GA` và `Q-GA-Mut`, thuật toán áp dụng **Q-Guided Frontier Mutation**: duyệt dọc vết trạng thái $\mathbf{s}_{\text{ref}}$ để chọn vị trí đột biến $i$ tại trạng thái biên có tiềm năng bảng $Q$ cao nhất (tức còn cạnh chưa thăm đạt mức trần $q_{\text{init}} = 2.0$, phá hòa ngẫu nhiên):
     $$i \sim \mathcal{U}\!\left(\arg\max_{0 \le t < |\mathbf{a}_{\text{child}}|} \max_{a \in A'(s_t)} Q(s_t, a)\right)$$
     sau đó chọn hành động thay thế **tham lam theo bảng $Q$** (phá hòa ngẫu nhiên):
     $$a'_i \sim \mathcal{U}\!\left(\arg\max_{a \in A'(s_i)} Q(s_i, a)\right)$$
     trong đó mọi cặp $(s, a)$ chưa xuất hiện trong bảng $Q$ mang giá trị khởi tạo lạc quan mặc định $Q(s, a) = q_{\text{init}} = 2.0$ theo kỹ thuật _Optimistic Initial Values_ `\cite{sutton2018reinforcement}`. Sau khi gán $a_{\text{child}, i} \leftarrow a'_i$, phần hậu tố sau $i$ bị cắt bỏ ($\mathbf{a}_{\text{child}} \leftarrow \mathbf{a}_{\text{child}}[0:i+1]$) để cơ chế Dynamic Repair mở rộng tiếp phần đuôi hợp lệ mới khi đánh giá.
   - Song song đó, tại mỗi bước tương tác $(s_t, a_t, r_t, s_{t+1})$ trong quá trình đánh giá cá thể của `Q-GA` và `Q-GA-Mut`, bảng $Q$ tiếp tục được cập nhật trực tuyến (_Online Q-update_) theo phương trình Bellman:
     $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a' \in A(s_{t+1})} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$
     với $\alpha = 0.5$, $\gamma = 0.9$ và quy ước tra cứu mặc định $q_{\text{init}} = 2.0$ (biên $0.0$ khi $A(s_{t+1}) = \emptyset$).

**Trực giác kỹ thuật:** Nhờ cơ chế Khởi tạo lạc quan (_Optimistic Initial Values_ `\cite{sutton2018reinforcement}` với $q_{\text{init}} = 2.0$, $\alpha = 0.5$), các hành động chưa từng thử giữ mức trần cao $2.0$, trong khi các hành động lặp lại và các nhánh bẫy quay lui (_reset trap_) sau khi cạn thưởng một lần nhanh chóng suy giảm xuống dưới mức $2.0$. Khi đột biến chọn tham lam $\arg\max_{a \in A'(s)} Q(s, a)$, quá trình tìm kiếm tự động né tránh các bẫy reset đã biết và ưu tiên rẽ sang nhánh chưa khám phá ở độ sâu lớn, trong khi thành phần $\epsilon_{\text{rep}}$-greedy ($\epsilon_{\text{rep}} = 0.2$) của Dynamic Repair duy trì đa dạng khám phá cho phần hậu tố.

### Algorithm 2: Q-Learning Guided Genetic Algorithm (`Q-GA`)

```text
Algorithm 2: Q-Learning Guided Genetic Algorithm (Q-GA)
--------------------------------------------------------------------------------
Input : Deterministic FSM environment M = (S, E, delta, s0) with step budget B,
        max episode length K, seeding ratio rho, population size N,
        tournament size k_tour, crossover rate p_c, mutation rate p_m,
        elite size N_e, Q-learning hyperparameters (alpha, gamma, epsilon, q_init),
        ablation flags (use_q_seeding, use_q_mutation).
Output: Automatically collected test suite TS.

 1: B_avail <- B - total_steps
 2: if use_q_seeding = True then
 3:     B_1 <- min(B_avail, max(1, floor(rho * B_avail)))
 4:     (Q, E_raw) <- RunPhase1_QLearning(M, B_1, alpha, gamma, epsilon, q_init) // Algorithm 1
 5:     E_seed <- SelectTopRanked(E_raw U NewSuiteCases, N)               // by (|U|, R_ep, |a|)
 6:     P <- { ReconstructStatic(seq, delta) : seq in E_seed }            // 0 env steps
 7: else
 8:     P <- empty list
 9:     Q <- empty table if use_q_mutation = True else None
10: end if
11: if use_q_mutation = False then
12:     Q <- None                                                         // isolate Q-GA-Seed
13: end if
14: while |P| < N and total_steps < B do                                  // fill remaining slots
15:     x <- EvaluateAndRepair(empty_seq, M, Q, use_q_mutation, alpha, gamma)
16:     P <- P U {x}
17: end while
18: while total_steps < B and |P| > 0 do
19:     Sort P in descending order of F(x)
20:     P_next <- { (e.a, e.s, 0.2 * |U(e)|) : e in P[0 : N_e] }          // Elitism (0 steps)
21:     while |P_next| < N and total_steps < B do
22:         p1 <- TournamentSelection(P, k_tour)
23:         p2 <- TournamentSelection(P, k_tour)
24:         if |p1.a| >= 2 and |p2.a| >= 2 and rand() < p_c then
25:             c <- UniformInt(1, min(|p1.a|, |p2.a|) - 1)
26:             a_raw <- (p1.a[0:c] || p2.a[c:])[0:K]
27:         else
28:             a_raw <- Copy(p1.a)
29:         end if
30:         (a_child, s_ref) <- TraceValidPrefix(a_raw, delta)            // 0 env steps
31:         if |a_child| > 0 and rand() < p_m then
32:             if use_q_mutation = True and Q != None then
33:                 i <- UniformChoice(argmax_{0 <= t < |a_child|} max_{a in A'(s_ref[t])} Q(s_ref[t], a))
34:                 s <- s_ref[i]
35:                 A_cand <- (A(s) \ {a_child[i]}) if |A(s)| > 1 else A(s)
36:                 a_new <- UniformChoice(argmax_{a in A_cand} Q(s, a))  // Q-Guided Frontier Mutation
37:             else
38:                 i <- UniformInt(0, |a_child| - 1)
39:                 s <- s_ref[i]
40:                 A_cand <- (A(s) \ {a_child[i]}) if |A(s)| > 1 else A(s)
41:                 a_new <- UniformChoice(A_cand)
42:             end if
43:             a_child <- a_child[0:i] || (a_new)                        // truncate suffix
44:         end if
42:         if total_steps >= B then break
43:         x_child <- EvaluateAndRepair(a_child, M, Q, use_q_mutation, alpha, gamma)
44:         P_next <- P_next U {x_child}
45:     end while
46:     P <- P_next
47: end while
48: return TS
--------------------------------------------------------------------------------
Note: Inside EvaluateAndRepair(a_cand, ...), each step t in [0, K-1] preserves
a_cand[t] if valid at s_t, else applies Dynamic Repair (eps_rep=0.2 greedy on Q
with optimistic default q_init=2.0 if use_q_mutation and Q != None, else uniform
random); updates Q online via Bellman rule whenever Q != None (terminal max_next_q=0.0);
and computes F(x) = R_ep + 0.2|U| + 0.5*D.
```

---

## 5. Thiết kế Nghiên cứu Cắt bỏ thành phần (Ablation Study) cho RQ3

### Mục tiêu nghiên cứu của RQ3 và Hệ quy chiếu 6 cấu hình

Câu hỏi nghiên cứu **RQ3** nhằm định lượng đóng góp độc lập và hiệu ứng cộng hưởng (_synergy_) của hai cơ chế lai hóa cốt lõi trong `Q-GA` là **Q-Seeding** (Pha 1) và **Q-Guided Mutation** kèm cập nhật $Q$ trực tuyến (Pha 2). Để đảm bảo tính chặt chẽ, ba biến thể cắt bỏ thành phần (`Q-GA Full`, `Q-GA-Seed`, `Q-GA-Mut`) được đặt trong cùng hệ quy chiếu 6 cấu hình thực nghiệm với trần ngân sách cố định $B = 3{,}000$ bước tương tác:

| Cấu hình thuật toán | Phân bổ ngân sách ($B = 3{,}000$)             | Pha 1: Q-Seeding | Pha 2: Q-Guided Mutation   | Cập nhật $Q$ trực tuyến (Pha 2) | Vai trò trong RQ1–RQ3                                 |
| ------------------- | --------------------------------------------- | ---------------- | -------------------------- | ------------------------------- | ----------------------------------------------------- |
| **Random Walk**     | 100% Đi bộ ngẫu nhiên ($3{,}000$ bước)        | Không            | Không                      | Không                           | Mốc sàn ngẫu nhiên (RQ1, RQ2)                         |
| **Pure GA**         | 100% GA thuần ($3{,}000$ bước)                | Không            | Không                      | Không                           | Mốc so sánh tiến hóa thuần (RQ1, RQ2, RQ3)            |
| **Q-Learning**      | 100% Q-Learning ($3{,}000$ bước)              | N/A              | N/A                        | N/A (100% RL)                   | Mốc so sánh RL thuần (RQ1, RQ2, RQ3)                  |
| **Q-GA-Seed**       | 50% Pha 1 ($1{,}500$) + 50% Pha 2 ($1{,}500$) | **Có**           | Không                      | Không                           | Biến thể Ablation 1: cô lập `Q-Seeding` (RQ3)         |
| **Q-GA-Mut**        | 0% Pha 1 + 100% Pha 2 ($3{,}000$)             | Không            | **Có** (từ bảng $Q$ rỗng)  | **Có**                          | Biến thể Ablation 2: cô lập `Q-Guided Mutation` (RQ3) |
| **Q-GA Full**       | 50% Pha 1 ($1{,}500$) + 50% Pha 2 ($1{,}500$) | **Có**           | **Có** (từ bảng $Q$ Pha 1) | **Có**                          | Phương pháp đề xuất hoàn chỉnh (RQ1, RQ2, RQ3)        |

### Các giả thuyết kiểm chứng theo cặp

Trên 4 mô hình benchmark chính thức từ Automata Wiki (`TCP_Windows8_Client`, `GnuTLS_3.3.8_client_full`, `ActiveMQ__two_client_will_retain`, `Dropbear-v2020.81`) với 30 hạt giống ngẫu nhiên độc lập (từ $101$ đến $130$, tách rời khỏi dải hiệu chỉnh sơ bộ $1$–$5$ theo `\cite{arcuri2011practical}`) và kiểm định phi tham số Mann–Whitney U ($p < 0.05$), thiết kế RQ3 kiểm chứng 4 cặp giả thuyết sau:

- **$H_1$ (`Q-GA-Seed` vs. `Pure GA`):** Việc gieo hạt quần thể bằng Pha 1 `Q-Seeding` giúp giảm hiện tượng khởi động nguội (_cold-start_), cải thiện tốc độ hội tụ (số bước đạt độ bao phủ tối đa) và độ bao phủ so với GA khởi tạo ngẫu nhiên.
- **$H_2$ (`Q-GA-Mut` vs. `Pure GA`):** Cơ chế `Q-Guided Mutation` kết hợp cập nhật bảng $Q$ trực tuyến ngay trong Pha 2 giúp đột biến và sửa lỗi động né tránh bẫy reset, nâng cao độ bao phủ cặp chuyển tiếp và điểm đột biến ngay cả khi không có Pha 1.
- **$H_3$ (`Q-GA Full` vs. `Q-GA-Seed` và `Q-GA-Mut`):** Kết hợp đồng thời cả hai thành phần tạo ra hiệu ứng cộng hưởng, vượt trội từng biến thể đơn lẻ cả về độ bao phủ cặp chuyển tiếp lẫn điểm đột biến ổn định.
- **$H_4$ (`Q-GA Full` vs. `Q-Learning`):** Pha 2 tiến hóa quần thể giúp phá vỡ trạng thái lặp cục bộ ở giai đoạn sau của Q-Learning thuần khi phần thưởng trở nên thưa thớt.

### Bảng tổng hợp siêu tham số mặc định

| Ký hiệu                                     | Tên tham số / Mô tả                                                          | Giá trị mặc định              | Trạng thái thiết lập                         |
| ------------------------------------------- | ---------------------------------------------------------------------------- | ----------------------------- | -------------------------------------------- |
| $B$                                         | Ngân sách bước tương tác tối đa                                              | $3{,}000$ bước                | Cố định toàn thực nghiệm                     |
| $K$                                         | Độ dài tối đa mỗi ca kiểm thử                                                | $20$ bước/episode             | Cố định toàn thực nghiệm                     |
| $\rho$                                      | Tỷ lệ ngân sách Pha 1 (`Q-Seeding`)                                          | $0.5$ (50% Pha 1 / 50% Pha 2) | Đã chốt Hướng A (lưới 6 cấu hình, seeds 1–5) |
| $N$                                         | Kích thước quần thể GA                                                       | $12$ cá thể                   | Đã chốt Hướng A (lưới 6 cấu hình, seeds 1–5) |
| $k_{\text{tour}}$                           | Kích thước đấu loại (_Tournament Selection_)                                 | $3$ cá thể                    | Đã chốt qua thực nghiệm sơ bộ (5 seeds)      |
| $p_c$                                       | Xác suất lai ghép một điểm cắt                                               | $0.8$                         | Đã chốt qua thực nghiệm sơ bộ (5 seeds)      |
| $p_m$                                       | Xác suất đột biến trên cá thể con                                            | $1.0$                         | Đã chốt Hướng A (lưới 6 cấu hình, seeds 1–5) |
| $N_e$                                       | Số cá thể ưu tú (_Elitism_)                                                  | $2$ cá thể                    | Đã chốt qua thực nghiệm sơ bộ (5 seeds)      |
| $\alpha, \gamma, \epsilon, q_{\text{init}}$ | Tốc độ học, hệ số chiết khấu, tỷ lệ khám phá và khởi tạo lạc quan Q-Learning | $0.5$, $0.9$, $0.2$, $2.0$    | Đã chốt đồng bộ cùng N2                      |
| $\epsilon_{\text{rep}}$                     | Xác suất khám phá trong Sửa lỗi động định hướng bảng $Q$                     | $0.2$                         | Đã chốt qua thực nghiệm sơ bộ (5 seeds)      |
