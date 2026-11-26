# Bảng thuật ngữ chung (Glossary)

Mỗi thuật ngữ được thống nhất cách gọi tiếng Anh, tiếng Việt và giải thích ngắn gọn để dùng nhất quán trong toàn bộ mã nguồn và bài báo.

## 1. Hệ thống, Kiểm thử & Độ bao phủ (N1)

| Thuật ngữ (Tiếng Anh) | Thuật ngữ (Tiếng Việt) | Giải thích ngắn gọn của nhóm | Người phụ trách |
|-----------------------|------------------------|------------------------------|-----------------|
| Finite State Machine (FSM) | Máy trạng thái hữu hạn | Mô hình gồm tập trạng thái (states) và các chuyển tiếp (transitions) kích hoạt bởi sự kiện (events). | N1 |
| Deterministic FSM | Máy trạng thái xác định | Tại mỗi cặp `(state, event)` hợp lệ chỉ dẫn đến tối đa 1 trạng thái đích `to` duy nhất, không kèm điều kiện phụ (guard). | N1 |
| State Coverage | Độ bao phủ trạng thái | Tỷ lệ phần trăm các trạng thái trong mô hình đã được ghé thăm ít nhất một lần. | N1 |
| Transition Coverage | Độ bao phủ chuyển trạng thái | Tỷ lệ phần trăm các chuyển tiếp (`from --event--> to`) trong mô hình đã được thực thi ít nhất một lần. | N1 |
| Transition-Pair Coverage | Độ bao phủ cặp chuyển tiếp | Tỷ lệ phần trăm các cặp 2 chuyển tiếp liên tiếp nhau đã được thực thi, dùng để đo khả năng đi theo chuỗi sâu. | N1 |
| Test Case / Test Suite | Ca kiểm thử / Bộ kiểm thử | Một test case là chuỗi các sự kiện tối đa $K = 20$ bước từ `initial`; test suite là tập hợp các test case do `Environment` thu thập. | N1, N4 |

## 2. Thuật toán tìm đường & Lai ghép Q-GA (N2, N3)

| Thuật ngữ (Tiếng Anh) | Thuật ngữ (Tiếng Việt) | Giải thích ngắn gọn của nhóm | Người phụ trách |
|-----------------------|------------------------|------------------------------|-----------------|
| Baseline | Mốc chuẩn so sánh | Phương pháp tham chiếu dùng làm mốc cơ sở để đánh giá hiệu quả của thuật toán đề xuất; trong nghiên cứu này, Random Walk và Pure GA là hai baseline so sánh với `Q-GA`. | N3 |
| Random Walk (Baseline) | Đi bộ ngẫu nhiên (Mốc cơ sở) | Thuật toán sinh kiểm thử bằng cách tại mỗi trạng thái chọn ngẫu nhiên đồng đều một hành động hợp lệ từ `get_valid_actions(state)` và thực thi liên tiếp để khám phá FSM. | N3 |
| Q-Learning | Học tăng cường Q-Learning | Thuật toán học bảng giá trị $Q(s, a)$ thông qua tương tác với `Environment` và tín hiệu thưởng/phạt (`+1.0`, `+0.5`, `-0.05`). | N2 |
| Agent | Tác tử | Thực thể thuật toán (trong Q-Learning) quan sát trạng thái $s$, lựa chọn hành động $a$ và học từ phần thưởng $r$ do `Environment` trả về. | N2 |
| Reward | Phần thưởng | Tín hiệu phản hồi vô hướng từ `Environment` sau mỗi bước `step()`: `+1.0` cho transition mới, `+0.5` cho transition-pair mới, `-0.05` khi lặp lại hoặc hành động không hợp lệ. | N2 |
| Q-Table | Bảng giá trị $Q(s, a)$ | Bảng lưu ước lượng tổng phần thưởng kỳ vọng khi chọn sự kiện $a$ tại trạng thái $s$ (dạng `dict[(state, action), float]`), làm cầu nối sang Pha 2 của `Q-GA`. | N2 |
| Optimistic Initialization (Optimistic Initial Values) | Khởi tạo giá trị đầu lạc quan | Kỹ thuật gán giá trị mặc định ban đầu $Q_0(s, a) = q_{\text{init}} = 2.0$ cao hơn phần thưởng tức thời tối đa (`+1.0`) cho mọi cặp `(state, action)` chưa thăm (Sutton & Barto, 2018), giúp loại bỏ bẫy giá trị Q dương cũ và thúc đẩy tác tử ưu tiên khám phá các chuyển tiếp mới. | N2, N3 |
| Bellman Update & Hyperparameters ($\alpha, \gamma$) | Cập nhật Bellman & Siêu tham số ($\alpha, \gamma$) | Quy tắc cập nhật $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$, với $\alpha$ là tốc độ học (*learning rate*, mặc định `0.5`) và $\gamma$ là hệ số chiết khấu (*discount factor*, mặc định `0.9`). | N2 |
| Markov Decision Process (MDP) | Quá trình quyết định Markov | Mô hình toán học $(S, A, P, R, \gamma)$ cho bài toán ra quyết định tuần tự; do phần thưởng khám phá phụ thuộc lịch sử nhánh đã thăm, bài toán kiểm thử FSM sử dụng dạng xấp xỉ thực dụng trên trạng thái FSM. | N2 |
| $\epsilon$-greedy | Chiến lược tham lam $\epsilon$ | Với xác suất $\epsilon$ (mặc định `0.2`) tác tử chọn ngẫu nhiên để khám phá nhánh mới (*exploration*), còn lại chọn hành động có $Q$ cao nhất (*exploitation*, phá hòa ngẫu nhiên). | N2 |
| Pure Genetic Algorithm (Pure GA) | Thuật toán di truyền thuần túy | Thuật toán tiến hóa trên quần thể các ca kiểm thử hoàn toàn dựa trên chọn lọc, lai ghép và đột biến ngẫu nhiên, không sử dụng Q-Learning hay bảng $Q(s, a)$ để định hướng. | N3 |
| Genetic Algorithm (GA) | Thuật toán di truyền | Thuật toán tìm kiếm tối ưu dựa trên tiến hóa quần thể các chuỗi hành động kiểm thử qua 5 cơ chế: Tournament Selection, Single-point Crossover, Mutation, Elitism và Fitness Evaluation. | N3 |
| Individual / Chromosome | Cá thể / Nhiễm sắc thể | Biểu diễn một test case đã thực thi hợp lệ gồm chuỗi sự kiện `actions` (độ dài $\le K = 20$), vết trạng thái `states` (`states[i]` là trạng thái trước `actions[i]`) và điểm `fitness`; chuỗi ứng viên trước khi đánh giá có thể được Dynamic Repair điều chỉnh. | N3 |
| Fitness Function | Hàm thích nghi | Hàm chấm điểm cá thể GA theo công thức $\text{Fitness} = \text{ep\_reward} + 0.2 \times |\text{unique\_transitions}| + 0.5 \times \text{new\_discoveries}$, kết hợp tổng thưởng episode, số cạnh phân biệt đi qua và số lần mở transition/pair mới. | N3 |
| Dynamic Repair on FSM | Sửa lỗi động trên máy trạng thái | Cơ chế trong rollout cá thể GA: giữ nguyên hành động ứng viên nếu hợp lệ tại trạng thái hiện tại, hoặc chọn lại hành động từ `get_valid_actions(state)` nếu gen bị lệch sau Crossover/Mutation hay khi chuỗi ứng viên ngắn hơn $K$, đảm bảo không thực thi hành động lỗi trên FSM gốc. | N3 |
| Q-Guided Genetic Algorithm (`Q-GA`) | Thuật toán di truyền định hướng bởi Q-Learning | Thuật toán lai ghép 2 pha: Pha 1 (`Q-Seeding`, mặc định `seeding_ratio = 0.2` ngân sách khả dụng) chạy Q-Learning ($\epsilon$-greedy) thu `q_table` và các episode khởi tạo (tái dựng qua `env.transition_map` không tốn `step()`, sinh bù ở Pha 2 nếu chưa đủ `pop_size`); Pha 2 dùng ngân sách còn lại chạy GA với Q-Guided Mutation. | N2, N3 |
| Population Seeding (`Q-Seeding`) | Khởi tạo quần thể bằng Q-Learning | Giai đoạn Pha 1 dùng Q-Learning tương tác với `Environment` để cập nhật `q_table` và chọn tối đa `pop_size` chuỗi hành động tốt nhất làm quần thể đầu cho GA, xếp hạng giảm dần theo `(num_unique_transitions, ep_reward, len(actions))`. | N2, N3 |
| Q-Guided Mutation | Đột biến có định hướng bảng Q | Cơ chế ở Pha 2 tra cứu $Q(s, a)$ trong tập hành động hợp lệ: bước Mutation chọn tham lam (*greedy*) theo `max_q` (phá hòa ngẫu nhiên); bước Dynamic Repair chọn ngẫu nhiên với xác suất `0.2` và chọn theo `max_q` với xác suất `0.8`. | N2, N3 |
| Surrogate Q-table | Bảng Q đại diện (ước lượng hậu nghiệm) | Bảng $Q$ dự phòng được dựng tĩnh trên `env.transition_map` từ `test_suite` khi hàm Q-Learning ngoài chỉ trả về `list[list[str]]`; chỉ dùng để bảo toàn ngân sách đã chạy và không đồng nhất với `q_table` được huấn luyện trực tiếp qua từng bước khám phá của Pha 1. | N2, N3 |
| Ablation Study | Nghiên cứu cắt bỏ thành phần | Thí nghiệm RQ3 so sánh 3 cấu hình: `Q-GA Full` (có `Q-Seeding`, có `Q-Guided Mutation` và Online Q-update ở Pha 2), `Q-GA-Seed` (có `Q-Seeding`, Pha 2 truyền `q_table=None` nên không dùng Q-Guided Mutation hay Online Q-update), và `Q-GA-Mut` (bỏ Pha 1, khởi tạo `q_table={}` học trực tuyến và dùng Q-Guided Mutation ở Pha 2). | N3, N4 |

## 3. Hệ thống thử nghiệm, Mutation Testing & Thống kê (N4)

| Thuật ngữ (Tiếng Anh) | Thuật ngữ (Tiếng Việt) | Giải thích ngắn gọn của nhóm | Người phụ trách |
|-----------------------|------------------------|------------------------------|-----------------|
| System Under Test (SUT) | Hệ thống được kiểm thử | Module thực thi mô hình FSM từ JSON trên từng test case để xuất vết đầu ra (`trace` theo nhãn `"output"` Mealy của chuyển tiếp, fallback về trạng thái đích nếu không có `"output"`), giữ nguyên trạng thái và ghi `"INVALID"` nếu sự kiện không hợp lệ. | N4 |
| Mutant | Bản đột biến (nhân bản có lỗi) | Bản sao của mô hình FSM gốc đã bị cố ý cài một lỗi nhỏ thông qua một toán tử đột biến. | N4 |
| Mutation Operator | Toán tử đột biến | Quy tắc tạo mutant trên FSM: đổi đích (`change_target`), xóa transition (`delete_transition`), đổi sự kiện (`change_event`), thêm transition (`add_transition`). | N4 |
| Equivalent Mutant | Mutant tương đương | Mutant bị sửa cấu trúc nhưng hành vi đầu ra giống hệt máy gốc trên mọi chuỗi sự kiện hợp lệ (không test nào giết được), cần loại khỏi mẫu số. | N4 |
| Kill a Mutant | Giết mutant | Bộ kiểm thử giết được mutant nếu có ít nhất 1 test case cho `trace` trên mutant khác với `trace` trên máy gốc. | N4 |
| Mutation Score | Điểm đột biến | Tỷ lệ phần trăm số mutant bị giết trên tổng số mutant hợp lệ (đã loại equivalent mutant). | N4 |
| Step Budget (`B`) | Ngân sách bước chạy | Tổng số lần gọi `env.step()` tối đa cấp cho mỗi lần chạy (chốt $B = 3.000$ bước) để so sánh công bằng giữa các thuật toán. | N3, N4 |
| Random Seed | Hạt giống ngẫu nhiên | Số nguyên (`1` đến `30`) cố định bộ sinh ngẫu nhiên giúp lặp lại thí nghiệm 30 lần độc lập để phân tích thống kê. | N4 |
| Mann-Whitney U Test & Vargha-Delaney $\hat{A}_{12}$ | Kiểm định Mann-Whitney U & Kích thước hiệu ứng $\hat{A}_{12}$ | Kiểm định phi tham số hai phía ($\alpha = 0.05$) trên 30 seeds để xác định sự khác biệt có ý nghĩa thống kê, kết hợp $\hat{A}_{12} = U_1 / (n_1 n_2)$ đo xác suất một thuật toán vượt trội thuật toán đối chứng. | N4 |
