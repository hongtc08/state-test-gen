# Hướng dẫn Nâng cấp Bài báo Q-GA (v2) — Phân công & Quy chuẩn cho Nhóm (`N1`–`N4`) và Agent

> **Mục đích tài liệu:** Đây là tài liệu hướng dẫn chính thức (được track trên Git trong `paper/`) để 4 thành viên (`N1`–`N4`) và các AI agent hỗ trợ nắm đúng hiện trạng bản thảo, phạm vi cần nâng cấp sau góp ý chuyên môn (Vấn đề 2), các quy tắc thực nghiệm bắt buộc và lộ trình triển khai.

---

## 1. Bối cảnh & Nguồn sự thật duy nhất (Source of Truth)

- **Bản thảo bài báo hiện tại (baseline v1, 13 trang IEEE 2 cột):**
  - File Word gốc: `paper/paper_final_ieee.docx` (bản cập nhật 25/12/2026).
  - Bản trích xuất Markdown (để agent đọc & đối chiếu nhanh): `paper/paper_current_text.md`.
- **Tóm tắt cấu hình & kết quả baseline v1 đang có trên `main`:**
  - 4 benchmark Automata Wiki (Mealy đầy đủ đầu vào, 13–21 states, 130–252 transitions): `TCP_Windows8_Client`, `GnuTLS_3.3.8_client_full`, `ActiveMQ__two_client_will_retain`, `Dropbear-v2020.81`.
  - Ngân sách cố định: `B = 3,000` bước `env.step()`, độ dài tối đa `K = 20` bước/episode.
  - 6 cấu hình: `random_walk`, `ga` (`Pure GA`), `qlearn`, `q_ga_seed`, `q_ga_mut`, `q_ga` ($\rho = 0.5$, $N = 12$, $p_m = 1.0$, $p_c = 0.8$, $k_{\text{tour}} = 3$, $N_e = 2$, $q_{\text{init}} = 2.0$, $\alpha = 0.5$, $\gamma = 0.9$, $\epsilon = \epsilon_{\text{rep}} = 0.2$).
  - Tổng cộng **720 runs** (`seeds 101–130`), kiểm định Mann–Whitney U hai phía + hiệu chỉnh toàn cục Holm–Bonferroni (`m = 140` phép thử) + Vargha–Delaney $\hat{A}_{12}$.
  - Kiểm toán BFS mutant: `1,690`–`5,292` non-equivalent mutants (0 equivalent; 0 `change_event`, 0 `add_transition`).
- **Tài liệu liên quan khác trong repo:** `README.md`, `decisions.md`, `paper/references.bib`, `paper/glossary.md`, `paper/evaluation_protocol_n4.md`, `results/stats_summary.csv`, `results/mannwhitney_results.csv`.

---

## 2. Mục tiêu Nâng cấp v2 (4 điểm yếu cần khắc phục + Chuẩn nộp hội nghị)

Từ góp ý chuyên môn (Mục 2 — *Weaknesses / Limitations*), phiên bản v2 tập trung xử lý dứt điểm **4 điểm yếu kỹ thuật** và **2 yêu cầu hoàn thiện nộp hội nghị**:

1. **External Validity (Quy mô benchmark):** Hiện chỉ đánh giá 4 FSM quy mô nhỏ–trung bình (13–21 states).
   - *Hướng xử lý v2:* Bổ sung 2–3 mô hình FSM lớn hơn (30–70 states) từ Automata Wiki và (tùy chọn) 1 mô hình Partial Mealy để kiểm chứng độ mở rộng.
   - *Phạm vi giữ nguyên:* **EFSM có guard dữ liệu** và **Non-deterministic FSM** đòi hỏi thiết kế lại toàn bộ `Environment` + `SUT`, nên giữ rõ trong *Future Work*.
2. **Construct Validity (Bộ toán tử mutant):** Trên Mealy input-complete, `change_event` và `add_transition` đều tạo `0` mutant và chưa có `change_output`, dẫn tới tương quan MS–TC rất cao (`r = 0.9966`).
   - *Hướng xử lý v2:* Bổ sung toán tử `change_output` và báo cáo thêm **Deep-Mutant MS** (chỉ xét mutant có độ sâu phân biệt `min_depth >= 5`).
3. **Topological Vulnerability (Đồ thị nông, nhiều cạnh reset):** Trên `ActiveMQ__two_client_will_retain` (BFS depth 5, 7 cạnh reset về `s0`), việc khóa cứng $\rho = 0.5$ và tập trung đột biến biên làm `Q-GA` bị hẹp đa dạng `TPC` và thua các thuật toán đơn pha.
   - *Hướng xử lý v2:* Thiết kế và kiểm chứng cơ chế chuyển pha thích nghi **`Q-GA-Adap`** dựa trên tốc độ khám phá trực tuyến / tỷ lệ reset quan sát được.
4. **Hyperparameter Fairness & Suite Compaction:** Khóa `p_m = 1.0` cho `Pure GA` có thể làm yếu baseline; chưa có ablation tắt hẳn crossover (`p_c = 0.0`); bộ test thu thập chưa nén nên tiệm cận trần `B / K = 150` test cases.
   - *Hướng xử lý v2:* Thêm đối chứng `ga_tuned` (`Pure GA` với `p_m` tinh chỉnh riêng), biến thể `q_ga_nocross` (`p_c = 0.0`), và thuật toán nén hậu xử lý offline **`compact_test_suite`** (Greedy Set-Cover, tốn `0` `env.step()`).
5. **Hoàn thiện chuẩn nộp hội nghị:**
   - Chèn link Replication Package **`https://github.com/hongtc08/state-test-gen`** vào cuối *Section I* hoặc *Section V-A*.
   - Rút gọn bài báo từ 13 trang xuống đúng giới hạn của hội nghị mục tiêu (**6–8 trang** đối với KSE/RIVF/SOICT, hoặc **10 trang nội dung + 2 trang tài liệu tham khảo** đối với hội nghị IEEE quốc tế CORE A/B).

---

## 3. Quy tắc Kỹ thuật & Thực nghiệm Bắt buộc (Dành cho mọi thành viên & Agent)

Mọi agent trước khi sửa code hoặc chạy thực nghiệm **bắt buộc** tuân thủ 5 quy tắc sau:

1. **Tách biệt tuyệt đối tập seed tinh chỉnh và tập seed kiểm định:**
   - Mọi việc tuning siêu tham số, chọn ngưỡng thích nghi, chọn `p_m` cho `ga_tuned`, kiểm tra thử nghiệm → **CHỈ ĐƯỢC DÙNG `seeds 1–5`**.
   - Tập đánh giá chính thức báo cáo trong bài báo → **CHỈ ĐƯỢC DÙNG `seeds 101–130`**. Tuyệt đối không nhìn số liệu `101–130` để chỉnh lại tham số.
2. **Bảo toàn tương thích ngược & bộ test hiện có:**
   - Toàn bộ 25 unit tests hiện có (`pytest -q`) phải tiếp tục pass 100%.
   - Không đổi chữ ký phá vỡ tương thích ngược của các hàm hiện tại: `run_random_walk`, `run_ga`, `run_qlearn`, `run_q_ga`, `run_q_ga_seed`, `run_q_ga_mut`.
3. **Tuân thủ tuyệt đối ngân sách `env.step()`:**
   - `env.total_steps <= budget` trên mọi lượt chạy.
   - Các bước mô phỏng tĩnh (`_reconstruct_from_model`, `TraceStaticPrefix`) và nén hậu xử lý (`compact_test_suite`) **không được gọi `env.step()`** (chi phí tương tác SUT = `0`).
4. **Tái lập (Determinism) theo `seed`:**
   - Chỉ dùng bộ sinh ngẫu nhiên cục bộ `random.Random(seed)`, tuyệt đối không gọi `random.seed()` toàn cục.
5. **Quy trình Git & PR:**
   - Mỗi thành viên làm trên nhánh riêng đúng vai trò (`n1-env`, `n2-qlearn`, `n3-ga`, `n4-sut`), tạo Pull Request vào `main`, không push thẳng lên `main`.
   - Ghi nhận mọi thay đổi thiết kế/tham số chốt vào `decisions.md` và cập nhật `README.md` nếu đổi CLI hoặc thêm mô hình/thuật toán.

---

## 4. Phân công Chi tiết theo Thành viên (`N1`–`N4`)

### 4.1. N1 — Hà Thảo Tiên (`n1-env`): Mở rộng Benchmark (External Validity)

- **Phạm vi file phụ trách:** `raw_dot/`, `models/`, `scripts/dot_to_json.py`, `tests/test_env.py`, mục *Table III*, *Section V-A* và chèn link GitHub trong bài báo.
- **Nhiệm vụ code & dữ liệu:**
  1. Kiểm tra và hoàn thiện mô hình có sẵn `models/TCP_Linux_Server.json` (57 states, 684 transitions) qua `dot_to_json.py` và kiểm chứng bằng `Environment`.
  2. Tải thêm **1–2 mô hình FSM giao thức công nghiệp quy mô lớn (30–70 states)** từ Automata Wiki (ví dụ: OpenSSH, OpenSSL, FreeBSD TCP) và chuyển sang JSON chuẩn trong `models/` (giữ nguyên file `.dot` gốc trong `raw_dot/` để truy vết provenance).
  3. *(Tùy chọn khuyến nghị)* Xác nhận 1 mô hình Partial Mealy có sẵn (ví dụ `models/QGraph_Partial_S64_I5_id83.json`) để thực nghiệm phụ minh họa cả toán tử `change_event` và `add_transition` có số lượng mutant `> 0`.
  4. Thống nhất với N4 hai mức ngân sách theo quy mô:
     - Nhóm 4 benchmark gốc (13–21 states): giữ nguyên **`B = 3,000`**, `K = 20`.
     - Nhóm mô hình lớn (>50 states): bổ sung preset **`B = 10,000`** (cân nhắc `K = 30` hoặc giữ `K = 20` — thống nhất trước với N4 trong `decisions.md`).
  5. Bổ sung unit test cho các mô hình mới trong `tests/test_env.py` (tính hợp lệ JSON, đủ 100% `states`, xác định, có thể chạy `Environment` không lỗi).
- **Nhiệm vụ bài báo:**
  - Cập nhật *Table III* (thông số cấu trúc + provenance) và *Section V-A. Experimental Setup*.
  - Chèn link Replication Package `https://github.com/hongtc08/state-test-gen` vào cuối *Section I* hoặc *Section V-A*.
- **Tiêu chí hoàn thành (Acceptance Criteria):**
  - Mọi file `.dot` mới đều có `.json` tương ứng, load sạch trong `Environment` và `SUT`.
  - `pytest tests/test_env.py` pass 100%.
  - Ghi nhận nguồn gốc (citation/URL Automata Wiki) và lý do chọn từng mô hình mới vào `decisions.md`.

---

### 4.2. N2 — Nguyễn Hoàn Hải (`n2-qlearn`): Chuyển pha Thích nghi `Q-GA-Adap` (Topological Vulnerability)

- **Phạm vi file phụ trách:** `src/algos/qlearn.py`, `src/algos/q_ga.py`, `tests/test_qlearn.py`, mục *Section IV* (adaptive handover), *Section VII-A. Discussion* và đồng bộ *Abstract*.
- **Nhiệm vụ code:**
  1. Thiết kế & cài đặt cơ chế chuyển pha thích nghi **`run_q_ga_adap(...)`** (hoặc tùy chọn `adaptive_handover=True` tương thích ngược trong `run_q_ga`):
     - Theo dõi **tốc độ khám phá cạnh mới** trong Pha 1 theo cửa sổ trượt (ví dụ `window = 200` bước) và/hoặc **tỷ lệ reset về `s0`** quan sát được trực tuyến.
     - Quy tắc đề xuất: chỉ bàn giao sang Pha 2 khi tốc độ khám phá trong cửa sổ trượt tụt xuống dưới ngưỡng `min_discovery_rate` **và** đã đi tối thiểu `min_phase1_ratio` ngân sách (ví dụ `0.2`), hoặc khi chạm trần `max_phase1_ratio` (ví dụ `0.7` hoặc `0.85`).
     - Mục tiêu: trên đồ thị nông nhiều cạnh reset như `ActiveMQ` (nơi Q-Learning vẫn đang mở đều cạnh/pair), giữ Pha 1 lâu hơn hoặc điều tiết đột biến biên ở Pha 2 để tránh hẹp `TPC`; trên đồ thị sâu như `Dropbear`/`GnuTLS`, vẫn bàn giao đúng lúc để giữ hoặc tăng lợi thế.
  2. Export `run_q_ga_adap` trong `src/algos/__init__.py` với cùng chuẩn chữ ký `(env, budget=None, seed=1, **kwargs) -> list[list[str]]` để N4 gọi trực tiếp trong `src/run.py`.
  3. Tinh chỉnh toàn bộ ngưỡng thích nghi **CHỈ trên `seeds 1–5`** (xuất bảng kết quả tuning ra `results/tuning_n2_adap.csv`).
  4. Bổ sung unit test trong `tests/test_qlearn.py`:
     - Không vượt `target_budget` trong mọi kịch bản (cả mô hình nhỏ, sâu và reset-rich).
     - Tái lập giống hệt nhau khi cùng `seed`.
     - Chế độ mặc định của `run_q_ga` không bị thay đổi hành vi khi chưa bật cờ thích nghi.
- **Nhiệm vụ bài báo:**
  - Cập nhật *Section IV* (mô tả quy tắc + pseudocode ngắn gọn cho chuyển pha thích nghi).
  - Cập nhật *Section VII-A. Discussion* (phân tích cơ chế so sánh `Q-GA` cố định $\rho = 0.5$ vs `Q-GA-Adap`, đặc biệt trên `ActiveMQ` và `Dropbear`).
  - Đồng bộ lại *Abstract* sau khi N4 khóa số liệu v2.
- **Tiêu chí hoàn thành (Acceptance Criteria):**
  - `run_q_ga_adap` chạy ổn định trên cả 4 mô hình cũ lẫn mô hình mới của N1, luôn đảm bảo `env.total_steps <= budget`.
  - Có file log tuning `seeds 1–5` rõ ràng chứng minh ngưỡng không chọn dựa trên `seeds 101–130`.
  - `pytest tests/test_qlearn.py` pass 100%.

---

### 4.3. N3 — Trần Phương Ánh Vân (`n3-ga`): Đối chứng Công bằng & Nén Bộ Kiểm thử (Hyperparameter Fairness & Suite Compaction)

- **Phạm vi file phụ trách:** `src/algos/ga.py`, `src/algos/q_ga.py`, `tests/test_algos_n3.py`, mục *Section IV-H/IV-I* và *Section VIII. Conclusion*.
- **Nhiệm vụ code:**
  1. **Đối chứng `ga_tuned` (`Pure GA` với `p_m` tinh chỉnh riêng):**
     - Chạy lưới tinh chỉnh `mutation_rate ∈ {0.1, 0.2, 0.3, 0.5, 0.8, 1.0}` cho `Pure GA` trên **`seeds 1–5`** (lưu log vào `results/tuning_n3_ga_pm.csv`).
     - Chốt mức `p_m` tốt nhất riêng cho `Pure GA` (và tạo wrapper/preset tương thích cho `src/run.py`) để phản bác nghi ngại khóa cứng `p_m = 1.0` gây bất lợi cho baseline `Pure GA`.
  2. **Biến thể ablation `run_q_ga_nocross` (tắt crossover):**
     - Cài đặt `run_q_ga_nocross(env, budget=None, seed=1, **kwargs)` gọi `run_q_ga(..., crossover_rate=0.0)` để tách bạch đóng góp thực sự của single-point crossover so với riêng `Q-Guided Frontier Mutation`.
     - Export trong `src/algos/__init__.py`.
  3. **Hậu xử lý nén bộ kiểm thử offline `compact_test_suite`:**
     - Cài đặt hàm thuần tĩnh (không gọi `env.step()`):
       ```python
       def compact_test_suite(
           model_or_env: dict[str, Any] | Environment,
           test_suite: list[list[str]],
           preserve_pairs: bool = True,
       ) -> list[list[str]]:
           ...
       ```
     - Thuật toán: **Greedy Set-Cover** — mô phỏng tĩnh từng test case trên `transition_map` (0 `env.step()`), tính tập các `transitions` (và `transition_pairs` nếu `preserve_pairs=True`) mà nó phủ được; lặp chọn test case phủ được nhiều phần tử chưa phủ nhất (phá hòa ưu tiên chuỗi ngắn hơn).
  4. Bổ sung unit test trong `tests/test_algos_n3.py`:
     - `compact_test_suite` bảo toàn **100%** tập transitions và transition-pairs đã phủ.
     - `len(compacted) <= len(original)` và chi phí `env.total_steps` không tăng.
     - `run_q_ga_nocross` chạy đúng ngân sách và thực sự không gọi nhánh crossover.
- **Nhiệm vụ bài báo:**
  - Cập nhật *Section IV-H / IV-I* (thêm bảng/mô tả cho `ga_tuned`, `q_ga_nocross` và mục *Post-hoc Greedy Set-Cover Suite Compaction*).
  - Cập nhật *Section VIII. Conclusion* sau khi N4 khóa số liệu v2.
- **Tiêu chí hoàn thành (Acceptance Criteria):**
  - Có file `results/tuning_n3_ga_pm.csv` (`seeds 1–5`) giải thích rõ giá trị `p_m` chọn cho `ga_tuned`.
  - `compact_test_suite` pass test bảo toàn 100% coverage với `0` `env.step()`.
  - `pytest tests/test_algos_n3.py` pass 100%.

---

### 4.4. N4 — Tăng Chấn Hồng (`n4-sut`): Toán tử `change_output`, Deep-Mutant MS, Runner & Thống kê (Construct Validity)

- **Phạm vi file phụ trách:** `src/mutation.py`, `src/run.py`, `analysis/analyze_results.py`, `tests/test_smoke.py`, mục *Section V-C*, *Section VI*, *Section VII-B* và biên tập cắt độ dài bản cuối.
- **Nhiệm vụ code:**
  1. **Thêm toán tử đột biến `mutate_change_output(model, ...)` trong `src/mutation.py`:**
     - Với từng transition có trường `"output"`, đổi `"output"` sang các nhãn output khác thuộc tập $O$ của mô hình (`new_output != orig_output`) trong khi giữ nguyên `to`.
     - Để tránh bùng nổ số lượng mutant trên mô hình lớn (khi $|E| \times (|O|-1)$ quá lớn), hỗ trợ tham số lấy mẫu xác định theo `seed` (ví dụ `max_output_mutants_per_edge` hoặc `max_change_output_mutants`) và ghi rõ số lượng đã sinh/đã lấy mẫu trong `audit_model_mutants()`.
     - Tích hợp vào `generate_all_mutants()` (giữ cờ tùy chọn để không phá vỡ test cũ đang kiểm tra đúng 4 toán tử gốc nếu cần).
  2. **Bổ sung chỉ số `deep_ms` (Deep-Mutant Mutation Score):**
     - Tận dụng `min_depth` đã được BFS tính trong `audit_model_mutants()`.
     - Tính riêng tỷ lệ diệt trên tập mutant khó có `min_depth >= 5` (trả về `None`/`NaN` nếu mô hình không có mutant độ sâu $\ge 5$).
  3. **Mở rộng `src/run.py`:**
     - Đăng ký thêm 3 cấu hình mới vào `--algo`: `ga_tuned`, `q_ga_nocross`, `q_ga_adap` (và hỗ trợ `--algo all_v2`).
     - Hỗ trợ preset ngân sách theo quy mô (ví dụ `--budget 10000` cho mô hình >50 states, giữ mặc định `3000` cho 4 benchmark gốc).
     - Gọi `compact_test_suite` của N3 sau khi hết ngân sách (không ảnh hưởng `env.total_steps` hay `runtime_sec` cốt lõi) và ghi thêm các cột mới vào `summary.csv`:
       - `compacted_suite_size`, `compacted_ms`, `deep_ms`
       - *(Khuyến nghị thêm)* `ms_change_output` (để đánh giá riêng tương quan với TC và tránh trộn lẫn).
  4. **Cập nhật `analysis/analyze_results.py`:**
     - Tính thống kê `mean ± std` cho cả chỉ số cũ lẫn `compacted_suite_size`, `compacted_ms`, `deep_ms`, `ms_change_output`.
     - Tự động cập nhật chính xác tổng số phép thử $m$ trong hiệu chỉnh **Holm–Bonferroni** (khi thêm benchmark/cặp đối chiếu mới) và kiểm chứng lại tương quan Pearson/Spearman giữa MS và TC.
     - Xuất lại biểu đồ 300 DPI vào `results/plots/`.
  5. **Cập nhật `tests/test_smoke.py`:** Thêm unit test cho `mutate_change_output`, lấy mẫu xác định, `deep_ms` và các cột CSV mới.
- **Nhiệm vụ bài báo & biên tập cuối:**
  - Cập nhật *Section V-C* (mô tả toán tử `change_output`, quy tắc lấy mẫu nếu có, định nghĩa `deep_ms`).
  - Cập nhật *Section VI. Results* (bảng số liệu v2, kiểm định Holm–Bonferroni mới, phân tích MS–TC sau khi thêm `change_output`, hiệu quả nén suite).
  - Cập nhật *Section VII-B. Threats to Validity* (bổ sung rõ phần đã khắc phục và phần giữ ở Future Work: EFSM, non-deterministic FSM).
  - **Cắt gọn & dàn trang bản cuối `paper/paper_final_ieee.docx`** về đúng giới hạn trang của hội nghị mục tiêu.
- **Tiêu chí hoàn thành (Acceptance Criteria):**
  - Toàn bộ CLI `src/run.py`, `analysis/analyze_results.py`, `src/mutation.py` chạy end-to-end không lỗi.
  - `pytest -q` pass 100%.
  - Mọi con số trong bài báo khớp 100% với `results/stats_summary.csv` và `results/mannwhitney_results.csv`.

---

## 5. Lộ trình Triển khai 3 Chặng (Ước tính 9 ngày)

| Chặng | Công việc song song | Cổng kiểm soát (Exit Gate) |
| --- | --- | --- |
| **Chặng 1 (Ngày 1–3): Code & Tuning** | - **N1:** chốt 2–3 model mới + JSON + unit test<br>- **N2:** cài `run_q_ga_adap` + tuning ngưỡng trên `seeds 1–5`<br>- **N3:** cài `compact_test_suite`, `run_q_ga_nocross` + tuning `ga_tuned` trên `seeds 1–5`<br>- **N4:** cài `mutate_change_output`, `deep_ms` + mở rộng `run.py` | Merge hết PR vào `main`, `pytest -q` pass 100%, khóa tham số v2 vào `decisions.md` (**Code Freeze v2**) |
| **Chặng 2 (Ngày 4–6): Chạy 30 Seeds** | - Cả nhóm chia máy chạy `src/run.py` trên **`seeds 101–130`** (mỗi người phụ trách 1–2 benchmark, xuất CSV riêng rồi gom)<br>- **N4:** gộp CSV, chạy `analysis/analyze_results.py` | Đủ 100% lượt chạy `seeds 101–130`, có `stats_summary.csv`, `mannwhitney_results.csv` và biểu đồ 300 DPI mới |
| **Chặng 3 (Ngày 7–9): Cập nhật & Cắt bài** | - Từng người cập nhật phần bài báo mình phụ trách theo số liệu mới<br>- **N1:** chèn link GitHub<br>- **N4 + N3:** ghép `paper_final_ieee.docx`, kiểm số chéo 100%, cắt về đúng page limit hội nghị | Bản v2 sạch, đúng page limit, xuất PDF không vỡ cột/hình/bảng |

### 5.2. Phân công & Lệnh chạy chính thức Chặng 2 (`seeds 101–130`, 1.680 runs)

> **Lưu ý về 8 cấu hình thuật toán:** Chạy `random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap` (bỏ `ga_tuned` vì kết quả tuning trên `seeds 1–5` trong `results/tuning_n3_ga_pm.csv` đã xác nhận `GA_TUNED_MUTATION_RATE = 1.0`, trùng đúng giá trị mặc định của `run_ga()` — tránh chạy lặp và không nhân đôi phép thử Holm–Bonferroni `m`).  
> **Lưu ý tên file:** Mọi kết quả v2 lưu vào tiền tố `results/v2_*` riêng để **không ghi đè** dữ liệu v1 (`results/summary.csv`, `results/convergence.csv`).

| Thành viên | Nhánh | Benchmark phụ trách | Ngân sách | Số dòng `summary` / `conv` | Trạng thái |
| --- | --- | --- | :---: | :---: | :---: |
| **N1 — Hà Thảo Tiên** | `n1-env` | `ActiveMQ__two_client_will_retain` + `TCP_Linux_Server` | `3,000` / `10,000` | `240` / `14,400` và `240` / `48,000` | Chờ chạy |
| **N2 — Nguyễn Hoàn Hải** | `n2-qlearn` | `GnuTLS_3.3.8_client_full` + `OpenSSH-8.8p1` | `3,000` / `10,000` | `240` / `14,400` và `240` / `48,000` | Chờ chạy |
| **N3 — Trần Phương Ánh Vân** | `n3-ga` | `TCP_Windows8_Client` + `Dropbear-v2020.81` | `3,000` / `3,000` | `240` / `14,400` và `240` / `14,400` | Chờ chạy |
| **N4 — Tăng Chấn Hồng** | `n4-sut` | `BitVise2` (+ gom 7 cặp CSV chạy `analyze_results.py`) | `10,000` | `240` / `48,000` | **Đã chạy xong** |

**Lệnh chạy copy-paste theo từng thành viên** *(nhớ `git pull origin main` mới nhất trước khi chạy)*:

```bash
# N1 — Hà Thảo Tiên (480 runs)
python src/run.py --system ActiveMQ__two_client_will_retain --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 3000 --summary-csv results/v2_activemq_summary.csv --convergence-csv results/v2_activemq_conv.csv
python src/run.py --system TCP_Linux_Server --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 10000 --summary-csv results/v2_tcp_linux_summary.csv --convergence-csv results/v2_tcp_linux_conv.csv

# N2 — Nguyễn Hoàn Hải (480 runs)
python src/run.py --system GnuTLS_3.3.8_client_full --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 3000 --summary-csv results/v2_gnutls_summary.csv --convergence-csv results/v2_gnutls_conv.csv
python src/run.py --system OpenSSH-8.8p1 --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 10000 --summary-csv results/v2_openssh_summary.csv --convergence-csv results/v2_openssh_conv.csv

# N3 — Trần Phương Ánh Vân (480 runs)
python src/run.py --system TCP_Windows8_Client --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 3000 --summary-csv results/v2_tcp_win8_summary.csv --convergence-csv results/v2_tcp_win8_conv.csv
python src/run.py --system Dropbear-v2020.81 --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 3000 --summary-csv results/v2_dropbear_summary.csv --convergence-csv results/v2_dropbear_conv.csv

# N4 — Tăng Chấn Hồng (240 runs — ĐÃ HOÀN TẤT)
python src/run.py --system BitVise2 --algo random_walk,ga,qlearn,q_ga,q_ga_seed,q_ga_mut,q_ga_nocross,q_ga_adap --seeds 101-130 --budget 10000 --summary-csv results/v2_bitvise2_summary.csv --convergence-csv results/v2_bitvise2_conv.csv
```

**Quy trình nộp CSV Chặng 2:**
1. Pull `main` mới nhất trước khi chạy.
2. Chạy xong, kiểm tra file `*_summary.csv` có đúng **`240` dòng dữ liệu** (`0` ô rỗng/NaN) và file `*_conv.csv` có đúng **`14,400` dòng** (mô hình `B = 3,000`) hoặc **`48,000` dòng** (mô hình `B = 10,000`).
3. Chỉ commit đúng 2 cặp file `results/v2_*_{summary,conv}.csv` của mình trên nhánh riêng rồi mở PR vào `main`.
4. Sau khi đủ 7 cặp CSV trên `main`, N4 gộp thành `results/v2_summary.csv` & `results/v2_convergence.csv` và chạy `analysis/analyze_results.py` để xuất bảng thống kê, Holm–Bonferroni và biểu đồ 300 DPI.

---

## 6. Checklist Nhanh Trước Khi Tạo PR

- [ ] Chỉ chỉnh tham số / ngưỡng trên `seeds 1–5`, không đụng `seeds 101–130`.
- [ ] `pytest -q` pass 100% trên toàn bộ suite (kể cả 25 test cũ).
- [ ] Không sửa ngược lịch sử hoặc phá chữ ký cũ của `Environment`, `SUT`, `run_random_walk`, `run_ga`, `run_qlearn`, `run_q_ga`.
- [ ] Không để file tạm, đường dẫn tuyệt đối cá nhân (`C:\Users\...`) hay thư mục `docs/` lọt vào commit.
- [ ] Cập nhật `decisions.md` nếu chốt thêm mô hình, ngân sách hoặc siêu tham số mới.
