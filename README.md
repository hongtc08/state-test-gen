# AI-Based State Transition Test Generation (`state-test-gen`)

Repository phục vụ thực nghiệm và bài báo nghiên cứu (phiên bản **v2**): **So sánh các phương pháp sinh ca kiểm thử dựa trên máy trạng thái (`Random Walk`, `Pure GA`, `Q-Learning`), các biến thể bóc tách (`Q-GA-Seed`, `Q-GA-Mut`, `Q-GA-NoCross`), thuật toán lai ghép đề xuất `Q-GA` (_Q-Learning Guided Genetic Algorithm_) và phiên bản chuyển pha thích nghi `Q-GA-Adap`**.

---

## 1. Cấu trúc thư mục & Phân công

_(Các nhãn `N1`–`N4` là ký hiệu vai trò của 4 thành viên trong nhóm: `N1` Mô hình & Môi trường, `N2` Q-Learning, `N3` GA & Q-GA, `N4` SUT, Mutation, Runner & Phân tích thống kê.)_

```text
state-test-gen/
├── README.md               # Tổng quan dự án & Hợp đồng code chính thức
├── decisions.md            # Nhật ký quyết định đã chốt của nhóm
├── requirements.txt        # Các thư viện Python cần thiết
├── src/
│   ├── env.py              # [N1] Môi trường máy trạng thái (Environment)
│   ├── algos/
│   │   ├── qlearn.py       # [N2] Thuật toán Q-Learning
│   │   ├── ga.py           # [N3] Thuật toán di truyền (Genetic Algorithm)
│   │   ├── random_walk.py  # [N3] Thuật toán cơ sở (Random Walk baseline)
│   │   └── q_ga.py         # [N2, N3] Thuật toán lai ghép Q-GA & Ablation Study (RQ3)
│   ├── sut.py              # [N4] Hệ thống thử nghiệm (SUT) chạy máy trạng thái & mutant
│   ├── mutation.py         # [N4] Sinh mutant (5 toán tử gồm change_output), fast product-BFS, Deep-MS
│   └── run.py              # [N4] Runner chạy thực nghiệm 30 seeds, preset v2 & nén offline, xuất CSV
├── models/                 # [N1] Các mô hình máy trạng thái JSON (7 benchmark chính thức từ Automata Wiki và các mô hình test nội bộ)
├── raw_dot/                # [N1] File nguồn Graphviz (.dot) tải từ Automata Wiki
├── scripts/                # [N1] Công cụ tiện ích
│   └── dot_to_json.py      # [N1] Chuyển đổi .dot (Mealy/DFA) sang JSON chuẩn
├── results/                # Kết quả v2 chính thức (v2_summary.csv 1.680 runs, v2_convergence.csv, v2_stats_summary.csv, v2_mannwhitney_results.csv, plots_v2/; seeds 101–130), kết quả v1 (720 runs), và dữ liệu tuning (seeds 1–5: tuning_n2_adap.csv, tuning_n3_ga_pm.csv)
├── analysis/               # [N4] Script phân tích thống kê (Mann-Whitney U) và vẽ biểu đồ
│   ├── stats_demo.py       # [N4] Minh họa kiểm định thống kê 30 seeds & Mann-Whitney U
│   └── analyze_results.py  # [N4] Phân tích tổng hợp CSV, Holm-Bonferroni + A12, tương quan MS-TC và biểu đồ IEEE 300 DPI (bố cục 4+3)
├── paper/                  # Bản thảo v2 (paper_final_ieee_v2.md), bản cũ v1 (paper_final_ieee.docx), glossary.md, references.bib
│   ├── evaluation_protocol_n4.md  # [N4] Giao thức đánh giá SUT, Mutation & Thống kê
│   └── drafts/                    # Các bản nháp thành phần rời & template cũ
└── tests/                  # Kiểm thử tự động với pytest / unittest
    ├── test_env.py         # [N1] Kiểm thử Environment & mô hình login.json
    ├── test_qlearn.py      # [N2] Kiểm thử Q-Learning & tích hợp Q-GA
    ├── test_algos_n3.py    # [N3] Kiểm thử Random Walk, GA & Q-GA
    └── test_smoke.py       # [N4] Smoke test SUT & Mutation
```

---

## 2. Cài đặt & Chạy thử

Yêu cầu: **Python 3.9–3.12**

```bash
# Cài đặt thư viện
pip install -r requirements.txt

# Chạy demo SUT, Mutation Testing & Kiểm toán mutant của N4
python src/mutation.py

# Chạy thực nghiệm end-to-end 1 lệnh (ví dụ 6 thuật toán trên login, 3 seeds, budget=300)
python src/run.py --system login --algo all --seeds 1-3 --budget 300

# Chạy toàn bộ 7 benchmark v2 (B=3000 cho 13–21 states, B=10000 cho 37–66 states) x 8 cấu hình (seeds 101-130)
python src/run.py --system official_v2 --algo all_v2 --seeds 101-130 --scale-budget --convergence-csv results/v2_convergence.csv --summary-csv results/v2_summary.csv

# Phân tích CSV v2, chạy Mann-Whitney U (+ Holm-Bonferroni m=672, A12), tương quan MS-TC và xuất 2 biểu đồ 300 DPI vào results/plots_v2/
python analysis/analyze_results.py --convergence-csv results/v2_convergence.csv --summary-csv results/v2_summary.csv --stats-csv results/v2_stats_summary.csv --mannwhitney-csv results/v2_mannwhitney_results.csv --plots-dir results/plots_v2

# Chạy demo thống kê 30 seeds & Mann-Whitney U
python analysis/stats_demo.py

# Chạy kiểm thử tự động
pytest
# Hoặc nếu chưa cài pytest:
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 3. Quy tắc làm việc với Git

1. **Nhánh `main` luôn chạy được**: Không ai push trực tiếp lên `main`.
2. **Nhánh làm việc cá nhân**: Mỗi thành viên tạo nhánh riêng theo tên việc/vai trò:
   - `n1-env` (N1: Mô hình & Môi trường)
   - `n2-qlearn` (N2: Q-Learning & hỗ trợ `Q-GA`)
   - `n3-ga` (N3: GA, Random Walk & `Q-GA`)
   - `n4-sut` (N4: SUT, Mutation, Runner & Đánh giá thống kê)
3. **Pull Request (PR)**: Khi hoàn thành một phần việc, tạo PR vào `main` và nhờ ít nhất 1 thành viên khác xem qua trước khi merge.
4. **Đặt tên commit rõ ràng**: Ví dụ `add random walk baseline`, `implement login state machine json`, `add mutation operators`.
5. **Định nghĩa "Xong" (Definition of Done)**: Code đã merge vào `main`, có test hoặc ví dụ chạy được, và đã ghi nhận vào `README.md` hoặc `decisions.md`.

---

## 4. Hợp đồng Code chung (Chính thức — Đã chốt 14/11)

### 4.1. Định dạng file JSON mô hình (`models/*.json`)

```json
{
  "name": "login_mini",
  "initial": "Start",
  "states": ["Start", "EnterPass", "LoggedIn", "Fail1", "Fail2", "Locked"],
  "transitions": [
    { "from": "Start", "event": "input_user", "to": "EnterPass" },
    { "from": "EnterPass", "event": "pass_ok", "to": "LoggedIn" },
    { "from": "EnterPass", "event": "pass_bad", "to": "Fail1" }
  ]
}
```

- **Quy ước bắt buộc giữa N1 và N4:**
  1. Trường `"states"` phải liệt kê đầy đủ **100%** tập trạng thái của mô hình (để N4 dùng trực tiếp khi sinh mutant bằng toán tử _đổi đích transition_).
  2. Máy trạng thái xác định (_Deterministic FSM_), không điều kiện phụ (_guard_): mỗi cặp `(from, event)` chỉ có tối đa 1 trạng thái đích `to`; mỗi transition có thể kèm trường tùy chọn `"output"` (chuỗi đầu ra Mealy phía sau dấu `/` từ `.dot`).

### 4.2. Giao diện lớp `Environment` (`src/env.py`)

```python
class Environment:
    def __init__(self, json_path: str, budget: int = 3000, max_steps_per_ep: int = 20, log_interval: int = 50): ...
    def reset(self) -> str: ...
    def get_valid_actions(self, state: str | None = None) -> list[str]: ...
    def step(self, action: str) -> tuple[str, float, bool, dict]: ...
    def coverage(self) -> dict[str, float]: ...
    def get_test_suite(self) -> list[list[str]]: ...
    def get_convergence_history(self) -> list[dict[str, float | int]]: ...
```

- **`reset() -> str`**: Đưa máy về `initial`, bắt đầu một lượt chạy (_episode_) mới, trả về tên trạng thái đầu. **Không tiêu tốn ngân sách `step()`**.
- **`get_valid_actions(state: str | None = None) -> list[str]`**: Trả về danh sách `event` hợp lệ đi ra từ `state` (mặc định trạng thái hiện tại). Nếu là trạng thái kết thúc, trả về `[]`.
- **`step(action: str) -> tuple[str, float, bool, dict]`**: Tăng `total_steps += 1`, trả về `(next_state, reward, done, info)`:
  - _Reward_: `+1.0` nếu đi qua một `transition` mới chưa từng thăm; `+0.5` nếu `transition` cũ nhưng tạo thành `transition-pair` mới; `-0.05` nếu lặp lại hoàn toàn đường đã đi.
  - _Done_: `True` khi đạt `max_steps_per_ep` ($K = 20$), rơi vào trạng thái kết thúc (`get_valid_actions() == []`), hoặc đạt ngân sách `budget` ($B = 3.000$).
  - _Info_: `{"is_new_transition": bool, "is_new_pair": bool, "invalid": bool, "total_steps": int, "budget_exhausted": bool}`.
  - _Thu nạp Test Suite_: Bất kỳ episode nào từ `reset()` đến `done=True` mà đóng góp ít nhất 1 transition mới hoặc 1 transition-pair mới đều được `Environment` tự động lưu vào `test_suite`.
- **`coverage() -> dict[str, float]`**: Trả về `{"state_coverage": float, "transition_coverage": float, "transition_pair_coverage": float}` theo thang `0.0`–`100.0`.
- **`get_test_suite() -> list[list[str]]`**: Trả về danh sách các test case đã thu thập.
- **`get_convergence_history() -> list[dict[str, float | int]]`**: Trả về lịch sử hội tụ độ bao phủ được ghi nhận mỗi `log_interval` bước (mặc định `50`) và tại bước chạm `budget`.

### 4.3. Giao diện `SUT` (`src/sut.py`), Quy ước `"INVALID"` & Lọc Equivalent Mutant (`src/mutation.py`)

- `SUT(model_or_path).execute(events: list[str]) -> list[str]`:
  - Khởi tạo từ `initial` (`trace = [initial]`).
  - Với mỗi `event` trong `events`: nếu `(current_state, event)` hợp lệ thì ghi nhận giá trị `"output"` của cạnh vào `trace` (nếu transition không khai báo `"output"` thì fallback về `next_state`) rồi chuyển sang `next_state`; nếu **không hợp lệ** (ví dụ trên mutant bị xóa cạnh hoặc đổi sự kiện), **giữ nguyên `current_state` và ghi `"INVALID"` vào vị trí tương ứng trong `trace`** (không ném exception).
- Kiểm toán & Lọc Equivalent/Unkillable Mutants (`filter_non_equivalent_mutants`, `audit_model_mutants` trong `src/mutation.py`):
  - Dùng BFS trên máy tích `(s_orig, s_mut)` dọc các hành động hợp lệ trong tầm sâu $K = 20$ để loại bỏ mutant tương đương hoặc bất khả kích hoạt trước khi tính `mutation_score`.
  - Trên 4 benchmark Mealy đầy đủ đầu vào (`TCP_Windows8_Client`: `1.690`, `GnuTLS_3.3.8_client_full`: `2.700`, `ActiveMQ__two_client_will_retain`: `2.916`, `Dropbear-v2020.81`: `5.292`), 100% mutant đều phân biệt được (`0` equivalent mutant, độ sâu tối thiểu lớn nhất `6–11` bước); trên mô hình bộ phận `login.json`, bộ lọc loại `116` mutant `add_transition` (giữ `567/683` mutant hợp lệ).

### 4.4. Định dạng 2 file CSV kết quả (`results/`)

1. **`results/convergence.csv`** _(ghi mỗi 50 bước để vẽ đường cong hội tụ)_:
   ```csv
   system,algo,seed,step,state_coverage,transition_coverage,transition_pair_coverage
   ```
2. **`results/summary.csv`** _(ghi 1 dòng tổng hợp sau mỗi seed để tính thống kê & Mann-Whitney U)_:
   ```csv
   system,algo,seed,budget,final_state_cov,final_trans_cov,final_pair_cov,steps_to_max_cov,suite_size,mutation_score,runtime_sec
   ```

### 4.5. Mô hình & Công cụ đã hoàn thành của N1

- **4 mô hình benchmark chính thức từ Automata Wiki** _(các máy Mealy xác định công nghiệp không bị bão hòa ở ngân sách $B = 3.000$ và dùng chung Mealy output oracle)_:

  | File mô hình                                   | Nguồn gốc & Truy vết (_Provenance_)                                                   | Loại FSM       | States | Transitions | Transition-Pairs | Đặc điểm cấu trúc & Lý do chọn                                                              |
  | ---------------------------------------------- | ------------------------------------------------------------------------------------- | -------------- | -----: | ----------: | ---------------: | ------------------------------------------------------------------------------------------- |
  | `models/TCP_Windows8_Client.json`              | Automata Wiki (`raw_dot/TCP_Windows8_Client.dot`, Fiterău-Broştean et al. 2016)       | Complete Mealy |     13 |         130 |            1.300 | Giao thức TCP (Windows 8 Client), `initial="s0"`, độ sâu BFS 4, 4 cạnh reset về `s0`        |
  | `models/GnuTLS_3.3.8_client_full.json`         | Automata Wiki (`raw_dot/GnuTLS_3.3.8_client_full.dot`, de Ruiter & Poll 2015)         | Complete Mealy |     15 |         180 |            2.160 | Giao thức TLS (GnuTLS 3.3.8 Client), `initial="5"`, độ sâu BFS 5, bẫy đóng kết nối (`14`)   |
  | `models/ActiveMQ__two_client_will_retain.json` | Automata Wiki (`raw_dot/ActiveMQ__two_client_will_retain.dot`, Aichernig et al. 2021) | Complete Mealy |     18 |         162 |            1.458 | Giao thức MQTT/ActiveMQ (2 clients), `initial="s0"`, độ sâu BFS 5, 7 cạnh reset về `s0`     |
  | `models/Dropbear-v2020.81.json`                | Automata Wiki (`raw_dot/Dropbear-v2020.81.dot`, Fiterău-Broştean et al. 2023)         | Complete Mealy |     21 |         252 |            3.024 | Giao thức SSH (Dropbear v2020.81), `initial="s0"`, độ sâu BFS 8, nhánh bắt tay/xác thực sâu |
  - **Lý do chọn 4 benchmark trên:** Bốn mô hình đại diện cho bốn giao thức mạng và bảo mật công nghiệp khác nhau (TCP, TLS, MQTT, SSH) ở dải quy mô `13–21` trạng thái và `130–252` chuyển tiếp, có nhánh sâu và các cạnh bẫy quay lui/đóng kết nối giúp phân hóa rõ năng lực khám phá và diệt lỗi của các thuật toán dưới ngân sách $B = 3.000$.

- **Các mô hình phụ trợ dùng cho kiểm thử nội bộ** _(không dùng làm số liệu benchmark chính trong bài báo)_:
  - `models/login_mini.json`: 6 states, 8 transitions, 10 pairs — dùng cho smoke test (`tests/test_smoke.py`, `src/mutation.py`).
  - `models/login.json`: 11 states, 27 transitions, 48 pairs — dùng cho unit test & kiểm thử tích hợp (`tests/test_env.py`, `tests/test_algos_n3.py`).
  - _(Lưu ý: `models/coffeemachine.json` [6s, 24t, 96p] quá dễ ở $B = 3.000$, `models/TCP_Linux_Server.json` [57s, 684t, 8.208p] quá lớn cho ngân sách $B = 3.000$, còn hai mô hình Partial Mealy `models/QGraph_Partial_S64_I5_id83.json` và `models/QGraph_Partial_S128_I4_id48.json` được lưu lại phục vụ unit test phụ trợ trong `tests/test_env.py`, không đưa vào đánh giá chính thức 4 benchmark của bài báo)._

- **`scripts/dot_to_json.py`**: Công cụ CLI chuyển đổi file `.dot` (Mealy Machine / DFA từ Automata Wiki, hỗ trợ cả nhãn chuỗi `"..."`, nhãn bảng HTML `<...>`, nhận diện `initial` qua `__start0` / `[color="red"]` / node đầu tiên hoặc cờ `--initial`) sang JSON chuẩn:

  ```bash
  # Chuyển đổi 1 file cụ thể
  python scripts/dot_to_json.py --input raw_dot/example.dot --output models/example.json --name example

  # Chỉ định trạng thái khởi tạo thủ công nếu cần
  python scripts/dot_to_json.py --input raw_dot/example.dot --initial s0

  # Chuyển đổi hàng loạt toàn bộ raw_dot/*.dot -> models/*.json và in bảng thống kê
  python scripts/dot_to_json.py
  ```

- **`tests/test_env.py`**: Bộ kiểm thử `pytest` gồm 5 kịch bản kiểm tra `coverage()`, cơ chế trả thưởng, giới hạn `budget`, thu thập `get_test_suite()` và tích hợp Random Walk 200 bước trên `models/login.json`.

### 4.6. Giao diện Thuật toán của N3 (`src/algos/random_walk.py`, `ga.py`, `q_ga.py`)

Cả 5 hàm thuật toán của N3 đều nhận đối tượng `env: Environment`, quản lý ngân sách bước chạy dựa trên `env.total_steps` hiện tại (tính `target_budget = env.budget if budget is None else min(env.budget, env.total_steps + budget)`), sử dụng bộ sinh ngẫu nhiên cục bộ `random.Random(seed)` và trả về `list[list[str]]` từ `env.get_test_suite()`:

```python
def run_random_walk(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
) -> list[list[str]]: ...

def run_ga(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    pop_size: int = 12,
    tournament_k: int = 3,
    crossover_rate: float = 0.8,
    mutation_rate: float = 1.0,
    elite_size: int = 2,
    initial_population: list[list[str]] | None = None,
    q_table: dict[Any, Any] | None = None,
    use_q_mutation: bool = False,
    alpha: float = 0.5,
    gamma: float = 0.9,
    q_init: float = 2.0,
) -> list[list[str]]: ...

def run_q_ga(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    use_q_seeding: bool = True,
    use_q_mutation: bool = True,
    seeding_ratio: float = 0.5,
    pop_size: int = 12,
    tournament_k: int = 3,
    crossover_rate: float = 0.8,
    mutation_rate: float = 1.0,
    elite_size: int = 2,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    q_init: float = 2.0,
) -> list[list[str]]: ...

def run_q_ga_seed(env: Environment, budget: int | None = None, seed: int = 1, **kwargs: Any) -> list[list[str]]: ...
def run_q_ga_mut(env: Environment, budget: int | None = None, seed: int = 1, **kwargs: Any) -> list[list[str]]: ...
def run_q_ga_adap(env: Environment, budget: int | None = None, seed: int = 1, **kwargs: Any) -> list[list[str]]: ...
```

- **Các tham số cấu hình chính của `run_ga()` và `run_q_ga()`:**

  | Parameter        | Default | Meaning                                                                    |
  | ---------------- | ------: | -------------------------------------------------------------------------- |
  | `pop_size`       |    `12` | Kích thước quần thể trong mỗi thế hệ GA                                    |
  | `tournament_k`   |     `3` | Số cá thể tham gia đấu loại trong Tournament Selection                     |
  | `crossover_rate` |   `0.8` | Xác suất lai ghép một điểm cắt (Single-point Crossover)                    |
  | `mutation_rate`  |   `1.0` | Xác suất thực hiện đột biến (Mutation) trên mỗi cá thể con                 |
  | `elite_size`     |     `2` | Số cá thể ưu tú nhất được giữ sang thế hệ kế tiếp (Elitism)                |
  | `seeding_ratio`  |   `0.5` | _(Riêng `run_q_ga`)_ Tỷ lệ ngân sách khả dụng dành cho Pha 1 (`Q-Seeding`) |

- **Ví dụ gọi 5 thuật toán (dùng cho N2 và N4 khi tích hợp `src/run.py`):**

  > **Lưu ý:** Mỗi thuật toán phải được khởi chạy trên một đối tượng `Environment` độc lập để không dùng chung `total_steps`, bộ đếm `coverage()` và `test_suite`.

  ```python
  from src.env import Environment
  from src.algos.random_walk import run_random_walk
  from src.algos.ga import run_ga
  from src.algos.q_ga import (
      run_q_ga,
      run_q_ga_seed,
      run_q_ga_mut,
  )

  # 1. Baseline Random Walk
  env_rw = Environment("models/login.json", budget=500)
  suite_rw = run_random_walk(env_rw, budget=500, seed=1)

  # 2. Pure Genetic Algorithm (GA thuần)
  env_ga = Environment("models/login.json", budget=500)
  suite_ga = run_ga(env_ga, budget=500, seed=1)

  # 3. Q-GA Full (Pha 1 Q-Seeding + Pha 2 Q-Guided Mutation)
  env_qga = Environment("models/login.json", budget=500)
  suite_qga = run_q_ga(env_qga, budget=500, seed=1)

  # 4. Ablation Study (RQ3): Q-GA-Seed (chỉ Q-Seeding, Pha 2 truyền q_table=None)
  env_seed = Environment("models/login.json", budget=500)
  suite_seed = run_q_ga_seed(env_seed, budget=500, seed=1)

  # 5. Ablation Study (RQ3): Q-GA-Mut (bỏ Pha 1, khởi tạo q_table={} học trực tuyến)
  env_mut = Environment("models/login.json", budget=500)
  suite_mut = run_q_ga_mut(env_mut, budget=500, seed=1)
  ```

### 4.7. Hợp đồng Giao diện Thuật toán Q-Learning của N2 (`src/algos/qlearn.py`) _(Chốt tích hợp Sprint 1–2)_

Để đảm bảo `src/algos/qlearn.py` (N2) tích hợp trực tiếp với `_try_external_qlearn()` trong `src/algos/q_ga.py` (N3) và `src/run.py` (N4), hàm `run_qlearn()` tuân thủ chữ ký và định dạng trả về sau:

```python
def run_qlearn(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    q_init: float = 2.0,
    return_q_data: bool = True,
) -> tuple[dict[tuple[str, str], float], list[tuple[float, int, list[str]]]] | list[list[str]]: ...
```

- **Khởi tạo lạc quan & Siêu tham số đã chốt:**
  - `q_init = 2.0` (_Optimistic Initial Values_, Sutton & Barto 2018) kết hợp `alpha = 0.5`, `gamma = 0.9`, `epsilon = 0.2` giúp triệt tiêu hiện tượng bẫy giá trị Q dương cũ (_stale positive Q-value_) khi phần thưởng khám phá cạn kiệt (`+1.0` lần đầu, `-0.05` khi lặp).
- **Quản lý ngân sách & tái lập (`seed`):**
  - Tính `target_budget = env.budget if budget is None else min(env.budget, env.total_steps + budget)`.
  - Dùng `random.Random(seed)` cục bộ (không gọi `random.seed()` toàn cục).
  - Không vượt quá `target_budget` và giữ `env.reset()` không tiêu tốn `env.total_steps`.
- **Định dạng trả về:**
  - Mặc định `return_q_data=True` (dùng trực tiếp khi `run_q_ga()` gọi Pha 1 `Q-Seeding` qua `_try_external_qlearn()`): trả về `(q_table, collected_episodes)`:
    - `q_table`: `dict[tuple[str, str], float]` ánh xạ `(state, action) -> q_value`.
    - `collected_episodes`: `list[tuple[float, int, list[str]]]` với mỗi phần tử là `(ep_reward, num_unique_transitions, actions)`.
  - Khi `return_q_data=False` (tiện cho `src/run.py` gọi đồng nhất với `run_random_walk`, `run_ga`, `run_q_ga`): trả về `env.get_test_suite()` (`list[list[str]]`), hoặc dùng trực tiếp wrapper `run_qlearn_suite()`.

- **Ví dụ gọi `run_qlearn` & `run_qlearn_suite` trên mô hình benchmark chính thức:**

  ```python
  from src.env import Environment
  from src.algos.qlearn import run_qlearn, run_qlearn_suite

  # Chạy độc lập trả về test_suite (tương thích src/run.py)
  env_ql = Environment("models/TCP_Windows8_Client.json", budget=3000)
  suite_ql = run_qlearn_suite(env_ql, budget=3000, seed=1)

  # Xuất đầy đủ (q_table, episodes) — được run_q_ga() tự động gọi qua _try_external_qlearn()
  env_p1 = Environment("models/TCP_Windows8_Client.json", budget=600)
  q_table, episodes = run_qlearn(env_p1, budget=600, seed=1, return_q_data=True)
  ```
