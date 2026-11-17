"""[N3] Thuật toán cơ sở Random Walk (Baseline) cho sinh kiểm thử máy trạng thái.

Vai trò trong nghiên cứu:
- Random Walk đóng vai trò là mốc chuẩn cơ sở (Baseline) tối thiểu để đánh giá hiệu quả
  của các thuật toán tìm kiếm thông minh hơn (Q-Learning, Genetic Algorithm và Q-GA).
- Ở mỗi bước, thuật toán chọn ngẫu nhiên đồng nhất (uniform random) một sự kiện hợp lệ
  đi ra từ trạng thái hiện tại mà không lưu trữ lịch sử học tập hay định hướng độ thích nghi.

Hạn chế lý thuyết trên máy trạng thái (FSM):
- Suy giảm hiệu năng trên nhánh sâu (deep branches): Xác suất đi trọn một chuỗi k bước
  liên tiếp giảm theo hàm mũ theo độ dài đường đi và bậc ra của đồ thị.
- Dễ sập bẫy trạng thái (sink/reset states): Khi mô hình có nhiều cạnh "hủy" (cancel),
  "hết phiên" (timeout) hoặc "sai mật khẩu" kéo máy trạng thái quay về `initial`,
  Random Walk liên tục bị đẩy ngược về đầu đồ thị trước khi kịp chạm tới các trạng thái sâu.
"""

from __future__ import annotations

import random

try:
    from src.env import Environment
except ImportError:
    from env import Environment


def run_random_walk(
    env: Environment,
    budget: int | None = None,
    seed: int = 1,
) -> list[list[str]]:
    """Chạy thuật toán Random Walk trên môi trường FSM trong phạm vi ngân sách bước chạy.

    Hàm tương tác trực tiếp với `env` thông qua các phương thức chuẩn trong Hợp đồng Code.
    Lưu ý rằng lời gọi `env.reset()` chỉ khởi tạo lại trạng thái về `env.initial` cho một
    lượt chạy (episode) mới và hoàn toàn không tiêu tốn ngân sách `env.total_steps`.
    Mọi lượt chạy mở được ít nhất một transition mới hoặc transition-pair mới đều được
    `Environment` tự động lưu trữ vào `test_suite` nội bộ khi kết thúc episode (`done=True`)
    hoặc khi gọi `reset()` / `get_test_suite()`.

    Args:
        env: Đối tượng môi trường máy trạng thái (`Environment`) cần khám phá.
        budget: Số bước `step()` tối đa cho phép thực hiện trong lần gọi hàm này.
            Nếu là `None`, hàm sử dụng toàn bộ ngân sách còn lại của môi trường (`env.budget`).
        seed: Hạt giống ngẫu nhiên độc lập (phục vụ chạy lặp lại 30 seeds thống kê).

    Returns:
        Danh sách các ca kiểm thử (`list[list[str]]`) thu thập được trong `env.get_test_suite()`.
    """
    if budget is not None and budget <= 0:
        return env.get_test_suite()

    # Khởi tạo bộ sinh số ngẫu nhiên cục bộ độc lập theo seed, tuyệt đối không dùng
    # random.seed() toàn cục để tránh làm nhiễu các thuật toán khác khi chạy 30 seeds.
    rng = random.Random(seed)

    # Xác định mốc tổng số bước mục tiêu không vượt quá trần ngân sách của Environment.
    target_budget = env.budget if budget is None else min(env.budget, env.total_steps + budget)

    # Đưa máy về trạng thái khởi tạo để bắt đầu episode đầu tiên (reset không tốn step).
    state = env.reset()

    while env.total_steps < target_budget:
        valid_actions = env.get_valid_actions(state)

        # Nếu rơi vào trạng thái kết thúc (sink/terminal state) không có cạnh đi ra,
        # gọi reset() để mở episode mới mà không tốn thêm ngân sách step().
        if not valid_actions:
            state = env.reset()
            continue

        # Chọn ngẫu nhiên đồng nhất 1 sự kiện hợp lệ tại trạng thái hiện tại.
        action = rng.choice(valid_actions)
        next_state, _reward, done, info = env.step(action)

        # Dừng ngay nếu đã chạm trần ngân sách bước chạy.
        if info.get("budget_exhausted", False) or env.total_steps >= target_budget:
            break

        # Khi episode kết thúc (đạt độ dài tối đa K=20 bước hoặc chạm sink state),
        # Environment đã tự động xét và lưu episode vào test_suite nếu mở được nhánh mới;
        # ta gọi reset() để bắt đầu episode tiếp theo.
        if done:
            state = env.reset()
        else:
            state = next_state

    return env.get_test_suite()
