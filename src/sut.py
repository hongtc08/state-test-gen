"""[N4] Hệ thống thử nghiệm (System Under Test - SUT).

Đọc mô hình Deterministic FSM từ dict hoặc file JSON và thực thi chuỗi sự kiện
(test case) để trả về chuỗi quan sát được (trace).

Oracle đầu ra (Mealy Output Oracle):
- Nếu mô hình có trường `"output"` trên các transition (như các mô hình Mealy từ
  Automata Wiki hoặc `login.json`), `trace` ghi lại chuỗi `"output"` quan sát được
  từ bên ngoài thay vì phơi bày trực tiếp tên state nội bộ.
- Nếu transition không khai báo `"output"`, fallback về tên trạng thái đích `to` để
  tương thích ngược với các mô hình tối giản.
- Nếu gặp sự kiện không hợp lệ tại trạng thái hiện tại, SUT giữ nguyên trạng thái
  và ghi `"INVALID"` vào vị trí tương ứng trong `trace` (không ném exception).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

INVALID_MARKER = "INVALID"


def load_model(model_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Nạp mô hình FSM từ dict có sẵn hoặc đường dẫn file JSON."""
    if isinstance(model_or_path, dict):
        return model_or_path
    path = Path(model_or_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class SUT:
    """Thực thi ca kiểm thử trên một mô hình FSM (bản gốc hoặc bản đột biến)."""

    def __init__(self, model_or_path: dict[str, Any] | str | Path) -> None:
        data = load_model(model_or_path)
        self.name: str = data["name"]
        self.initial: str = data["initial"]
        self.states: list[str] = list(data["states"])
        self.trans: dict[tuple[str, str], str] = {}
        self.outputs: dict[tuple[str, str], str] = {}
        for t in data["transitions"]:
            key = (t["from"], t["event"])
            self.trans[key] = t["to"]
            self.outputs[key] = t.get("output", t["to"])

    def execute(self, events: list[str]) -> list[str]:
        """Chạy chuỗi sự kiện từ trạng thái khởi tạo và trả về trace đầu ra."""
        cur = self.initial
        trace = [cur]
        for event in events:
            key = (cur, event)
            next_state = self.trans.get(key)
            if next_state is not None:
                trace.append(self.outputs[key])
                cur = next_state
            else:
                trace.append(INVALID_MARKER)
        return trace
