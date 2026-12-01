"""Cấu trúc lưu kết quả và lịch sử một lần chạy thuật toán."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunResult:
    """Kết quả một lần chạy.

    errors[k]  : ||u_k − u*|| nếu biết u*, ngược lại là khoảng hở Frank–Wolfe d_k.
    times[k]   : thời gian tính toán tích lũy (giây) sau vòng k.
    iterates   : các điểm lặp u_0, u_1, ... (chỉ lưu khi n ≤ 3).
    diagnostics: mỗi vòng một dict {d, theta_bar, theta_star, theta_hat, delta, g_norm}.
    """

    algorithm: str
    x_final: np.ndarray
    n_iter: int
    total_time: float
    stop_reason: str
    error_label: str
    errors: list[float] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    iterates: list[np.ndarray] = field(default_factory=list)
    diagnostics: list[dict] = field(default_factory=list)
    params: dict = field(default_factory=dict)        # tham số đã gộp dùng cho lần chạy
    summary_extra: dict = field(default_factory=dict)  # thông tin riêng của thuật toán để in

    @property
    def final_error(self) -> float:
        return self.errors[-1] if self.errors else float("nan")
