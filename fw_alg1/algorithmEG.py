"""Phương pháp Extragradient (Korpelevich, 1976) — thuật toán so sánh trong Ví dụ 4.2.

Mỗi vòng lặp cần HAI phép chiếu lên U:
    y_k     = P_U(u_k − α G(u_k))
    u_{k+1} = P_U(u_k − α G(y_k))
Hội tụ khi 0 < α < 1/L. Gọi bằng:  python main.py <input> --algo EG
"""
from __future__ import annotations

import time

import numpy as np

from problem import VIProblem
from results import RunResult

NAME = "Extragradient"
DEFAULT_PARAMS = {"alpha": None}   # None → dùng α = 0.5 / L


def solve(problem: VIProblem, gamma: float, tol: float, max_iter: int,
          alpha: float | None = None, **params) -> RunResult:
    """Chạy Extragradient. gamma không dùng (giữ để cùng chữ ký với các thuật toán khác)."""
    G, U = problem.G, problem.U
    alpha = 0.5 / problem.L if alpha is None else float(alpha)
    if not 0 < alpha < 1 / problem.L:
        print(f"[Cảnh báo] Extragradient: α = {alpha:g} không thỏa 0 < α < 1/L "
              f"= {1 / problem.L:g}; thuật toán có thể không hội tụ.")
    use_star = problem.u_star is not None
    keep_iter = problem.n <= 3
    u = problem.u0.copy()

    errors, times = [], []
    iterates = [u.copy()] if keep_iter else []
    elapsed = 0.0
    stop_reason = f"đạt max_iter = {max_iter}"
    k = 0
    while True:
        if use_star:
            err = float(np.linalg.norm(u - problem.u_star))
        else:  # thặng dư tự nhiên ||u − P_U(u − G(u))||: bằng 0 khi u là nghiệm
            err = float(np.linalg.norm(u - U.project(u - G(u))))
        errors.append(err)
        times.append(elapsed)
        if err <= tol:
            stop_reason = f"{'||u_k − u*||' if use_star else 'thặng dư'} ≤ tol"
            break
        if k >= max_iter:
            break
        t0 = time.perf_counter()
        y = U.project(u - alpha * G(u))
        u = U.project(u - alpha * G(y))
        elapsed += time.perf_counter() - t0
        if keep_iter:
            iterates.append(u.copy())
        k += 1

    return RunResult(algorithm=NAME, x_final=u, n_iter=k, total_time=elapsed,
                     stop_reason=stop_reason,
                     error_label="||u_k − u*||" if use_star else "thặng dư ||u − P_U(u − G(u))||",
                     errors=errors, times=times, iterates=iterates,
                     summary_extra={"Bước α": f"{alpha:g}"})
