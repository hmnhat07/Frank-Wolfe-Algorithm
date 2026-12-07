"""Algorithm 1 — Single-Direction Frank–Wolfe (Mục 3.1 của bài báo)."""
from __future__ import annotations

import time

import numpy as np

from feasible_sets import FeasibleSet
from problem import VIProblem
from results import RunResult

_ZERO = 1e-15

# ---- Quy ước plug-in: runner.load_algorithm("1") đọc ba tên dưới đây ----
NAME = "Algorithm 1"
DEFAULT_PARAMS: dict = {}   # Algorithm 1 chỉ dùng gamma, tol, max_iter (tham số chung)


def fw_direction(G_u: np.ndarray, u: np.ndarray, U: FeasibleSet):
    """Bước 1: hướng Frank–Wolfe.

    z = argmin_{z∈U} <G(u), z>   (phương trình (6))
    p = z − u,   d = <G(u), u − z> ≥ 0   (khoảng hở FW; d = 0 ⇔ u là nghiệm, Bổ đề 3.2)
    """
    z = U.lmo(G_u)
    p = z - u
    d = float(G_u @ (u - z))
    return z, p, d


def step_size(d: float, p: np.ndarray, u: np.ndarray, U: FeasibleSet, L: float):
    """Bước 2: bước dài tường minh.

    theta_bar  = sup{θ ≥ 0 : u + θp ∈ U}      (≥ 1 vì z ∈ U)
    theta_star = d / (2 L ||p||²)             (Remark 3.4)
    theta_hat  = min(theta_bar, theta_star)
    """
    theta_bar = U.max_step(u, p)
    theta_star = d / (2.0 * L * float(p @ p))
    return min(theta_bar, theta_star), theta_bar, theta_star


def correction(u: np.ndarray, v: np.ndarray, g: np.ndarray, gamma: float, U: FeasibleSet):
    """Bước 3: chiếu hiệu chỉnh.

    delta = <g, u − v> / ||g||²,   u_next = P_U(u − gamma·delta·g)
    """
    delta = float(g @ (u - v)) / float(g @ g)
    return U.project(u - gamma * delta * g), delta


def solve_alg1(problem: VIProblem, gamma: float, tol: float, max_iter: int) -> RunResult:
    """Chạy Algorithm 1.

    Dừng khi ||u_k − u*|| ≤ tol (nếu biết u*), hoặc d_k ≤ tol (nếu không biết u*),
    hoặc gặp điều kiện dừng chính xác của thuật toán, hoặc k = max_iter.
    """
    G, L, U = problem.G, problem.L, problem.U
    use_star = problem.u_star is not None
    keep_iter = problem.n <= 3
    u = problem.u0.copy()

    errors: list[float] = []
    times: list[float] = []
    iterates: list[np.ndarray] = [u.copy()] if keep_iter else []
    diags: list[dict] = []
    elapsed = 0.0
    stop_reason = f"đạt max_iter = {max_iter}"
    k = 0

    while True:
        t0 = time.perf_counter()
        G_u = G(u)
        z, p, d = fw_direction(G_u, u, U)                          # Bước 1
        elapsed += time.perf_counter() - t0

        err = float(np.linalg.norm(u - problem.u_star)) if use_star else d
        errors.append(err)
        times.append(elapsed)

        if err <= tol:
            stop_reason = f"{'||u_k − u*||' if use_star else 'd_k'} ≤ tol"
            break
        if d <= _ZERO:
            stop_reason = "d_k = 0: u_k là nghiệm (Bổ đề 3.2)"
            break
        if k >= max_iter:
            break

        t0 = time.perf_counter()
        theta_hat, theta_bar, theta_star = step_size(d, p, u, U, L)  # Bước 2
        v = u + theta_hat * p
        if not U.contains(v, tol=1e-12):
            v = U.project(v)
        g = G(v)
        g_norm = float(np.linalg.norm(g))
        if g_norm <= _ZERO:
            u = v
            elapsed += time.perf_counter() - t0
            err_v = (float(np.linalg.norm(u - problem.u_star))
                     if use_star else max(0.0, float(g @ (u - U.lmo(g)))))
            errors.append(err_v)
            times.append(elapsed)
            if keep_iter:
                iterates.append(u.copy())
            k += 1
            stop_reason = "G(v_k) = 0: v_k là nghiệm (Định lý 3.7(ii))"
            break
        u_next, delta = correction(u, v, g, gamma, U)               # Bước 3
        elapsed += time.perf_counter() - t0

        diags.append({"d": d, "theta_bar": theta_bar, "theta_star": theta_star,
                      "theta_hat": theta_hat, "delta": delta, "g_norm": g_norm,
                      "omega": float(g @ (u - v))})
        u = u_next
        if keep_iter:
            iterates.append(u.copy())
        k += 1

    return RunResult(algorithm=NAME, x_final=u, n_iter=k, total_time=elapsed,
                     stop_reason=stop_reason,
                     error_label="||u_k − u*||" if use_star else "d_k (khoảng hở FW)",
                     errors=errors, times=times, iterates=iterates, diagnostics=diags)


def solve(problem: VIProblem, gamma: float, tol: float, max_iter: int, **params) -> RunResult:
    """Điểm vào chuẩn cho runner. Các tham số thừa (của thuật toán khác) bị bỏ qua."""
    return solve_alg1(problem, gamma=gamma, tol=tol, max_iter=max_iter)
