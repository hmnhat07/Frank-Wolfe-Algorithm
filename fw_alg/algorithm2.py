"""Algorithm 2 — Direction-Enhanced Frank–Wolfe (Mục 3.2 của bài báo).

Khác Algorithm 1 duy nhất ở cách chọn hướng: khi hướng Frank–Wolfe lệch nhiều so với
−G(u_k) (cosin rho_k < tau), thủ tục Direction Pursuit cộng dồn nhiều hướng từ LMO để
được một hướng thẳng hàng hơn với −G(u_k). Bước dài và bước chiếu hiệu chỉnh giữ nguyên.

Tham số riêng:
    K         : số vòng lặp trong tối đa của Direction Pursuit.
    tau       : ngưỡng kích hoạt boosting, tau ∈ (0, 1).
    align_tol : mức cải thiện cosin tối thiểu để chấp nhận thêm một hướng.
                Bài báo ký hiệu là δ (trùng ký hiệu với hệ số hiệu chỉnh δ_k)
                và KHÔNG nêu giá trị dùng trong thực nghiệm; mặc định ở đây là 1e-3.
"""
from __future__ import annotations

import time

import numpy as np

from algorithm1 import correction, fw_direction, step_size
from feasible_sets import FeasibleSet
from problem import VIProblem
from results import RunResult

NAME = "Algorithm 2"
DEFAULT_PARAMS = {"K": 5, "tau": 0.9, "align_tol": 1e-3}

_ZERO = 1e-15


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos góc giữa a và b; bằng hàm căn chỉnh h_k khi a = −G(u_k)."""
    denom = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    return float(a @ b) / denom if denom > _ZERO else 0.0


def direction_pursuit(G_u: np.ndarray, u: np.ndarray, z: np.ndarray, U: FeasibleSet,
                      K: int, align_tol: float):
    """Bước 2 (nhánh boosting): cộng dồn các hướng LMO để Delta xấp xỉ −G(u_k)."""
    target = -G_u
    Delta = np.zeros_like(u)
    r = target.copy()                                   # r_0 = −G(u_k)
    residual_norms = [float(np.linalg.norm(r))]
    for m in range(K):
        v_m = z if m == 0 else U.lmo(-r)                # v_0 = z_k (tái dùng Bước 1)
        if m == 0:                                      # Δ_0 = 0
            c = v_m - u
        else:                                           # c_m ∈ argmax_{c∈C_m} <r_m, c>
            candidates = (v_m - u, -Delta / np.linalg.norm(Delta))
            c = max(candidates, key=lambda cand: float(r @ cand))

        c_norm2 = float(c @ c)
        r_dot_c = float(r @ c)
        # Bổ đề 3.12(i): nếu c_m = 0 hoặc <r_m, c_m> ≤ 0 thì hướng không được chấp nhận -> dừng vòng trong
        if m >= 1 and (c_norm2 <= _ZERO or r_dot_c <= 0.0):
            return Delta, m, residual_norms

        lam = r_dot_c / c_norm2                         # λ_m = <r_m, c_m> / ||c_m||²
        Delta_new = Delta + lam * c                     # Δ_{m+1} = Δ_m + λ_m c_m
        if m >= 1 and cosine(target, Delta_new) - cosine(target, Delta) < align_tol:
            return Delta, m, residual_norms             # cải thiện quá ít → giữ Δ_m
        Delta = Delta_new
        r = target - Delta                              # r_{m+1} = −G(u_k) − Δ_{m+1}
        residual_norms.append(float(np.linalg.norm(r)))
    return Delta, K, residual_norms


def solve(problem: VIProblem, gamma: float, tol: float, max_iter: int,
          K: int = 5, tau: float = 0.9, align_tol: float = 1e-3, **params) -> RunResult:
    """Chạy Algorithm 2. Cấu trúc vòng lặp, đo thời gian, điều kiện dừng như solve_alg1."""
    K = int(K)
    # tau = 0 được phép (tắt hẳn boosting, dùng để kiểm thử trùng với Algorithm 1).
    if K < 1 or not 0 <= tau < 1 or align_tol <= 0:
        raise ValueError("Algorithm 2: cần K ≥ 1, 0 ≤ tau < 1 và align_tol > 0.")
    G, L, U = problem.G, problem.L, problem.U
    use_star = problem.u_star is not None
    keep_iter = problem.n <= 3
    u = problem.u0.copy()

    errors, times, diags = [], [], []
    iterates = [u.copy()] if keep_iter else []
    elapsed = 0.0
    stop_reason = f"đạt max_iter = {max_iter}"
    k = 0

    while True:
        # Bước 1: LMO và kiểm tra độ thẳng hàng.
        t0 = time.perf_counter()
        G_u = G(u)
        z, p_fw, d_fw = fw_direction(G_u, u, U)
        elapsed += time.perf_counter() - t0

        err = float(np.linalg.norm(u - problem.u_star)) if use_star else d_fw
        errors.append(err)
        times.append(elapsed)
        if err <= tol:
            stop_reason = f"{'||u_k − u*||' if use_star else 'd_k'} ≤ tol"
            break
        if d_fw <= _ZERO:
            stop_reason = "d_k = 0: u_k là nghiệm (Bổ đề 3.2)"
            break
        if k >= max_iter:
            break

        t0 = time.perf_counter()
        rho = d_fw / (float(np.linalg.norm(G_u)) * float(np.linalg.norm(p_fw)))

        # Bước 2–3: chọn hướng.
        if rho >= tau:
            p, m_star, boosted, res_norms = p_fw, 0, False, []
        else:
            p, m_star, res_norms = direction_pursuit(G_u, u, z, U, K, align_tol)
            boosted = True
        d = float(-G_u @ p)                             # d_k^Boost = <−G(u_k), p_k^Boost>

        # Bước 4: bước dài. Với hướng boosting, theta_bar có thể < 1; step_size
        # lấy đúng sup{θ ≥ 0 : u + θp ∈ U} nên không giả định theta_bar ≥ 1.
        theta_hat, theta_bar, theta_star = step_size(d, p, u, U, L)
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
            stop_reason = "G(v_k) = 0: v_k là nghiệm"
            break

        # Bước 5: chiếu hiệu chỉnh.
        u_next, delta = correction(u, v, g, gamma, U)
        elapsed += time.perf_counter() - t0

        diags.append({"d_fw": d_fw, "d": d, "rho": rho, "boosted": boosted,
                      "m_star": m_star, "cos_boost": cosine(-G_u, p),
                      "theta_bar": theta_bar, "theta_star": theta_star,
                      "theta_hat": theta_hat, "delta": delta, "g_norm": g_norm,
                      "omega": float(g @ (u - v)), "residual_norms": res_norms})
        u = u_next
        if keep_iter:
            iterates.append(u.copy())
        k += 1

    n_boost = sum(dg["boosted"] for dg in diags)
    m_list = [dg["m_star"] for dg in diags if dg["boosted"]]
    extra = {"Vòng boosting": f"{n_boost} / {len(diags)}"
                              + (f" ({100 * n_boost / len(diags):.1f}%)" if diags else ""),
             "m* trung bình": f"{np.mean(m_list):.3f}" if m_list else "—"}

    return RunResult(algorithm=NAME, x_final=u, n_iter=k, total_time=elapsed,
                     stop_reason=stop_reason,
                     error_label="||u_k − u*||" if use_star else "d_k (khoảng hở FW)",
                     errors=errors, times=times, iterates=iterates, diagnostics=diags,
                     summary_extra=extra)
