"""Tập ràng buộc U cho bài toán bất đẳng thức biến phân VI(G, U).

Mỗi tập cung cấp bốn thao tác mà Algorithm 1 cần:
    lmo(g)          — Linear Minimization Oracle: z ∈ argmin_{z∈U} <g, z>   (phương trình (6))
    project(x)      — phép chiếu Euclid P_U(x)                              (Bước 3)
    max_step(u, p)  — theta_bar = sup{θ ≥ 0 : u + θp ∈ U}                   (Bước 2)
    contains(u)     — kiểm tra u ∈ U
"""
_EPS = 1e-15
_TINY = 1e-200
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

_EPS = 1e-15


class FeasibleSet(ABC):
    """Lớp trừu tượng cho tập lồi compact U ⊂ R^n."""

    @abstractmethod
    def lmo(self, g: np.ndarray) -> np.ndarray:
        """Trả về một điểm z ∈ argmin_{z∈U} <g, z>."""

    @abstractmethod
    def project(self, x: np.ndarray) -> np.ndarray:
        """Phép chiếu Euclid P_U(x) = argmin_{u∈U} ||u − x||."""

    @abstractmethod
    def max_step(self, u: np.ndarray, p: np.ndarray) -> float:
        """theta_bar = sup{θ ≥ 0 : u + θp ∈ U}; np.inf nếu không bị chặn."""

    @abstractmethod
    def contains(self, u: np.ndarray, tol: float = 1e-10) -> bool:
        """True nếu u ∈ U (sai lệch cho phép tol)."""

    def bind_dimension(self, n: int) -> None:
        """Gắn số chiều n (để mở rộng cận dạng số thực thành vector)."""


class Box(FeasibleSet):
    """Hình hộp U = {u : lo_i ≤ u_i ≤ hi_i}. lo, hi là số thực hoặc mảng."""

    def __init__(self, lo, hi) -> None:
        self._lo_raw, self._hi_raw = lo, hi
        self.lo = np.atleast_1d(np.asarray(lo, dtype=float))
        self.hi = np.atleast_1d(np.asarray(hi, dtype=float))
        if np.any(self.lo > self.hi):
            raise ValueError("Box(lo, hi): cần lo ≤ hi ở mọi tọa độ.")

    def bind_dimension(self, n: int) -> None:
        self.lo = np.broadcast_to(self.lo, (n,)).astype(float).copy()
        self.hi = np.broadcast_to(self.hi, (n,)).astype(float).copy()

    def lmo(self, g: np.ndarray) -> np.ndarray:
        # Hàm tuyến tính <g, z> nhỏ nhất khi mỗi z_i nằm ở đầu mút "ngược dấu" với g_i.
        return np.where(g > 0, self.lo, self.hi)

    def project(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, self.lo, self.hi)

    def max_step(self, u: np.ndarray, p: np.ndarray) -> float:
        steps = np.full(u.shape, np.inf)
        pos = (p > _EPS) | ((p > _TINY) & (self.hi - u > 1e-12))
        neg = (p < -_EPS) | ((p < -_TINY) & (u - self.lo > 1e-12))
        steps[pos] = (self.hi[pos] - u[pos]) / p[pos]
        steps[neg] = (self.lo[neg] - u[neg]) / p[neg]
        return float(max(np.min(steps), 0.0))

    def contains(self, u: np.ndarray, tol: float = 1e-10) -> bool:
        return bool(np.all(u >= self.lo - tol) and np.all(u <= self.hi + tol))

    def __repr__(self) -> str:
        return f"Box({self._lo_raw!r}, {self._hi_raw!r})"


class ScaledSimplex(FeasibleSet):
    """Đơn hình co giãn U = {u ≥ 0, sum(u) ≤ r}."""

    def __init__(self, r: float) -> None:
        if r <= 0:
            raise ValueError("ScaledSimplex(r): cần r > 0.")
        self.r = float(r)

    def lmo(self, g: np.ndarray) -> np.ndarray:
        # Các đỉnh của U là 0 và r·e_i; hàm tuyến tính đạt min tại một đỉnh.
        z = np.zeros_like(g, dtype=float)
        i = int(np.argmin(g))
        if g[i] < 0:
            z[i] = self.r
        return z

    def project(self, x: np.ndarray) -> np.ndarray:
        y = np.maximum(x, 0.0)
        if y.sum() <= self.r:
            return y
        # Chiếu lên {u ≥ 0, sum(u) = r} — Duchi, Shalev-Shwartz, Singer, Chandra (2008).
        s = np.sort(x)[::-1]
        cssv = np.cumsum(s) - self.r
        idx = np.arange(1, x.size + 1)
        rho = np.nonzero(s - cssv / idx > 0)[0][-1]
        theta = cssv[rho] / (rho + 1)
        return np.maximum(x - theta, 0.0)

    def max_step(self, u: np.ndarray, p: np.ndarray) -> float:
        best = np.inf
        neg = (p < -_EPS) | ((p < -_TINY) & (u > 1e-12))
        if np.any(neg):
            best = min(best, float(np.min(-u[neg] / p[neg])))
        sp = float(p.sum())
        slack = self.r - float(u.sum())
        if sp > _EPS or (sp > _TINY and slack > 1e-12):
            best = min(best, slack / sp)
        return max(best, 0.0)

    def contains(self, u: np.ndarray, tol: float = 1e-10) -> bool:
        return bool(np.all(u >= -tol) and u.sum() <= self.r + tol)

    def __repr__(self) -> str:
        return f"ScaledSimplex({self.r:g})"
