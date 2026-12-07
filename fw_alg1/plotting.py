"""Vẽ đồ thị sai số và quỹ đạo."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from feasible_sets import Box, FeasibleSet, ScaledSimplex
from results import RunResult


def plot_error(results: list[RunResult], path: Path) -> None:
    """Sai số theo vòng lặp và theo thời gian của một hay nhiều thuật toán, trục y log."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for res in results:
        err = np.maximum(np.asarray(res.errors), 1e-300)
        a1.semilogy(np.arange(len(err)), err, label=res.algorithm)
        a2.semilogy(res.times, err, label=res.algorithm)
    a1.set_xlabel("Vòng lặp k")
    a2.set_xlabel("Thời gian (s)")
    for ax in (a1, a2):
        ax.set_ylabel(results[0].error_label)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _draw_set_2d(ax, U: FeasibleSet) -> None:
    if isinstance(U, Box):
        (x0, y0), (x1, y1) = U.lo, U.hi
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=1.2, label="Biên của U")
    elif isinstance(U, ScaledSimplex):
        r = U.r
        ax.plot([0, r, 0, 0], [0, 0, r, 0], "k-", lw=1.2, label="Biên của U")


def plot_trajectory_2d(results: list[RunResult], U: FeasibleSet, u_star, path: Path) -> None:
    """Quỹ đạo trong mặt phẳng (chỉ khi n = 2), mỗi thuật toán một hình con."""
    results = [r for r in results if np.asarray(r.iterates).ndim == 2
               and np.asarray(r.iterates).shape[1] == 2]
    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6), squeeze=False)
    for ax, res in zip(axes[0], results):
        pts = np.asarray(res.iterates)
        _draw_set_2d(ax, U)
        ax.plot(pts[:, 0], pts[:, 1], "-", color="tab:blue", lw=0.8, alpha=0.8,
                label="Quỹ đạo u_k")
        ax.plot(pts[:, 0], pts[:, 1], ".", color="tab:blue", ms=3)
        ax.plot(*pts[0], "go", ms=8, label="u0")
        if u_star is not None:
            ax.plot(*u_star, "r*", ms=14, label="u*")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        ax.set_title(f"{res.algorithm}: {res.n_iter} vòng lặp")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
