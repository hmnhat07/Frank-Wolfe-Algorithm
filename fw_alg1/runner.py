"""Nạp thuật toán dạng plug-in, chạy, in tóm tắt, lưu CSV và đồ thị.

Quy ước plug-in: mỗi file algorithmX.py ở thư mục gốc khai báo
    NAME, DEFAULT_PARAMS, solve(problem, gamma, tol, max_iter, **params) -> RunResult
và được gọi bằng  python main.py <input> --algo X
"""
from __future__ import annotations

import csv
import importlib
import re
from pathlib import Path
from types import ModuleType

import numpy as np

from plotting import plot_error, plot_trajectory_2d
from problem import DEFAULT_PARAMS, VIProblem
from results import RunResult

ROOT = Path(__file__).resolve().parent


class AlgorithmNotFound(ValueError):
    """Không tìm thấy hoặc file thuật toán không đúng quy ước."""


def available_algorithms() -> list[str]:
    """Các khóa thuật toán đang có, ví dụ ['1', '2'] từ algorithm1.py, algorithm2.py."""
    keys = [m.group(1) for f in ROOT.glob("algorithm*.py")
            if (m := re.fullmatch(r"algorithm(\w+)\.py", f.name))]
    return sorted(keys)


def load_algorithm(key: str) -> ModuleType:
    """Nạp module algorithm{key} và kiểm tra nó tuân theo quy ước plug-in."""
    name = f"algorithm{key}"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise AlgorithmNotFound(
            f"Không tìm thấy thuật toán '{key}' (file {name}.py). "
            f"Các thuật toán đang có: {', '.join(available_algorithms()) or '(không có)'}."
        ) from None
    missing = [a for a in ("NAME", "DEFAULT_PARAMS", "solve") if not hasattr(module, a)]
    if missing:
        raise AlgorithmNotFound(f"File {name}.py thiếu: {', '.join(missing)}.")
    return module


def merge_params(problem: VIProblem, algo: ModuleType, overrides: dict) -> dict:
    """Thứ tự ưu tiên tăng dần: mặc định chung → DEFAULT_PARAMS của thuật toán
    → file input → dòng lệnh."""
    params = {**DEFAULT_PARAMS, **algo.DEFAULT_PARAMS, **problem.params, **overrides}
    params["max_iter"] = int(params["max_iter"])
    if not 0 < params["gamma"] < 2:
        raise ValueError("Tham số gamma: cần 0 < gamma < 2.")
    return params


def run(problem: VIProblem, overrides: dict, algo_key: str) -> RunResult:
    """Chạy một thuật toán trên bài toán đã cho."""
    algo = load_algorithm(algo_key)
    params = merge_params(problem, algo, overrides)
    result = algo.solve(problem, **params)
    result.params = params
    return result


def print_summary(problem: VIProblem, results: list[RunResult]) -> None:
    crit = "||u_k − u*|| ≤ tol" if problem.u_star is not None else "d_k ≤ tol (không có u*)"
    print(f"Bài toán       : {problem.name}")
    print(f"Số chiều n     : {problem.n}")
    print(f"Tập U          : {problem.U!r}")
    print(f"Hằng số L      : {problem.L:.6g}")
    print(f"Tiêu chí dừng  : {crit}")
    for res in results:
        shown = ", ".join(f"{k} = {v}" for k, v in res.params.items())
        print("=" * 60)
        print(f"[{res.algorithm}]  {shown}")
        print(f"Lý do dừng     : {res.stop_reason}")
        print(f"Số vòng lặp    : {res.n_iter}")
        print(f"Thời gian (s)  : {res.total_time:.6f}")
        print(f"Sai số cuối    : {res.final_error:.4e}   [{res.error_label}]")
        for key, val in res.summary_extra.items():
            print(f"{key:<15}: {val}")
        if problem.n <= 10:
            print(f"Nghiệm tìm được: {np.array2string(res.x_final, precision=6)}")
    if len(results) > 1:
        print("=" * 60)
        print(f"{'Thuật toán':<14}{'Số vòng lặp':>12}{'Thời gian (s)':>15}{'Sai số cuối':>14}")
        for res in results:
            print(f"{res.algorithm:<14}{res.n_iter:>12}{res.total_time:>15.6f}"
                  f"{res.final_error:>14.4e}")


def _slug(name: str) -> str:
    return re.sub(r"\W+", "_", name.lower()).strip("_")


def save_history_csv(res: RunResult, path: Path) -> None:
    """Lịch sử từng vòng: k, sai số, thời gian, và các đại lượng số của thuật toán."""
    keys: list[str] = []
    for diag in res.diagnostics:
        keys += [k for k, v in diag.items()
                 if k not in keys and isinstance(v, (int, float, bool, np.number))]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "error", "time"] + keys)
        for k, (e, t) in enumerate(zip(res.errors, res.times)):
            diag = res.diagnostics[k] if k < len(res.diagnostics) else {}
            w.writerow([k, e, t] + [diag.get(key, "") for key in keys])


def save_outputs(problem: VIProblem, results: list[RunResult], out_dir: Path,
                 plot: bool) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for res in results:
        files.append(out_dir / f"history_{_slug(res.algorithm)}.csv")
        save_history_csv(res, files[-1])
    if plot:
        files.append(out_dir / "error.png")
        plot_error(results, files[-1])
        if problem.n == 2:
            files.append(out_dir / "trajectory.png")
            plot_trajectory_2d(results, problem.U, problem.u_star, files[-1])
    return files
