"""Định nghĩa bài toán VI và hàm đọc file input (inputs/*.py)."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from feasible_sets import Box, FeasibleSet, ScaledSimplex

# Giá trị mặc định cho tham số chạy chung của mọi thuật toán.
DEFAULT_PARAMS = {"gamma": 1.0, "tol": 1e-6, "max_iter": 10_000}

# Tên biến dữ liệu bài toán trong file input (không phải tham số thuật toán).
_DATA_NAMES = {"NAME", "n", "U", "M", "q", "G", "u0", "u_star", "L",
               "np", "Box", "ScaledSimplex"}


class InputError(ValueError):
    """Lỗi trong file input, kèm hướng dẫn sửa."""


@dataclass
class VIProblem:
    """Bài toán: tìm u* ∈ U sao cho <G(u*), u − u*> ≥ 0 với mọi u ∈ U."""

    name: str
    n: int
    G: Callable[[np.ndarray], np.ndarray]
    L: float
    U: FeasibleSet
    u0: np.ndarray
    u_star: Optional[np.ndarray] = None
    params: dict = field(default_factory=dict)  # chỉ các tham số được khai báo trong file input
    source: str = ""


def _load_array(value: Any, var: str, base_dir: Path) -> np.ndarray:
    """Chuyển list / ndarray / đường dẫn .csv / .npy thành np.ndarray kiểu float."""
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = base_dir / path
        if not path.exists():
            raise InputError(f"Biến `{var}`: không tìm thấy file '{path}'. "
                             "Kiểm tra lại đường dẫn (tính từ thư mục chứa file input).")
        if path.suffix == ".npy":
            return np.load(path).astype(float)
        if path.suffix == ".csv":
            return np.loadtxt(path, delimiter=",", ndmin=1).astype(float)
        raise InputError(f"Biến `{var}`: chỉ hỗ trợ file .csv hoặc .npy, nhận '{path.suffix}'.")
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Biến `{var}`: không chuyển được thành mảng số ({exc}).") from exc


def _check_vector(arr: np.ndarray, var: str, n: int) -> np.ndarray:
    arr = np.atleast_1d(arr).ravel() if arr.ndim <= 1 else arr
    if arr.shape != (n,):
        raise InputError(f"Biến `{var}`: cần vector độ dài n = {n}, nhận kích thước {arr.shape}.")
    return arr


def _exec_input_file(path: Path) -> dict:
    """Nạp file input; cung cấp sẵn np, Box, ScaledSimplex nên file không cần import."""
    # Đọc và thực thi trực tiếp mã nguồn (không qua import) để không bao giờ dùng bản
    # biên dịch cũ trong __pycache__ — tránh lỗi sửa file input mà kết quả không đổi.
    spec = importlib.util.spec_from_file_location(f"vi_input_{path.stem}", path)
    if spec is None:
        raise InputError(f"Không đọc được file input '{path}'.")
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update({"np": np, "Box": Box, "ScaledSimplex": ScaledSimplex})
    source = path.read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.__dict__


def load_problem(path: str | Path) -> VIProblem:
    """Đọc file input và trả về VIProblem đã kiểm tra hợp lệ."""
    path = Path(path).resolve()
    if not path.exists():
        raise InputError(f"Không tìm thấy file input '{path}'.")
    ns = _exec_input_file(path)
    base = path.parent

    for var in ("n", "U", "u0"):
        if var not in ns:
            raise InputError(f"File input thiếu biến bắt buộc `{var}`. Xem inputs/TEMPLATE.py.")

    n = int(ns["n"])
    if n < 1:
        raise InputError("Biến `n`: số chiều phải ≥ 1.")
    U = ns["U"]
    if not isinstance(U, FeasibleSet):
        raise InputError("Biến `U`: phải là Box(lo, hi) hoặc ScaledSimplex(r).")
    U.bind_dimension(n)

    # --- Toán tử G: Cách 1 (M, q) hoặc Cách 2 (hàm G) ---
    has_M = ns.get("M") is not None
    G_user = ns.get("G")
    if has_M and callable(G_user):
        raise InputError("Khai báo cả `M` và hàm `G`. Chỉ chọn một cách: "
                         "affine (M, q) HOẶC hàm G(u). Nếu hàm G cần ma trận, đặt tên khác, ví dụ `A`.")
    L = ns.get("L")
    if has_M:
        M = _load_array(ns["M"], "M", base)
        if M.shape != (n, n):
            raise InputError(f"Biến `M`: cần ma trận {n}×{n}, nhận kích thước {M.shape}.")
        q = _check_vector(_load_array(ns.get("q", np.zeros(n)), "q", base), "q", n)

        def G(u: np.ndarray, M=M, q=q) -> np.ndarray:  # G(u) = M u + q
            return M @ u + q

        if L is None:
            L = float(np.linalg.norm(M, 2))  # hằng số Lipschitz của toán tử affine
    elif callable(G_user):
        if L is None:
            raise InputError("Dùng hàm `G` thì phải tự nhập hằng số Lipschitz `L` (L > 0).")

        def G(u: np.ndarray, f=G_user) -> np.ndarray:
            return np.asarray(f(u), dtype=float)
    else:
        raise InputError("Chưa khai báo toán tử: cần `M` (và `q`) hoặc hàm `G(u)`.")
    L = float(L)
    if not L > 0:
        raise InputError("Biến `L`: hằng số Lipschitz phải > 0.")

    u0 = _check_vector(_load_array(ns["u0"], "u0", base), "u0", n)
    if not U.contains(u0):
        raise InputError(f"Biến `u0`: điểm xuất phát không nằm trong U = {U!r}.")
    if np.asarray(G(u0)).shape != (n,):
        raise InputError(f"Hàm `G`: G(u0) phải là vector độ dài {n}.")

    u_star = ns.get("u_star")
    if u_star is not None:
        u_star = _check_vector(_load_array(u_star, "u_star", base), "u_star", n)

    # Mọi biến số (int/float/bool) không thuộc dữ liệu bài toán đều là tham số thuật toán:
    # gamma, tol, max_iter, và tham số riêng như K, tau, align_tol của Algorithm 2.
    params = {key: val for key, val in ns.items()
              if not key.startswith("_") and key not in _DATA_NAMES
              and isinstance(val, (bool, int, float, np.integer, np.floating))}
    if "max_iter" in params:
        params["max_iter"] = int(params["max_iter"])
    if "gamma" in params and not 0 < params["gamma"] < 2:
        raise InputError("Biến `gamma`: cần 0 < gamma < 2.")

    return VIProblem(name=str(ns.get("NAME", path.stem)), n=n, G=G, L=L, U=U,
                     u0=u0, u_star=u_star, params=params, source=str(path))
