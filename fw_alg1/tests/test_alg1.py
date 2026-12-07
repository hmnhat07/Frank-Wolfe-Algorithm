"""Kiểm thử Algorithm 1: chạy bằng `pytest` trong thư mục fw_alg1/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithm1 import solve_alg1  # noqa: E402
from feasible_sets import Box, ScaledSimplex  # noqa: E402
from problem import InputError, load_problem  # noqa: E402

RNG = np.random.default_rng(0)


# ---------- Tập ràng buộc ----------
@pytest.mark.parametrize("U, A_ub, b_ub, bounds", [
    (Box([-1, 0, 2], [1, 3, 5]), None, None, [(-1, 1), (0, 3), (2, 5)]),
    (ScaledSimplex(4.0), np.ones((1, 3)), [4.0], [(0, None)] * 3),
])
def test_lmo_matches_linprog(U, A_ub, b_ub, bounds):
    U.bind_dimension(3)
    for _ in range(20):
        g = RNG.normal(size=3)
        ref = linprog(g, A_ub=A_ub, b_ub=b_ub, bounds=bounds).fun
        assert g @ U.lmo(g) == pytest.approx(ref, abs=1e-9)


def test_box_projection():
    U = Box(-1, 1)
    U.bind_dimension(2)
    assert np.allclose(U.project(np.array([3.0, -0.2])), [1.0, -0.2])


def test_simplex_projection_optimality():
    U = ScaledSimplex(2.0)
    for _ in range(20):
        x = RNG.normal(scale=3, size=5)
        y = U.project(x)
        assert U.contains(y)
        # Điều kiện tối ưu của phép chiếu: <x − y, w − y> ≤ 0 với mọi w ∈ U (thử trên các đỉnh).
        vertices = [np.zeros(5)] + [2.0 * e for e in np.eye(5)]
        assert all((x - y) @ (w - y) <= 1e-9 for w in vertices)


def test_max_step():
    U = Box(-1, 1)
    U.bind_dimension(2)
    assert U.max_step(np.array([0.0, 0.0]), np.array([0.5, -0.25])) == pytest.approx(2.0)
    S = ScaledSimplex(1.0)
    assert S.max_step(np.array([0.2, 0.2]), np.array([0.3, 0.0])) == pytest.approx(2.0)


# ---------- Thuật toán ----------
@pytest.fixture(scope="module")
def run_4_1():
    prob = load_problem(ROOT / "inputs" / "example_4_1.py")
    res = solve_alg1(prob, gamma=1.0, tol=1e-9, max_iter=400)
    return prob, res


def test_lemma_3_3(run_4_1):
    _, res = run_4_1
    for dg in res.diagnostics:
        assert dg["theta_bar"] >= 1 - 1e-12
        assert dg["omega"] >= 0.5 * dg["theta_hat"] * dg["d"] - 1e-12
        assert dg["omega"] > 0


def test_fejer_inequality_7(run_4_1):
    prob, res = run_4_1
    gamma = 1.0
    for k, dg in enumerate(res.diagnostics):
        lhs = np.sum((res.iterates[k + 1] - prob.u_star) ** 2)
        rhs = (np.sum((res.iterates[k] - prob.u_star) ** 2)
               - gamma * (2 - gamma) * (dg["delta"] * dg["g_norm"]) ** 2)
        assert lhs <= rhs + 1e-12


def test_converges_on_strongly_monotone(tmp_path):
    f = tmp_path / "smooth.py"
    f.write_text("n = 5\nU = Box(0, 1)\nM = np.eye(5) * 3 + np.diag(np.ones(4), 1) "
                 "- np.diag(np.ones(4), -1)\nu_star = np.full(5, 0.4)\nq = -M @ u_star\n"
                 "u0 = np.ones(5)\n")
    prob = load_problem(f)
    res = solve_alg1(prob, gamma=1.0, tol=1e-8, max_iter=5000)
    assert res.final_error <= 1e-8


# ---------- Đọc file input ----------
def test_load_example_4_1():
    prob = load_problem(ROOT / "inputs" / "example_4_1.py")
    assert prob.n == 2 and prob.L == pytest.approx(40.0, rel=1e-6)
    assert np.allclose(prob.G(np.array([1.0, 0.0])), [1e-3, 40.0])


def test_template_loads():
    prob = load_problem(ROOT / "inputs" / "TEMPLATE.py")
    assert prob.u_star is None and prob.n == 3


@pytest.mark.parametrize("body, word", [
    ("n = 2\nU = Box(-1, 1)\nM = [[1, 0], [0, 1]]\n", "u0"),
    ("n = 2\nU = Box(-1, 1)\nM = [[1, 0, 0], [0, 1, 0]]\nu0 = [0, 0]\n", "M"),
    ("n = 2\nU = Box(-1, 1)\nM = [[1, 0], [0, 1]]\nu0 = [5, 0]\n", "u0"),
    ("n = 2\nU = Box(-1, 1)\nu0 = [0, 0]\ndef G(u):\n    return u\n", "L"),
    ("n = 2\nU = Box(-1, 1)\nM = [[1, 0], [0, 1]]\nu0 = [0, 0]\ndef G(u):\n    return u\n", "M"),
])
def test_input_errors(tmp_path, body, word):
    f = tmp_path / "bad.py"
    f.write_text(body)
    with pytest.raises(InputError, match=word):
        load_problem(f)


def test_input_edit_is_picked_up_immediately(tmp_path):
    """Sửa file input (cùng kích thước, trong cùng một giây) phải được đọc lại ngay."""
    f = tmp_path / "edit.py"
    body = "n = 2\nU = Box(-1, 1)\nM = [[1, 0], [0, 1]]\nu0 = [0, 0]\ntol = 1e-5\n"
    f.write_text(body)
    assert load_problem(f).params["tol"] == 1e-5
    f.write_text(body.replace("1e-5", "1e-7"))
    assert load_problem(f).params["tol"] == 1e-7
