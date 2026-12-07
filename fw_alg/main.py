from __future__ import annotations
"""Điểm vào chương trình.

Cách dùng:
    python main.py inputs/example_4_1.py                   # Algorithm 1 (mặc định)
    python main.py inputs/example_4_1.py --algo 2
    python main.py inputs/example_4_1.py --algo 1 2        # chạy và so sánh
    python main.py inputs/bai_cua_toi.py --algo 2 --set K=10 --set tau=0.8 --no-plot
"""


import argparse
import sys
from pathlib import Path

from problem import InputError, load_problem
from runner import AlgorithmNotFound, print_summary, run, save_outputs


def _parse_value(text: str):
    """'10' -> 10, '1e-3' -> 0.001, 'true' -> True, còn lại giữ chuỗi."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Các thuật toán Frank–Wolfe cho VI giả đơn điệu")
    ap.add_argument("input", help="đường dẫn file input, ví dụ inputs/example_4_1.py")
    ap.add_argument("--algo", nargs="+", default=["1"],
                    help="khóa thuật toán, ví dụ 1, 2 hoặc '1 2' để so sánh")
    ap.add_argument("--tol", type=float, help="ghi đè tol")
    ap.add_argument("--max-iter", type=int, dest="max_iter", help="ghi đè max_iter")
    ap.add_argument("--gamma", type=float, help="ghi đè gamma, 0 < gamma < 2")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="ghi đè tham số bất kỳ, dùng nhiều lần được: --set K=10")
    ap.add_argument("--no-plot", action="store_true", help="không vẽ đồ thị")
    ap.add_argument("--out", default="out", help="thư mục lưu kết quả (mặc định out/)")
    return ap.parse_args()


def collect_overrides(args: argparse.Namespace) -> dict:
    overrides = {k: getattr(args, k) for k in ("tol", "max_iter", "gamma")
                 if getattr(args, k) is not None}
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"--set '{item}': cần dạng KEY=VALUE, ví dụ --set K=10")
        key, val = item.split("=", 1)
        overrides[key.strip()] = _parse_value(val)
    return overrides


def main() -> int:
    args = parse_args()
    try:
        problem = load_problem(args.input)
        overrides = collect_overrides(args)
        results = [run(problem, overrides, key) for key in args.algo]
    except (InputError, AlgorithmNotFound, ValueError) as exc:
        print(f"[Lỗi] {exc}", file=sys.stderr)
        return 1
    print_summary(problem, results)
    files = save_outputs(problem, results, Path(args.out) / Path(args.input).stem,
                         not args.no_plot)
    print("Đã lưu:", ", ".join(str(f) for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
