# Ví dụ 4.4 trong bài báo: toán tử phi tuyến G(u) = M u / (1 + ||u||²)
# trên hình hộp [−1/2, 1/2]^n, với M = S + 0.1 I và S phản đối xứng, ||S||_2 = 5.
# G giả đơn điệu nhưng không đơn điệu; nghiệm duy nhất u* = 0.
# Vì G không có dạng affine nên phải khai báo bằng hàm G và tự nhập L.
# Ma trận dùng trong hàm G phải đặt tên KHÁC "M" (ở đây là _A).
#   python main.py inputs/example_4_4.py --algo 1 2

NAME = "Ví dụ 4.4"
n = 1000
_seed = 0

_rng = np.random.default_rng(_seed)
_K = _rng.normal(0.0, np.sqrt(1.0 / n), (n, n))       # K có phần tử i.i.d. N(0, 1/n)
_S = 0.5 * (_K - _K.T)                                # phản đối xứng
_S = _S * (5.0 / np.linalg.norm(_S, 2))               # chuẩn hóa ||S||_2 = 5
_A = _S + 0.1 * np.eye(n)                             # M = S + 0.1 I


def G(u):
    return _A @ u / (1.0 + u @ u)                     # phương trình (33)


L = float(np.linalg.norm(_A, 2))                      # bài báo dùng L = ||M||

U = Box(-0.5, 0.5)
u_star = np.zeros(n)
u0 = np.full(n, 0.5)

gamma = 1.0
tol = 1e-6
max_iter = 500000
K = 5
tau = 0.9
