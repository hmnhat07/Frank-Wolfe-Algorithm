# Ví dụ 4.5 trong bài báo: G(u) = M u + q trên đơn hình co giãn
# U = {u ≥ 0, u_1 + ... + u_n ≤ n}, với M = S + A:
#   S = diag(3 → 1) đối xứng xác định dương (ổn định),
#   A ba đường chéo phản đối xứng (−8 phía trên, +8 phía dưới) tạo hiệu ứng xoay mạnh.
# Điểm đầu sát biên để làm lộ hiện tượng zigzag của Frank–Wolfe.
# Bài báo chạy n ∈ {100, 200, 500, 1500} (Bảng 4). n càng lớn càng lâu:
# n = 500 cần hàng trăm nghìn vòng lặp.
#   python main.py inputs/example_4_5.py --algo 1 2

NAME = "Ví dụ 4.5"
n = 100

_S = np.diag(np.linspace(3.0, 1.0, n))                # các phần tử cách đều từ 3 xuống 1
_A = np.diag(np.full(n - 1, -8.0), 1) + np.diag(np.full(n - 1, 8.0), -1)
M = _S + _A

U = ScaledSimplex(n)
u_star = np.full(n, 0.45)
q = -M @ u_star

u0 = np.zeros(n)
u0[0], u0[1] = 0.95 * n, 0.02 * n                     # u0 = (0.95n, 0.02n, 0, ..., 0)
L = None                                              # tự tính L = ||M||_2

gamma = 1.0
tol = 1e-5
max_iter = 1000000
K = 5
tau = 0.9
