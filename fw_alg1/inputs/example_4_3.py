# Ví dụ 4.3 trong bài báo: G(u) = M u + q trên [0, 1]^n với M = N Nᵀ + S + D.
# Phần phản đối xứng S tạo hiệu ứng xoay → dãy lặp zigzag gần nghiệm,
# là bài thử phù hợp cho cơ chế boosting của Algorithm 2.
# Bài báo chạy n = 1000 (Bảng 2). Ma trận ngẫu nhiên nên số vòng lặp sẽ không khớp
# tuyệt đối với bài; đổi _seed để thử ma trận khác.
#   python main.py inputs/example_4_3.py --algo 1 2

NAME = "Ví dụ 4.3"
n = 1000
_seed = 0

_rng = np.random.default_rng(_seed)
_N = _rng.standard_normal((n, n))                     # N có phần tử i.i.d. N(0, 1)
_R = _rng.standard_normal((n, n))
_S = 0.5 * (_R - _R.T)                                # S phản đối xứng
_D = np.diag(_rng.uniform(1, 3, n))                   # D = diag(d_i), d_i ~ U[1, 3]
_M = _N @ _N.T + _S + _D
M = _M * (10.0 / np.linalg.norm(_M, 2))               # chuẩn hóa để ||M||_2 = 10

U = Box(0, 1)
u_star = np.full(n, 0.5)                              # nghiệm đúng, nằm trong phần trong của U
q = -M @ u_star
u0 = np.ones(n)                                       # một góc của U
L = 10.0

gamma = 1.0
tol = 1e-5            # Bảng 2 dùng 1e-5 (lời văn trong bài ghi 1e-6)
max_iter = 500000
K = 5                 # tham số Algorithm 2 theo bài
tau = 0.9
