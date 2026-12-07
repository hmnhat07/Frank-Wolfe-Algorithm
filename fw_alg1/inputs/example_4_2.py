# Ví dụ 4.2 trong bài báo: G(u) = Q u + q trên hình hộp {0 ≤ u_i ≤ a_i}.
# Q là ma trận ba đường chéo đối xứng xác định dương, nên G đơn điệu mạnh.
# Bài báo chạy với n ∈ {100, 200, 500, 1000}: đổi n ở dòng dưới để thử.
# So sánh với Extragradient (α = 0.18 theo bài):
#   python main.py inputs/example_4_2.py --algo 1 EG

NAME = "Ví dụ 4.2"
n = 500

# Các biến phụ đặt tên bắt đầu bằng "_" để không bị hiểu nhầm là tham số thuật toán.
_i = np.arange(n)
_a = 0.18 + 0.08 * _i / (n - 1)                       # cận trên a_i

U = Box(0, _a)                                        # U = {0 ≤ u_i ≤ a_i}

M = (np.diag(4.0 + 0.5 * _i / (n - 1))                # Q_ii = 4 + 0.5 (i−1)/(n−1)
     + np.diag(np.full(n - 1, 0.18), 1)               # Q_{i,i+1} = 0.18
     + np.diag(np.full(n - 1, 0.18), -1))             # Q_{i+1,i} = 0.18
u_star = 0.35 * _a                                    # nghiệm đúng
q = -M @ u_star                                       # q = −Q u*  ⇒  G(u*) = 0

u0 = 0.85 * _a
L = None                                              # tự tính L = ||Q||_2

gamma = 1.0
tol = 1e-6
max_iter = 100000
alpha = 0.18                                          # bước của Extragradient (chỉ dùng --algo EG)
