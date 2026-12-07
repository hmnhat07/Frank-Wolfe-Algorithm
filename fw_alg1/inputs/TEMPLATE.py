# =====================================================================
# FILE INPUT MẪU — sao chép file này thành inputs/<ten_bai>.py rồi sửa.
# Chạy:  python main.py inputs/<ten_bai>.py
# Không cần import gì: np, Box, ScaledSimplex đã có sẵn.
# =====================================================================

NAME = "Bài toán của tôi"      # tên hiển thị khi in kết quả
n = 3                           # số chiều của u

# ---- Tập ràng buộc U (chọn MỘT) ------------------------------------
U = Box(0, 1)                   # hình hộp [0, 1]^n; lo, hi có thể là số hoặc list độ dài n
# U = Box([0, 0, 0], [1, 2, 3]) # mỗi tọa độ một khoảng riêng
# U = ScaledSimplex(5)          # {u ≥ 0, u_1 + ... + u_n ≤ 5}

# ---- Toán tử G (chọn MỘT trong hai cách) ---------------------------
# Cách 1 — affine G(u) = M u + q: chỉ cần M và q, L tự tính bằng ||M||_2.
M = [[2.0, -1.0, 0.0],
     [1.0,  2.0, -1.0],
     [0.0,  1.0,  2.0]]
q = [-1.0, 0.0, -1.0]
# M = "data/M.csv"              # hoặc đọc ma trận lớn từ file .csv / .npy
# q = "data/q.npy"              # (đường dẫn tính từ thư mục chứa file input này)

# Cách 2 — toán tử bất kỳ: XÓA M, q ở trên rồi bỏ comment đoạn dưới.
# Ma trận dùng trong hàm phải đặt tên KHÁC "M", ví dụ A.
# A = np.array([[0.1, -5.0], [5.0, 0.1]])
# def G(u):
#     return A @ u / (1 + u @ u)
# L = 5.1                       # Cách 2 BẮT BUỘC nhập hằng số Lipschitz L

# ---- Điểm xuất phát và nghiệm --------------------------------------
u0 = [1, 1, 1]                  # phải nằm trong U
u_star = None                   # nghiệm đúng nếu biết, ví dụ [0.5, 0.5, 0.5];
                                # None -> dừng khi khoảng hở Frank–Wolfe d_k ≤ tol
L = None                        # None -> tự tính ||M||_2 (chỉ dùng được với Cách 1)

# ---- Tham số chạy (có thể bỏ, sẽ dùng mặc định) --------------------
gamma = 1.0                     # hệ số hiệu chỉnh, 0 < gamma < 2
tol = 1e-6                      # ngưỡng dừng
max_iter = 10000                # số vòng lặp tối đa

# ---- Tham số riêng của Algorithm 2 (chỉ dùng khi chạy --algo 2) -----
# K = 5                         # số vòng lặp trong tối đa của Direction Pursuit
# tau = 0.9                     # ngưỡng kích hoạt boosting, 0 < tau < 1
# align_tol = 1e-3              # mức cải thiện cosin tối thiểu (δ trong bài, bài không nêu giá trị)
