# Ví dụ 4.1 trong bài báo: G(u) = M u trên hình hộp [-1, 1]^2.
# Phần đối xứng của M rất nhỏ (1e-3) còn phần xoay rất lớn (±40),
# nên dãy lặp có xu hướng đi vòng xoáy quanh nghiệm.

NAME = "Ví dụ 4.1"
n = 2
U = Box(-1, 1)

M = [[1e-3, -40],
     [40,  1e-3]]
q = [0, 0]

u0 = [0.95, 0.80]
u_star = [0, 0]
L = None          # tự tính L = ||M||_2

gamma = 1.0
tol = 1e-9
max_iter = 400
