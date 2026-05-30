# ============================================================
#  hồi quy ridge 
# ============================================================
from linalg_utils import (
    shape, mat_add, transpose, matmul, matvec, inv, mat_scale, eye
    )
import random 
import math 
import matplotlib.pyplot as plt


"""
Mặc định, hàm giả định cột đầu tiên của X là intercept và không regularize hệ số intercept.
Nếu muốn phạt toàn bộ hệ số, đặt penalize_intercept=True.
"""
import numpy as np

def ridge_fit(X, y, lam, penalize_intercept=False):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n, p = X.shape

    penalty = np.eye(p)

    if not penalize_intercept:
        penalty[0, 0] = 0.0

    beta_hat = np.linalg.solve(
        X.T @ X + lam * penalty,
        X.T @ y
    )

    return beta_hat.tolist()

# ============================================================
#  ridge trace
# ============================================================
def ridge_trace(X, y, lambdas):
    """
    Tính β̂(λ) cho danh sách λ. Trả về list các vector hệ số,
    mỗi phần tử ứng với một λ.
    """
    return [ridge_fit(X, y, lam) for lam in lambdas]


# ============================================================
# (c) MINH HỌA BẰNG DỮ LIỆU GIẢ LẬP
# ============================================================



def standardize_columns(X, has_intercept=True):
    """
    Chuẩn hóa từng cột của X.
    Nếu có cột intercept/constant thì không chuẩn hóa cột đó.
    """
    n, p = shape(X)

    means = [0.0] * p
    stds = [1.0] * p
    X_std = [[0.0] * p for _ in range(n)]

    for j in range(p):
        col = [X[i][j] for i in range(n)]
        mean = sum(col) / n
        var = sum((v - mean) ** 2 for v in col) / n

        is_constant = var <= 1e-12

        if has_intercept and is_constant:
            # Giữ nguyên cột constant/intercept
            means[j] = 0.0
            stds[j] = 1.0
            for i in range(n):
                X_std[i][j] = X[i][j]
        else:
            std = math.sqrt(var) if var > 1e-12 else 1.0
            means[j] = mean
            stds[j] = std
            for i in range(n):
                X_std[i][j] = (X[i][j] - mean) / std

    return X_std, means, stds

def center(y):
    """Trừ trung bình khỏi y (để khỏi cần intercept)."""
    m = sum(y) / len(y)
    return [yi - m for yi in y], m


def simulate_collinear(n=120, seed=42):
    """
    Sinh dữ liệu có đa cộng tuyến mạnh:
        x3 ≈ x1,  x4 ≈ x2,  x5 = 0.5 x1 + 0.5 x2 + nhiễu nhỏ.
    Đây chính là tình huống ridge phát huy tác dụng so với OLS.
    """
    rng = random.Random(seed)
    X = []
    for _ in range(n):
        x1 = rng.gauss(0, 1)
        x2 = rng.gauss(0, 1)
        x3 = x1 + 0.02 * rng.gauss(0, 1)
        x4 = x2 + 0.02 * rng.gauss(0, 1)
        x5 = 0.5 * x1 + 0.5 * x2 + 0.02 * rng.gauss(0, 1)
        X.append([x1, x2, x3, x4, x5])

    true_beta = [1.0, -1.0, 0.5, -0.5, 2.0]
    y = []
    for i in range(n):
        yi = sum(X[i][j] * true_beta[j] for j in range(5)) + rng.gauss(0, 1.0)
        y.append(yi)
    return X, y, true_beta


def plot_ridge_trace(lambdas, traces, true_beta=None,
                     savepath="ridge_trace.png"):
    """Vẽ ridge trace bằng matplotlib (matplotlib chỉ dùng để vẽ, không để tính)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Bỏ qua vẽ] matplotlib không có sẵn.")
        return

    p = len(traces[0])
    fig, ax = plt.subplots(figsize=(9, 5))
    for j in range(p):
        ys = [traces[t][j] for t in range(len(lambdas))]
        ax.plot(lambdas, ys, marker="o", markersize=3, label=f"β{j+1}")
        if true_beta is not None:
            ax.axhline(true_beta[j], linestyle=":", linewidth=0.7, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("λ (thang log)")
    ax.set_ylabel("β̂_j(λ)")
    ax.set_title("Ridge Trace")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(savepath, dpi=120)
    plt.close(fig)
    print(f"[OK] Đã lưu {savepath}")

    from IPython.display import Image
    display(Image(savepath))


# ============================================================
# (d) KIỂM CHỨNG VỚI SKLEARN
# ============================================================
def ridge_fit_np(X, y, lam, penalize_intercept=False):
    """
    Ridge Regression dùng NumPy.

    Mặc định:
    - Giả định cột đầu tiên của X là intercept.
    - Không regularize hệ số intercept nếu penalize_intercept=False.
    """
    if lam < 0:
        raise ValueError("lam phải không âm.")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2:
        raise ValueError("X phải là ma trận 2 chiều.")

    if y.ndim != 1:
        y = y.ravel()

    n, p = X.shape

    if len(y) != n:
        raise ValueError("Số dòng của X phải bằng số phần tử của y.")

    penalty = np.eye(p)

    if not penalize_intercept:
        penalty[0, 0] = 0.0

    beta_hat = np.linalg.solve(
        X.T @ X + lam * penalty,
        X.T @ y
    )

    return beta_hat.tolist()

