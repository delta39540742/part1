import random
from linalg_utils import (shape, matvec)
from ols_implementation import (ols_fit)

## k-fold cross-validation


# ============================================================
# (b) CÀI ĐẶT TỪ ĐẦU
# ============================================================
def _shuffle_indices(n, seed=None):
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    return idx


def _split_into_folds(indices, k):
    """
    Chia danh sách chỉ số thành k phần cân bằng nhất có thể.
    Nếu n không chia hết cho k, một số fold đầu có thêm 1 phần tử
    (giống sklearn.KFold).
    """
    n = len(indices)
    base = n // k
    rem  = n %  k
    folds = []
    start = 0
    for j in range(k):
        size = base + (1 if j < rem else 0)
        folds.append(indices[start:start + size])
        start += size
    return folds


def kfold_cv(X, y, k, shuffle=True, seed=42):
    """
    k-fold cross-validation cho OLS regression.

    Trả về dict:
        cv_score   : trung bình MSE qua k folds
        fold_mses  : list MSE từng fold
        fold_betas : list β̂^(j)
    """
    n, p = shape(X)
    assert k >= 2 and k <= n, "k phải trong [2, n]"

    idx = _shuffle_indices(n, seed if shuffle else None)
    folds = _split_into_folds(idx, k)

    fold_mses = []
    fold_betas = []

    for j in range(k):
        test_idx = folds[j]
        # train_idx = mọi chỉ số trừ fold j
        train_idx = [i for jj in range(k) if jj != j for i in folds[jj]]

        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test  = [X[i] for i in test_idx]
        y_test  = [y[i] for i in test_idx]

        if len(X_train) <= len(X_train[0]):
            raise ValueError(
                "Train fold không đủ số dòng so với số biến. "
                "Hãy giảm k hoặc giảm số biến trong X."
            )

        beta_j, _ = ols_fit(X_train, y_train)
        y_pred = matvec(X_test, beta_j)
        mse_j = sum((y_test[i] - y_pred[i]) ** 2
                    for i in range(len(y_test))) / len(y_test)

        fold_mses.append(mse_j)
        fold_betas.append(beta_j)

    cv_score = sum(fold_mses) / k
    return {
        "cv_score":   cv_score,
        "fold_mses":  fold_mses,
        "fold_betas": fold_betas,
    }

import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# hàm chuẩn để so sánh
def kfold_cv_np(X, y, k, shuffle=True, seed=42):
    """
    k-fold cross-validation cho OLS regression.
    Bản NumPy/sklearn nhưng dùng cùng cách chia fold với kfold_cv tự viết.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if y.ndim != 1:
        y = y.ravel()

    n, p = X.shape

    if not (2 <= k <= n):
        raise ValueError("k phải trong [2, n].")

    idx = _shuffle_indices(n, seed if shuffle else None)
    folds = _split_into_folds(idx, k)

    fold_mses = []
    fold_betas = []

    for j in range(k):
        test_idx = folds[j]
        train_idx = [
            i
            for jj in range(k)
            if jj != j
            for i in folds[jj]
        ]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]

        if X_train.shape[0] <= X_train.shape[1]:
            raise ValueError(
                "Train fold không đủ số dòng so với số biến. "
                "Hãy giảm k hoặc giảm số biến trong X."
            )

        beta_j, *_ = np.linalg.lstsq(X_train, y_train, rcond=None)

        y_pred = X_test @ beta_j
        mse_j = mean_squared_error(y_test, y_pred)

        fold_mses.append(float(mse_j))
        fold_betas.append(beta_j.tolist())

    return {
        "cv_score": float(np.mean(fold_mses)),
        "fold_mses": fold_mses,
        "fold_betas": fold_betas,
    }
# ============================================================
# (c) DỮ LIỆU GIẢ LẬP
# ============================================================
def simulate_regression(n=200, p=4, sigma=1.0, seed=0):
    """y = Xβ + ε, ε ~ N(0, σ²).  Cột đầu là intercept = 1."""
    rng = random.Random(seed)
    true_beta = [2.0, -1.5, 0.8, 0.3, -0.6][:p]
    X = []
    y = []
    for _ in range(n):
        row = [1.0] + [rng.gauss(0, 1) for _ in range(p - 1)]
        X.append(row)
        eps = rng.gauss(0, sigma)
        y.append(sum(row[j] * true_beta[j] for j in range(p)) + eps)
    return X, y, true_beta


# ============================================================
# (d) KIỂM CHỨNG VỚI SKLEARN
# ============================================================
def verify_with_sklearn(X, y, k, seed=42):
    try:
        import numpy as np
        from sklearn.model_selection import KFold
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_squared_error
    except ImportError:
        print("[Bỏ qua kiểm chứng] numpy/sklearn không có sẵn.")
        return

    # Để so sánh "chính xác" tới cùng phân chia fold:
    # mình sẽ tự tách bằng cùng thứ tự rồi ép sklearn dùng đúng các index đó.
    n = len(X)
    idx = _shuffle_indices(n, seed)
    folds = _split_into_folds(idx, k)

    X_np = np.array(X)
    y_np = np.array(y)

    sk_mses = []
    for j in range(k):
        test_idx  = folds[j]
        train_idx = [i for jj in range(k) if jj != j for i in folds[jj]]
        model = LinearRegression(fit_intercept=False)
        model.fit(X_np[train_idx], y_np[train_idx])
        y_pred = model.predict(X_np[test_idx])
        sk_mses.append(mean_squared_error(y_np[test_idx], y_pred))

    sk_cv = sum(sk_mses) / k
    print(f"\n--- (d) Kiểm chứng với sklearn (cùng phân chia fold) ---")
    print(f"CV sklearn = {sk_cv:.8f}")
    return sk_cv, sk_mses

# ===================================================
#           so sánh mô hình
#====================================================
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 


def compare_models_kfold_cv(X, y, k=5, shuffle=True, seed=42):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    models = {
        "OLS": LinearRegression(),
        "Ridge λ=0.1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=0.1))
        ]),
        "Ridge λ=1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),
        "Ridge λ=10": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0))
        ]),
        "Lasso λ=0.01": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.01, max_iter=10000))
        ]),
        "Lasso λ=0.1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.1, max_iter=10000))
        ])
    }

    kf = KFold(
        n_splits=k,
        shuffle=shuffle,
        random_state=seed if shuffle else None
    )

    rows = []

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X,
            y,
            cv=kf,
            scoring="neg_mean_squared_error"
        )

        fold_mses = -scores

        rows.append({
            "Mô hình": name,
            "CV MSE trung bình": np.mean(fold_mses),
            "Độ lệch chuẩn MSE": np.std(fold_mses, ddof=1),
            "MSE nhỏ nhất": np.min(fold_mses),
            "MSE lớn nhất": np.max(fold_mses),
            "Fold MSEs": fold_mses
        })

    df = pd.DataFrame(rows)

    return df.sort_values("CV MSE trung bình").reset_index(drop=True)

# =========================
# Unit test so sánh kfold_cv và kfold_cv_np
# =========================
def test_kfold_cv_vs_np(X, y, k=5, shuffle=True, seed=42, atol=1e-8):
    result_self = kfold_cv(
        X=X,
        y=y,
        k=k,
        shuffle=shuffle,
        seed=seed
    )

    result_np = kfold_cv_np(
        X=X,
        y=y,
        k=k,
        shuffle=shuffle,
        seed=seed
    )

    cv_diff = abs(result_self["cv_score"] - result_np["cv_score"])

    fold_mse_diffs = [
        abs(a - b)
        for a, b in zip(result_self["fold_mses"], result_np["fold_mses"])
    ]

    beta_diffs = []
    for beta_self, beta_np in zip(
        result_self["fold_betas"],
        result_np["fold_betas"]
    ):
        beta_self = np.asarray(beta_self, dtype=float)
        beta_np = np.asarray(beta_np, dtype=float)

        beta_diffs.append(
            np.max(np.abs(beta_self - beta_np))
        )

    assert cv_diff <= atol, f"cv_score lệch quá lớn: {cv_diff}"

    assert max(fold_mse_diffs) <= atol, (
        f"fold_mses lệch quá lớn: {max(fold_mse_diffs)}"
    )

    assert max(beta_diffs) <= atol, (
        f"fold_betas lệch quá lớn: {max(beta_diffs)}"
    )

    return result_self, result_np, cv_diff, fold_mse_diffs, beta_diffs

def display_kfold_cv_comparison(
    X,
    y,
    k=5,
    shuffle=True,
    seed=42,
    show_beta=True
):
    result_self, result_np, cv_diff, fold_mse_diffs, beta_diffs = \
        test_kfold_cv_vs_np(
            X=X,
            y=y,
            k=k,
            shuffle=shuffle,
            seed=seed
        )

    print("Unit test passed: kfold_cv và kfold_cv_np cho kết quả tương đương.")

    # =========================
    # Bảng 1: So sánh tổng quan
    # =========================
    df_summary = pd.DataFrame([
        {
            "Đại lượng": "cv_score",
            "Tự viết": result_self["cv_score"],
            "NumPy / sklearn": result_np["cv_score"],
            "Sai lệch tuyệt đối": cv_diff
        },
        {
            "Đại lượng": "max fold MSE diff",
            "Tự viết": max(result_self["fold_mses"]),
            "NumPy / sklearn": max(result_np["fold_mses"]),
            "Sai lệch tuyệt đối": max(fold_mse_diffs)
        },
        {
            "Đại lượng": "max beta diff",
            "Tự viết": "-",
            "NumPy / sklearn": "-",
            "Sai lệch tuyệt đối": max(beta_diffs)
        }
    ])

    print("\n1. BẢNG SO SÁNH TỔNG QUAN:")
    display(df_summary.style.format({
        "Tự viết": lambda x: f"{x:.10f}" if isinstance(x, (int, float)) else x,
        "NumPy / sklearn": lambda x: f"{x:.10f}" if isinstance(x, (int, float)) else x,
        "Sai lệch tuyệt đối": "{:.2e}"
    }))

    # =========================
    # Bảng 2: So sánh MSE từng fold
    # =========================
    df_fold_mse = pd.DataFrame([
        {
            "Fold": i + 1,
            "MSE (Tự viết)": result_self["fold_mses"][i],
            "MSE (NumPy / sklearn)": result_np["fold_mses"][i],
            "Sai lệch tuyệt đối": fold_mse_diffs[i]
        }
        for i in range(len(result_self["fold_mses"]))
    ])

    print("\n2. BẢNG SO SÁNH MSE TỪNG FOLD:")
    display(df_fold_mse.style.format({
        "MSE (Tự viết)": "{:.10f}",
        "MSE (NumPy / sklearn)": "{:.10f}",
        "Sai lệch tuyệt đối": "{:.2e}"
    }))

    # =========================
    # Bảng 3: So sánh beta từng fold
    # =========================
    df_beta = None

    if show_beta:
        rows_beta = []

        for fold_idx, (beta_self, beta_np) in enumerate(
            zip(result_self["fold_betas"], result_np["fold_betas"]),
            start=1
        ):
            beta_self = np.asarray(beta_self, dtype=float)
            beta_np = np.asarray(beta_np, dtype=float)

            for j in range(len(beta_self)):
                rows_beta.append({
                    "Fold": fold_idx,
                    "Beta": f"β{j}",
                    "Beta (Tự viết)": beta_self[j],
                    "Beta (NumPy / sklearn)": beta_np[j],
                    "Sai lệch tuyệt đối": abs(beta_self[j] - beta_np[j])
                })

        df_beta = pd.DataFrame(rows_beta)

        print("\n3. BẢNG SO SÁNH BETA TỪNG FOLD:")
        display(df_beta.style.format({
            "Beta (Tự viết)": "{:.10f}",
            "Beta (NumPy / sklearn)": "{:.10f}",
            "Sai lệch tuyệt đối": "{:.2e}"
        }))

    return {
        "result_self": result_self,
        "result_np": result_np,
        "cv_diff": cv_diff,
        "fold_mse_diffs": fold_mse_diffs,
        "beta_diffs": beta_diffs,
        "df_summary": df_summary,
        "df_fold_mse": df_fold_mse,
        "df_beta": df_beta
    }