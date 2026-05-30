import linalg_utils as tm
# 1. ols_fit
def ols_fit(X, y):
    n, num_params = len(X), len(X[0])
    if n <= num_params:
        raise ValueError(f"Không đủ bậc tự do: Số quan sát (n={n}) phải lớn hơn số tham số (p={num_params}).")
    XT = tm.transpose(X)
    XTX = tm.mat_mul(XT, X)
    XTy = tm.mat_mul(XT, [[yi] for yi in y])
    beta_hat = tm.solve_linear_system(XTX, XTy) 
    y_hat = [sum(X[i][j] * beta_hat[j][0] for j in range(num_params)) for i in range(n)]
    rss = sum((y[i] - y_hat[i])**2 for i in range(n))
    sigma2 = rss / (n - num_params)
    return [b[0] for b in beta_hat], sigma2

#================================================
#       lớp hàm kiểm chứng ols_fit
#================================================
import numpy as np
# hàm để test
def ols_fit_np(X, y):
    X_np = np.array(X)
    y_np = np.array(y)

    beta_numpy, residuals, rank, s = np.linalg.lstsq(X_np, y_np, rcond=None)

    y_hat = X_np @ beta_numpy
    rss = np.sum((y_np - y_hat) ** 2)

    n = X_np.shape[0]
    p = X_np.shape[1]

    sigma2 = rss / (n - p)

    return beta_numpy, sigma2

# =========================================================
# 1. Hàm chạy so sánh OLS cho 1 test case
# =========================================================
def compare_one_case(case_name, X, y):
    beta_self, sigma2_self = ols_fit(X, y)
    beta_np, sigma2_np = ols_fit_np(X, y)

    beta_self = np.asarray(beta_self, dtype=float)
    beta_np = np.asarray(beta_np, dtype=float)

    rows = []

    for i in range(len(beta_self)):
        rows.append({
            "Case": case_name,
            "Đại lượng": f"beta_{i}",
            "Tự viết": beta_self[i],
            "NumPy": beta_np[i],
            "Sai lệch": abs(beta_self[i] - beta_np[i])
        })

    rows.append({
        "Case": case_name,
        "Đại lượng": "sigma²",
        "Tự viết": sigma2_self,
        "NumPy": sigma2_np,
        "Sai lệch": abs(sigma2_self - sigma2_np)
    })

    return rows


# =========================================================
# 2. Hàm chạy nhiều test case
# =========================================================
def compare_ols_test_cases(test_cases):
    all_rows = []

    for case_name, X, y in test_cases:
        rows = compare_one_case(case_name, X, y)
        all_rows.extend(rows)

    return pd.DataFrame(all_rows)


# =========================================================
# 3. Hàm tạo bảng riêng cho sigma²
# =========================================================
def compare_sigma2_test_cases(test_cases):
    sigma_rows = []

    for case_name, X, y in test_cases:
        _, sigma2_self = ols_fit(X, y)
        _, sigma2_np = ols_fit_np(X, y)

        sigma_rows.append({
            "Case": case_name,
            "Sigma² (Tự viết)": sigma2_self,
            "Sigma² (NumPy)": sigma2_np,
            "Sai lệch tuyệt đối": abs(sigma2_self - sigma2_np),
            "Sai lệch tương đối (%)":
                abs(sigma2_self - sigma2_np)
                / max(abs(sigma2_np), 1e-15) * 100
        })

    return pd.DataFrame(sigma_rows)


# =========================================================
# 4. Hàm hiển thị kết quả
# =========================================================
def display_ols_comparison(test_cases):
    df_compare = compare_ols_test_cases(test_cases)

    print("=== SO SÁNH KẾT QUẢ OLS TỰ VIẾT VÀ NUMPY ===")
    display(
        df_compare.style.format({
            "Tự viết": "{:.10f}",
            "NumPy": "{:.10f}",
            "Sai lệch": "{:.2e}"
        })
    )

    df_sigma = compare_sigma2_test_cases(test_cases)

    print("\n=== SO SÁNH PHƯƠNG SAI SAI SỐ (σ²) ===")
    display(
        df_sigma.style.format({
            "Sigma² (Tự viết)": "{:.10f}",
            "Sigma² (NumPy)": "{:.10f}",
            "Sai lệch tuyệt đối": "{:.2e}",
            "Sai lệch tương đối (%)": "{:.2e}"
        })
    )

    return df_compare, df_sigma




# 2. hat_matrix
def hat_matrix(X):
    XT = tm.transpose(X)
    XTX = tm.mat_mul(XT, X) 
    # Tính X * (X^T * X)^-1 thông qua việc giải hệ phương trình
    # Định nghĩa bài toán: XTX * M = XT -> M = (XTX)^-1 * XT
    try:
        M = tm.solve_linear_system(XTX, XT)
    except ValueError:
        raise ValueError("Ma trận X^T * X suy biến, không thể tính Hat Matrix.")
    H = tm.mat_mul(X, M)
    # Kiểm tra idempotent: H*H = H
    H2 = tm.mat_mul(H, H)
    is_idempotent = all(abs(H2[i][j] - H[i][j]) < 1e-9 for i in range(len(H)) for j in range(len(H[0])))
    return H, is_idempotent

#===================================
#    lớp hàm để kiểm chứng
#===================================
import numpy as np
import pandas as pd

def hat_matrix_np(X):
    X = np.asarray(X, dtype=float)
    H = X @ np.linalg.pinv(X)
    is_idempotent = np.allclose(H @ H, H, atol=1e-8)
    return H, is_idempotent

def compare_hat_matrix(X, hat_matrix_self, hat_matrix_np):
    """
    So sánh kết quả Hat Matrix tự cài đặt và NumPy.

    Parameters
    ----------
    X : array-like
        Ma trận thiết kế.
    hat_matrix_self : function
        Hàm hat_matrix tự cài đặt.
    hat_matrix_np : function
        Hàm hat_matrix dùng NumPy.

    Returns
    -------
    comparison : pandas.DataFrame
        Bảng so sánh các chỉ số sai lệch.
    """

    # Hat Matrix tự viết
    H_self, idem_self = hat_matrix_self(X)

    # Hat Matrix NumPy
    H_np, idem_np = hat_matrix_np(X)

    H_self = np.asarray(H_self, dtype=float)
    H_np = np.asarray(H_np, dtype=float)

    max_error = np.max(np.abs(H_self - H_np))
    fro_error = np.linalg.norm(H_self - H_np, ord="fro")

    norm_np = np.linalg.norm(H_np, ord="fro")
    rel_error = (
        fro_error / norm_np * 100
        if norm_np > 0
        else np.nan
    )

    comparison = pd.DataFrame([
        {
            "Đại lượng": "Max Absolute Error",
            "Tự viết": max_error,
            "NumPy": 0.0,
            "Sai lệch": max_error
        },
        {
            "Đại lượng": "Frobenius Error",
            "Tự viết": fro_error,
            "NumPy": 0.0,
            "Sai lệch": fro_error
        },
        {
            "Đại lượng": "Relative Error (%)",
            "Tự viết": rel_error,
            "NumPy": 0.0,
            "Sai lệch": rel_error
        },
        {
            "Đại lượng": "Idempotent",
            "Tự viết": idem_self,
            "NumPy": idem_np,
            "Sai lệch": "-"
        }
    ])

    return comparison

def compare_hat_matrix_cases(test_cases, hat_matrix_func, hat_matrix_np_func):
    """
    So sánh hat_matrix tự viết với hat_matrix dùng NumPy.

    Parameters
    ----------
    test_cases : list[dict]
        Danh sách các case, mỗi phần tử có dạng:
        {
            "name": "...",
            "X": np.ndarray
        }

    hat_matrix_func : callable
        Hàm tự viết, ví dụ ols.hat_matrix

    hat_matrix_np_func : callable
        Hàm NumPy, ví dụ ols.hat_matrix_np

    Returns
    -------
    pd.DataFrame
        Bảng tổng hợp kết quả so sánh.
    """

    results = []

    for case in test_cases:
        X = np.asarray(case["X"], dtype=float)

        H_numpy, idem_numpy = hat_matrix_np_func(X)

        rank_X = np.linalg.matrix_rank(X)
        n, p = X.shape

        try:
            cond_XTX = np.linalg.cond(X.T @ X)
        except Exception:
            cond_XTX = np.inf

        try:
            H_custom, idem_custom = hat_matrix_func(X)

            H_custom = np.asarray(H_custom, dtype=float)

            max_error = np.max(np.abs(H_custom - H_numpy))
            fro_error = np.linalg.norm(H_custom - H_numpy, ord="fro")

            match = np.allclose(
                H_custom,
                H_numpy,
                atol=1e-8
            )

            custom_status = "Tính được"

        except Exception:
            idem_custom = None
            max_error = None
            fro_error = None
            match = False
            custom_status = "Lỗi do XᵀX suy biến"

        results.append({
            "Case": case["name"],
            "n": n,
            "p": p,
            "rank(X)": rank_X,
            "cond(XᵀX)": cond_XTX,
            "Trạng thái hàm tự viết": custom_status,
            "Idempotent tự viết": idem_custom,
            "Idempotent NumPy": idem_numpy,
            "Max Error": max_error,
            "Frobenius Error": fro_error,
            "Khớp NumPy": match
        })

    return pd.DataFrame(results)



# 3. model_metrics 
def model_metrics(y, y_hat, num_params, alpha=0.05):
    n = len(y)
    df_model = num_params - 1  # Bậc tự do của mô hình (không tính intercept)
    df_resid = n - num_params  # Bậc tự do của sai số
    
    if df_resid <= 0:
        raise ValueError(f"Không đủ bậc tự do để tính toán metrics (n={n}, p={num_params}).")
    y_mean = sum(y) / n
    rss = sum((y[i] - y_hat[i])**2 for i in range(n))
    tss = sum((y[i] - y_mean)**2 for i in range(n))
    if tss == 0:
        r2 = float('nan')
        adj_r2 = float('nan')
        f_stat = float('nan')
        f_pvalue = float('nan')
        reject_H0 = False
        comment = "Biến phụ thuộc y là hằng số (TSS = 0). Mô hình không xác định."
    elif rss == 0:
        r2 = 1.0
        adj_r2 = 1.0
        f_stat = float('inf')
        f_pvalue = 0.0
        reject_H0 = True if df_model > 0 else False
        comment = "Mô hình khớp hoàn hảo (RSS = 0)."
    else:
        r2 = 1 - (rss / tss)
        adj_r2 = 1 - (1 - r2) * (n - 1) / df_resid
        if df_model <= 0:
            f_stat = float('nan')
            f_pvalue = float('nan')
            reject_H0 = False
            comment = "Mô hình chỉ có cột Intercept, không thể thực hiện kiểm định F."
        else:
            f_stat = ( (tss - rss) / df_model ) / (rss / df_resid)
            # Tính toán p-value cho kiểm định F (Vấn đề 2)
            f_pvalue = 1.0 - tm.f_cdf(f_stat, df_model, df_resid)
            reject_H0 = f_pvalue < alpha
            comment = "Thống kê F hoàn chỉnh."
    return {
        "RSS": rss, 
        "TSS": tss, 
        "R2": r2, 
        "Adj_R2": adj_r2, 
        "F_statistic": f_stat,
        "F_pvalue": f_pvalue,
        "F_df1 (Model)": df_model,
        "F_df2 (Resid)": df_resid,
        "F_reject_H0": reject_H0,
        "Hypothesis": "H0: Tất cả hệ số hồi quy (trừ intercept) đều bằng 0",
        "Conclusion": "Bác bỏ H0, mô hình có ý nghĩa thống kê" if reject_H0 else "Chưa đủ cơ sở bác bỏ H0",
        "Note": comment
    }

#===========================
#  lớp hàm phụ cho kiểm chứng
#===========================
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
def model_metrics_np(y, y_hat, num_params, alpha=0.05):
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)

    if y.shape != y_hat.shape:
        raise ValueError("y và y_hat phải có cùng kích thước.")

    n = len(y)
    p = num_params  # gồm cả intercept

    df_model = p - 1
    df_resid = n - p

    if df_resid <= 0:
        raise ValueError(
            f"Không đủ bậc tự do: n={n}, num_params={p}, df_resid={df_resid}."
        )

    rss = np.sum((y - y_hat) ** 2)
    tss = np.sum((y - np.mean(y)) ** 2)

    if np.isclose(tss, 0):
        r2 = np.nan
        adj_r2 = np.nan
        f_stat = np.nan
        f_pvalue = np.nan
        reject_H0 = False
        comment = "Biến phụ thuộc y là hằng số, TSS = 0 nên không tính được R2, Adj_R2 và F-test."
    else:
        r2 = 1 - rss / tss
        adj_r2 = 1 - (rss / df_resid) / (tss / (n - 1))

        if df_model <= 0:
            f_stat = np.nan
            f_pvalue = np.nan
            reject_H0 = False
            comment = "Mô hình chỉ có intercept, không có biến độc lập để kiểm định F-test."
        else:
            msr = (tss - rss) / df_model
            mse = rss / df_resid

            if np.isclose(mse, 0):
                f_stat = np.inf
                f_pvalue = 0.0
            else:
                f_stat = msr / mse
                f_pvalue = f_dist.sf(f_stat, df_model, df_resid)

            reject_H0 = f_pvalue < alpha
            comment = "Tính toán thành công."

    return {
        "RSS": rss,
        "TSS": tss,
        "R2": r2,
        "Adj_R2": adj_r2,
        "F_statistic": f_stat,
        "F_pvalue": f_pvalue,
        "F_df1 (Model)": df_model,
        "F_df2 (Resid)": df_resid,
        "F_reject_H0": reject_H0,
        "Hypothesis": "H0: Tất cả hệ số hồi quy (trừ intercept) đều bằng 0",
        "Conclusion": (
            "Bác bỏ H0, mô hình có ý nghĩa thống kê"
            if reject_H0
            else "Chưa đủ cơ sở bác bỏ H0"
        ),
        "Note": comment
    }


# =========================
# Hàm so sánh 1 test case
# =========================
def compare_model_metrics(case_name, y, y_hat, num_params, alpha=0.05):
    result_self = model_metrics(y, y_hat, num_params, alpha)
    result_np = model_metrics_np(y, y_hat, num_params, alpha)

    rows = []

    keys_to_compare = [
        "RSS",
        "TSS",
        "R2",
        "Adj_R2",
        "F_statistic",
        "F_pvalue",
        "F_df1 (Model)",
        "F_df2 (Resid)"
    ]

    for key in keys_to_compare:
        val_self = result_self[key]
        val_np = result_np[key]

        if isinstance(val_self, (int, float, np.number)) and isinstance(val_np, (int, float, np.number)):
            diff = abs(val_self - val_np) if np.isfinite(val_self) and np.isfinite(val_np) else np.nan
        else:
            diff = None

        rows.append({
            "Case": case_name,
            "Đại lượng": key,
            "Tự viết": val_self,
            "NumPy/SciPy": val_np,
            "Sai lệch": diff
        })

    rows.append({
        "Case": case_name,
        "Đại lượng": "F_reject_H0",
        "Tự viết": result_self["F_reject_H0"],
        "NumPy/SciPy": result_np["F_reject_H0"],
        "Sai lệch": result_self["F_reject_H0"] != result_np["F_reject_H0"]
    })

    return rows






# 4. coef_inference 
def coef_inference(X, y, beta_hat, sigma2, alpha=0.05):
    n, num_params = len(X), len(X[0])
    df = n - num_params
    if df <= 0:
        raise ValueError("Bậc tự do không hợp lệ (df <= 0), không thể kiểm định hệ số.")
    XTX = tm.mat_mul(tm.transpose(X), X)
    try:
        XTX_inv = tm.invert_matrix(XTX)
    except ValueError:
        raise ValueError("Ma trận X^T * X không khả nghịch, không thể tính sai số chuẩn (SE).") 
    var_beta = [[sigma2 * XTX_inv[i][j] for j in range(num_params)] for i in range(num_params)]
    # Tìm t tới hạn
    t_crit = tm.get_t_crit(alpha, df)
    inference_results = []
    for i in range(num_params):
        var_ii = var_beta[i][i]
        # Xử lý se = 0 
        se = (max(0.0, var_ii)) ** 0.5
        if se == 0:
            t_stat = float('inf') if beta_hat[i] >= 0 else float('-inf')
            p_val = 0.0
            ci_lower, ci_upper = beta_hat[i], beta_hat[i]
        else:
            t_stat = beta_hat[i] / se
            # Tính p-value 
            p_val = 2 * (1 - tm.t_cdf(abs(t_stat), df))
            ci_lower = beta_hat[i] - t_crit * se
            ci_upper = beta_hat[i] + t_crit * se
        inference_results.append({
            "Param_Index": i,
            "Coefficient": beta_hat[i],
            "Std_Err": se,
            "t_statistic": t_stat,
            "p_value": p_val,
            "Conf_Interval": (ci_lower, ci_upper),
            "Significant": p_val < alpha
        })

    return inference_results

#===========================================
# hàm bổ trợ Kiểm chứng
#===========================================
import numpy as np
import pandas as pd
from scipy import stats

def coef_inference_np(X, y, beta_hat, sigma2, alpha=0.05):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta_hat = np.asarray(beta_hat, dtype=float)

    n, p = X.shape

    if len(y) != n:
        raise ValueError("Số dòng của X phải bằng số phần tử của y.")

    if len(beta_hat) != p:
        raise ValueError("Số hệ số beta_hat phải bằng số cột của X.")

    df_resid = n - p
    if df_resid <= 0:
        raise ValueError(
            f"Không đủ bậc tự do: n={n}, p={p}, df_resid={df_resid}."
        )

    if sigma2 < 0:
        raise ValueError("sigma2 phải không âm.")

    xtx_inv = np.linalg.pinv(X.T @ X)
    var_beta = sigma2 * xtx_inv
    se_beta = np.sqrt(np.diag(var_beta))
 
    t_crit = stats.t.ppf(1 - alpha / 2, df_resid)

    results = []

    for i in range(p):
        se = se_beta[i]

        if np.isclose(se, 0):
            t_stat = np.nan
            p_val = np.nan
            ci_lower = np.nan
            ci_upper = np.nan
            significant = False
        else:
            t_stat = beta_hat[i] / se
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df_resid))

            ci_lower = beta_hat[i] - t_crit * se
            ci_upper = beta_hat[i] + t_crit * se

            significant = p_val < alpha

        results.append({
            "Param_Index": i,
            "Coefficient": beta_hat[i],
            "Std_Err": se,
            "t_statistic": t_stat,
            "p_value": p_val,
            "Conf_Interval": (ci_lower, ci_upper),
            "Significant": significant
        })

    return results


# =========================
# Hàm so sánh 1 test case
# =========================
def compare_coef_inference_one_case(case_name, X, y, alpha=0.05):
    beta_hat, sigma2 = ols_fit(X, y)

    result_self = coef_inference(X, y, beta_hat, sigma2, alpha)
    result_np = coef_inference_np(X, y, beta_hat, sigma2, alpha)

    rows = []

    for r_self, r_np in zip(result_self, result_np):
        ci_self = r_self["Conf_Interval"]
        ci_np = r_np["Conf_Interval"]

        rows.append({
            "Case": case_name,
            "Param_Index": r_self["Param_Index"],

            "Coef (Tự viết)": r_self["Coefficient"],
            "Coef (NumPy)": r_np["Coefficient"],
            "Sai lệch Coef": abs(r_self["Coefficient"] - r_np["Coefficient"]),

            "SE (Tự viết)": r_self["Std_Err"],
            "SE (NumPy)": r_np["Std_Err"],
            "Sai lệch SE": abs(r_self["Std_Err"] - r_np["Std_Err"]),

            "t (Tự viết)": r_self["t_statistic"],
            "t (NumPy)": r_np["t_statistic"],
            "Sai lệch t": abs(r_self["t_statistic"] - r_np["t_statistic"]),

            "p-value (Tự viết)": r_self["p_value"],
            "p-value (NumPy)": r_np["p_value"],
            "Sai lệch p-value": abs(r_self["p_value"] - r_np["p_value"]),

            "CI Lower (Tự viết)": ci_self[0],
            "CI Lower (NumPy)": ci_np[0],
            "Sai lệch CI Lower": abs(ci_self[0] - ci_np[0]),

            "CI Upper (Tự viết)": ci_self[1],
            "CI Upper (NumPy)": ci_np[1],
            "Sai lệch CI Upper": abs(ci_self[1] - ci_np[1]),

            "Significant (Tự viết)": r_self["Significant"],
            "Significant (NumPy)": r_np["Significant"],
            "Khớp Significant": r_self["Significant"] == r_np["Significant"]
        })

    return rows

# hàm tổng hợp hiển thị kết quả
def summarize_coef_inference_errors(df):
    summary = pd.DataFrame([
        {
            "Chỉ tiêu": "Coefficient",
            "Sai lệch lớn nhất": df["Sai lệch Coef"].max()
        },
        {
            "Chỉ tiêu": "Std Error",
            "Sai lệch lớn nhất": df["Sai lệch SE"].max()
        },
        {
            "Chỉ tiêu": "t-statistic",
            "Sai lệch lớn nhất": df["Sai lệch t"].max()
        },
        {
            "Chỉ tiêu": "p-value",
            "Sai lệch lớn nhất": df["Sai lệch p-value"].max()
        },
        {
            "Chỉ tiêu": "CI Lower",
            "Sai lệch lớn nhất": df["Sai lệch CI Lower"].max()
        },
        {
            "Chỉ tiêu": "CI Upper",
            "Sai lệch lớn nhất": df["Sai lệch CI Upper"].max()
        }
    ])

    return summary





# 5. vif 
def vif(X):
    n = len(X)
    p_orig = len(X[0])
    is_first_col_intercept = all(abs(row[0] - 1.0) < 1e-9 for row in X)
    if is_first_col_intercept:
        feature_indices = list(range(1, p_orig))
    else:
        feature_indices = list(range(0, p_orig))
    if not feature_indices:
        return [] # Không có biến độc lập nào để tính VIF ngoài intercept
    vifs = {}
    for idx in feature_indices:
        # Biến độc lập thứ idx đóng vai trò làm biến phụ thuộc tạm thời y_i
        y_i = [row[idx] for row in X]
        # X_others chứa cột Intercept (toàn 1) + tất cả các biến còn lại
        X_others = []
        for row in X:
            new_row = [1.0] 
            for j in range(len(row)):
                if j != idx and (not is_first_col_intercept or j != 0):
                    new_row.append(row[j])
            X_others.append(new_row)
        # Hồi quy y_i theo X_others
        try:
            b_i, _ = ols_fit(X_others, y_i)
            # Dự đoán
            y_i_hat = [sum(X_others[k][j] * b_i[j] for j in range(len(b_i))) for k in range(n)]
            
            y_i_mean = sum(y_i) / n
            rss_i = sum((y_i[k] - y_i_hat[k])**2 for k in range(n))
            tss_i = sum((y_i[k] - y_i_mean)**2 for k in range(n))
            if tss_i == 0:
                vif_val = float('nan') 
            elif rss_i == 0:
                vif_val = float('inf') 
            else:
                r2_i = 1.0 - (rss_i / tss_i)
                # Tránh lỗi chia cho 0 nếu R2_i vô tình bằng 1 do sai số dấu phẩy động
                vif_val = float('inf') if abs(1.0 - r2_i) < 1e-12 else 1.0 / (1.0 - r2_i)
        except ValueError:
            vif_val = float('inf')
        vifs[f"Feature_Col_{idx}"] = vif_val
    return vifs

#========================
# hàm bổ trợ kiểm chứng
#========================
from sklearn.linear_model import LinearRegression
def vif_np(X):
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X phải là ma trận 2 chiều.")

    n, p_orig = X.shape

    is_first_col_intercept = np.all(np.abs(X[:, 0] - 1.0) < 1e-9)

    if is_first_col_intercept:
        feature_indices = list(range(1, p_orig))
    else:
        feature_indices = list(range(p_orig))

    if not feature_indices:
        return {}

    vifs = {}

    for idx in feature_indices:
        y_i = X[:, idx]

        # Bỏ cột đang xét và bỏ intercept gốc nếu có
        other_indices = [
            j for j in range(p_orig)
            if j != idx and (not is_first_col_intercept or j != 0)
        ]

        X_others = X[:, other_indices]

        try:
            # LinearRegression tự thêm intercept
            model = LinearRegression(fit_intercept=True)
            model.fit(X_others, y_i)

            y_i_hat = model.predict(X_others)

            rss_i = np.sum((y_i - y_i_hat) ** 2)
            tss_i = np.sum((y_i - np.mean(y_i)) ** 2)

            if np.isclose(tss_i, 0):
                vif_val = np.nan
            elif np.isclose(rss_i, 0):
                vif_val = np.inf
            else:
                r2_i = 1.0 - rss_i / tss_i
                vif_val = np.inf if np.isclose(1.0 - r2_i, 0.0) else 1.0 / (1.0 - r2_i)

        except Exception:
            vif_val = np.inf

        vifs[f"Feature_Col_{idx}"] = float(vif_val)

    return vifs

# =========================
# Hàm so sánh 1 case
# =========================
def compare_vif_one_case(case_name, X):
    vif_self = vif(X)
    vif_lib = vif_np(X)

    # Chuẩn hóa nếu hàm tự viết trả về [] khi không có feature
    if isinstance(vif_self, list) and len(vif_self) == 0:
        vif_self = {}

    if isinstance(vif_lib, list) and len(vif_lib) == 0:
        vif_lib = {}

    rows = []

    all_keys = sorted(set(vif_self.keys()) | set(vif_lib.keys()))

    for key in all_keys:
        val_self = vif_self.get(key, np.nan)
        val_lib = vif_lib.get(key, np.nan)

        if np.isinf(val_self) and np.isinf(val_lib):
            abs_diff = 0.0
        elif np.isnan(val_self) and np.isnan(val_lib):
            abs_diff = 0.0
        else:
            abs_diff = abs(val_self - val_lib)

        rows.append({
            "Case": case_name,
            "Feature": key,
            "VIF (Tự viết)": val_self,
            "VIF (Thư viện)": val_lib,
            "Sai lệch tuyệt đối": abs_diff
        })

    return rows

# hàm tổng hợp hiển thị
def display_vif_comparison(test_cases, compare_vif_one_case, atol=1e-8):
    """
    So sánh kết quả VIF tự viết và thư viện cho nhiều test case.

    Parameters
    ----------
    test_cases : dict
        {
            "case_name": X,
            ...
        }

    compare_vif_one_case : function
        Hàm trả về list các dòng kết quả cho 1 case.

    atol : float
        Ngưỡng để kết luận khớp.
    """

    # =========================
    # Bảng chi tiết
    # =========================
    comparison_rows = []

    for case_name, X in test_cases.items():
        comparison_rows.extend(
            compare_vif_one_case(case_name, X)
        )

    df_vif = pd.DataFrame(comparison_rows)

    print("\n--- Bảng so sánh chi tiết VIF ---")

    if not df_vif.empty:
        display(
            df_vif.style.format({
                "VIF (Tự viết)": "{:.6f}",
                "VIF (Thư viện)": "{:.6f}",
                "Sai lệch tuyệt đối": "{:.2e}"
            })
        )
    else:
        print("Không có dữ liệu để hiển thị.")

    # =========================
    # Bảng tổng hợp
    # =========================
    summary_rows = []

    for case_name in test_cases.keys():

        df_case = df_vif[df_vif["Case"] == case_name]

        if df_case.empty:
            summary_rows.append({
                "Case": case_name,
                "Số feature kiểm tra": 0,
                "Sai lệch lớn nhất": 0.0,
                "Feature lệch lớn nhất": "Không có",
                "Kết luận": "Không có biến độc lập để tính VIF"
            })
            continue

        max_idx = df_case["Sai lệch tuyệt đối"].idxmax()
        max_row = df_case.loc[max_idx]

        max_diff = max_row["Sai lệch tuyệt đối"]

        summary_rows.append({
            "Case": case_name,
            "Số feature kiểm tra": len(df_case),
            "Sai lệch lớn nhất": max_diff,
            "Feature lệch lớn nhất": max_row["Feature"],
            "Kết luận": (
                "Khớp"
                if np.isclose(max_diff, 0.0, atol=atol)
                else "Có sai lệch"
            )
        })

    df_summary = pd.DataFrame(summary_rows)

    print("\n--- Bảng tổng hợp sai lệch lớn nhất ---")

    display(
        df_summary.style.format({
            "Sai lệch lớn nhất": "{:.2e}"
        })
    )

    return df_vif, df_summary
