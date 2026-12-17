"""Công cụ thống kê dùng chung, vector hoá hoàn toàn.

Ba nhóm công cụ:

1. **Funnel plot có hiệu chỉnh phân tán quá mức** (Spiegelhalter 2005,
   *Statistics in Medicine* 24:1185; Spiegelhalter 2005, *BMJ Qual Saf* 14:347).
   So sánh nhiều đơn vị (ở đây: lớp học phần) có cỡ mẫu khác nhau với một mặt
   bằng chung. Điểm then chốt: phương sai giữa các lớp **không** chỉ do nhiễu lấy
   mẫu ``v_c = sigma^2 / n_c`` - còn có khác biệt "nguyên nhân chung" giữa các
   giảng viên, đề thi, nhóm sinh viên (``tau^2``). Bỏ qua ``tau^2`` thì gần một
   nửa số lớp bị coi là "có ý nghĩa thống kê" (trên dữ liệu BTC, phương sai của
   thống kê t cũ là ~10 thay vì 1). Ta ước lượng ``tau^2`` bằng DerSimonian-Laird
   trên z đã winsor hoá để chính các lớp bất thường không thổi phồng nó, rồi
   chuẩn hoá ``z = (y - center) / sqrt(v + tau^2)``.

2. **Đa kiểm định**: Benjamini-Hochberg và kết hợp p-value Cauchy (Liu & Xie
   2020, *JASA* 115:393) - hợp lệ dưới cấu trúc phụ thuộc bất kỳ giữa các tiêu chí.

3. **Thống kê theo nhóm** bằng ``np.bincount`` (tương quan, phương sai), O(n),
   không ``groupby.apply`` - điều kiện để mở rộng tới n > 10^6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------
# Hàm dốc và đa kiểm định
# --------------------------------------------------------------------------
def soft_ramp(x: np.ndarray, knee: float, sat: float) -> np.ndarray:
    """Ánh xạ cường độ bằng chứng -> [0, 1] bằng đoạn tuyến tính có bão hoà.

    Dưới ``knee`` coi như không có bằng chứng (0); từ ``sat`` trở lên là bằng
    chứng tối đa (1). Tuyến tính thay vì sigmoid để kiểm chứng được bằng tay.
    """
    x = np.asarray(x, dtype="float64")
    out = (x - knee) / max(sat - knee, 1e-9)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """q-value Benjamini-Hochberg; giữ nguyên NaN."""
    p = np.asarray(pvals, dtype="float64")
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    out[ok] = q
    return out


def cauchy_combination(pmat: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Kết hợp nhiều p-value của cùng một đơn vị (Liu & Xie 2020).

    ``T = sum_k w_k tan((0.5 - p_k) pi)``; dưới H0, đuôi của T xấp xỉ Cauchy
    chuẩn với **mọi** cấu trúc phụ thuộc giữa các p_k - phù hợp vì các tiêu chí
    bất thường (lệch mức, tỷ lệ A, khối sát trần) tương quan mạnh với nhau.
    Bỏ qua NaN (tiêu chí không đo được) và chuẩn hoá lại trọng số theo hàng.
    """
    p = np.asarray(pmat, dtype="float64")
    if p.ndim == 1:
        p = p[:, None]
    k = p.shape[1]
    w = np.ones(k) if weights is None else np.asarray(weights, dtype="float64")
    w = np.broadcast_to(w, p.shape).copy()
    ok = ~np.isnan(p)
    w[~ok] = 0.0
    wsum = w.sum(axis=1)
    # p rất nhỏ -> tan tiến tới vô cùng; dùng xấp xỉ 1/(p*pi) như Liu & Xie đề xuất.
    pc = np.clip(np.where(ok, p, 0.5), 1e-300, 1 - 1e-16)
    t = np.where(pc < 1e-15, 1.0 / (pc * np.pi), np.tan((0.5 - pc) * np.pi))
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(wsum > 0, (w * t).sum(axis=1) / wsum, np.nan)
    out = stats.cauchy.sf(T)
    return np.where(wsum > 0, np.clip(out, 0.0, 1.0), np.nan)


# --------------------------------------------------------------------------
# Funnel plot có hiệu chỉnh phân tán quá mức
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FunnelFit:
    """Tham số hiệu chuẩn của một tiêu chí - lưu lại để chấm lớp mới (online)."""

    center: float
    tau2: float
    phi: float           # hệ số phân tán quá mức nhân tính (mean z_winsor^2)
    n_units: int

    def z(self, y: np.ndarray, v: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype="float64")
        v = np.asarray(v, dtype="float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            return (y - self.center) / np.sqrt(v + self.tau2)

    def to_dict(self) -> dict[str, float]:
        return {"center": self.center, "tau2": self.tau2, "phi": self.phi,
                "n_units": self.n_units}


def fit_funnel(
    y: np.ndarray,
    v: np.ndarray,
    *,
    winsor: float = 0.10,
    center: float | None = None,
    mask: np.ndarray | None = None,
    method: str = "mad",
) -> FunnelFit:
    """Ước lượng ``center`` và ``tau^2`` của funnel plot.

    Hai phương pháp:

    * ``"mad"`` (mặc định) - **empirical null** theo tinh thần Efron (2004,
      *JASA* 99:96): chọn ``tau^2 >= 0`` nhỏ nhất sao cho độ lệch chuẩn bền
      (1,4826 x MAD) của ``z = (y - center)/sqrt(v + tau^2)`` bằng 1. Phần thân
      phân phối định nghĩa "biến thiên nguyên nhân chung"; phần đuôi là nơi tìm
      nguyên nhân đặc biệt. Bền với cả ngoại lai lẫn phân phối lệch (tỷ lệ trượt,
      khối sát sàn) - nơi DerSimonian-Laird winsor hoá ước lượng thiếu ``tau^2``.
    * ``"dl"`` - DerSimonian-Laird trên z winsor hoá (Spiegelhalter 2005):
      ``tau^2 = max(0, (n phi - (n-1)) / (S1 - S2/S1))``, ``phi = mean(z_w^2)``.

    ``mask`` chọn các đơn vị dùng để hiệu chuẩn (ví dụ: chỉ lớp đủ lực thống kê).
    """
    y = np.asarray(y, dtype="float64")
    v = np.asarray(v, dtype="float64")
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if ok.sum() < 5:
        return FunnelFit(center=float(center or 0.0), tau2=0.0, phi=1.0, n_units=int(ok.sum()))
    yy, vv = y[ok], v[ok]
    if center is None:
        center = float(np.median(yy))
    n = len(yy)

    def robust_sd(t2: float) -> float:
        # Thang đo bền = max(MAD chuẩn hoá, phân vị 90% của |z| / 1,645). Vế thứ
        # hai bảo vệ trường hợp phân phối lệch (thân hẹp, đuôi dày - ví dụ tỷ lệ
        # trượt dồn về 0), nơi riêng MAD đánh giá thấp phân tán. Ngầm giả định
        # không quá 10% đơn vị là bất thường thật - cùng giả định với winsor 10%.
        z = (yy - center) / np.sqrt(vv + t2)
        d = np.abs(z - np.median(z))
        return max(1.4826 * float(np.median(d)), float(np.quantile(d, 0.90)) / 1.6449)

    if method == "mad":
        s0 = robust_sd(0.0)
        phi = s0**2
        if s0 <= 1.0:
            tau2 = 0.0
        else:
            lo, hi = 0.0, max(float(np.var(yy)), 1e-8)
            while robust_sd(hi) > 1.0:
                hi *= 2.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if robust_sd(mid) > 1.0:
                    lo = mid
                else:
                    hi = mid
            tau2 = hi
        return FunnelFit(center=float(center), tau2=float(tau2), phi=float(phi), n_units=n)

    w = 1.0 / vv
    z = (yy - center) / np.sqrt(vv)
    lo_q, hi_q = np.quantile(z, [winsor, 1.0 - winsor])
    zw = np.clip(z, lo_q, hi_q)
    # Hệ số nhất quán: dưới phân phối chuẩn, E[Z_winsor^2] < 1 - không hiệu chỉnh
    # thì DL winsor hoá ước lượng thiếu tau^2 ngay cả khi dữ liệu chuẩn hoàn hảo.
    a = float(stats.norm.isf(winsor))
    consistency = (1 - 2 * winsor) - 2 * a * float(stats.norm.pdf(a)) + 2 * winsor * a * a
    phi = float(np.mean(zw**2)) / consistency
    s1, s2 = float(w.sum()), float((w**2).sum())
    tau2 = max(0.0, (n * phi - (n - 1)) / max(s1 - s2 / s1, 1e-12))
    return FunnelFit(center=float(center), tau2=float(tau2), phi=phi, n_units=n)


def loo_group_offset(
    y: np.ndarray,
    course: np.ndarray,
    group: np.ndarray,
    *,
    lam: float = 2.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, float], float]:
    """Độ lệch điển hình của **chính môn đó** - leave-one-out cho từng lớp.

    BTC khuyến nghị "so sánh giữa các môn nên dựa vào độ lệch so với chính môn
    đó qua các năm": mỗi môn có phong cách chấm riêng (độ phân tán, tỷ lệ trượt,
    mức tương quan với năng lực) không phải bất thường. Offset của lớp c là
    trung bình co ngót (môn -> nhóm môn -> toàn tầng) của ``y`` trên **các lớp
    khác** cùng môn, nên một lớp không tự làm mờ tín hiệu của chính nó.

    Trả về offset từng lớp và bảng tra (đầy đủ, không LOO) để chấm lớp mới.
    """
    import pandas as pd

    yv = np.asarray(y, dtype="float64")
    use = np.isfinite(yv) if mask is None else (np.isfinite(yv) & np.asarray(mask, dtype=bool))
    crs = pd.Series(np.asarray(course, dtype=object)).astype(str)
    grp = pd.Series(np.asarray(group, dtype=object)).astype(str)
    yy = pd.Series(np.where(use, yv, np.nan))
    gv = float(np.nanmedian(yy)) if use.any() else 0.0
    g_agg = yy.groupby(grp).agg(["sum", "count"])
    g_val = (g_agg["sum"] + lam * gv) / (g_agg["count"] + lam)
    c_agg = yy.groupby(crs).agg(["sum", "count"])
    c_grp = grp.groupby(crs).first()
    prior = crs.map(c_grp).map(g_val).astype("float64").fillna(gv)
    s_c = crs.map(c_agg["sum"]).astype("float64").fillna(0.0)
    k_c = crs.map(c_agg["count"]).astype("float64").fillna(0.0)
    self_y = np.where(use, yv, 0.0)
    self_k = use.astype("float64")
    off = (s_c - self_y + lam * prior) / (k_c - self_k + lam)
    c_full = (c_agg["sum"] + lam * c_grp.map(g_val).astype("float64").fillna(gv)) / (
        c_agg["count"] + lam)
    return (off.to_numpy(dtype="float64"), {k: float(x) for k, x in c_full.items()},
            {k: float(x) for k, x in g_val.items()}, gv)


def moderated_group_tau2(
    y: np.ndarray,
    v: np.ndarray,
    course: np.ndarray,
    *,
    tau2_global: float,
    prior_df: float = 4.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Phương sai "nguyên nhân chung" **riêng từng môn**, co ngót về mức chung.

    Có môn các lớp luôn sát nhau (chung đề, chấm tập trung), có môn dao động
    nhiều. Một ``tau`` chung cho cả khoa làm lớp lệch 1 điểm ở môn "chặt" trông
    như bình thường. Ước lượng ``tau_c^2`` bằng phương pháp mô-men trên các lớp
    **khác** cùng môn (leave-one-out, để lớp bất thường không tự che mình), rồi
    co ngót theo bậc tự do như phương sai điều hoà của limma (Smyth 2004,
    *Stat. Appl. Genet. Mol. Biol.* 3:3)::

        tau_i^2 = (df_i * tau_hat_i^2 + d0 * tau_global^2) / (df_i + d0)

    Trả về ``tau^2`` cho từng đơn vị và bảng tra theo môn (đầy đủ, để chấm lớp mới).
    """
    import pandas as pd

    yv = np.asarray(y, dtype="float64")
    vv = np.asarray(v, dtype="float64")
    use = np.isfinite(yv) & np.isfinite(vv)
    if mask is not None:
        use &= np.asarray(mask, dtype=bool)
    crs = pd.Series(np.asarray(course, dtype=object)).astype(str)
    y0 = np.where(use, yv, 0.0)
    v0 = np.where(use, vv, 0.0)
    u0 = use.astype("float64")
    agg = pd.DataFrame({"c": crs, "k": u0, "s1": y0, "s2": y0 * y0, "sv": v0}).groupby("c").sum()
    k = crs.map(agg["k"]).to_numpy(dtype="float64")
    s1 = crs.map(agg["s1"]).to_numpy(dtype="float64")
    s2 = crs.map(agg["s2"]).to_numpy(dtype="float64")
    sv = crs.map(agg["sv"]).to_numpy(dtype="float64")
    # Bỏ chính đơn vị i (nếu nó được dùng để ước lượng).
    k_ = k - u0
    s1_ = s1 - y0
    s2_ = s2 - y0 * y0
    sv_ = sv - v0
    with np.errstate(invalid="ignore", divide="ignore"):
        m_ = s1_ / k_
        var_ = (s2_ - k_ * m_ * m_) / (k_ - 1.0)
        t2_hat = np.maximum(var_ - sv_ / k_, 0.0)
    df = np.maximum(k_ - 1.0, 0.0)
    t2_hat = np.where(df > 0, t2_hat, 0.0)
    tau2 = (df * t2_hat + prior_df * tau2_global) / (df + prior_df)

    with np.errstate(invalid="ignore", divide="ignore"):
        m_f = agg["s1"] / agg["k"]
        var_f = (agg["s2"] - agg["k"] * m_f * m_f) / (agg["k"] - 1.0)
        t2_f = np.maximum(var_f - agg["sv"] / agg["k"], 0.0)
    df_f = np.maximum(agg["k"] - 1.0, 0.0)
    t2_f = t2_f.where(df_f > 0, 0.0).fillna(0.0)
    table = ((df_f * t2_f + prior_df * tau2_global) / (df_f + prior_df)).to_dict()
    return tau2, {str(kk): float(vv_) for kk, vv_ in table.items()}


@dataclass(frozen=True)
class TwoGroupFit:
    """Local false discovery rate phi tham số (Efron 2004, 2007) trên z kết hợp.

    ``lfdr(z) = pi0 * f0(z) / f(z)`` với null **thực nghiệm** ``f0 = N(c0, s0^2)``
    (tâm = trung vị, thang = MAD của phần thân) và mật độ biên ``f`` ước lượng bằng
    KDE băng thông bền. ``posterior(z) = 1 - lfdr(z)`` = xác suất hậu nghiệm đơn vị
    thuộc nhóm bất thường - đây là nghĩa của Anomaly Score. Đường cong được lưu
    trên lưới (``grid_z``, ``grid_post``) để chấm đơn vị mới mà không cần dữ liệu cũ.
    """

    pi0: float
    c0: float
    s0: float
    grid_z: tuple[float, ...] = ()
    grid_post: tuple[float, ...] = ()

    def posterior(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype="float64")
        if not self.grid_z:
            return np.zeros(z.shape)
        gz = np.asarray(self.grid_z)
        gp = np.asarray(self.grid_post)
        post = np.interp(np.clip(z, gz[0], gz[-1]), gz, gp)
        return np.where(np.isfinite(z), np.clip(post, 0.0, 1.0), 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"pi0": self.pi0, "c0": self.c0, "s0": self.s0,
                "grid_z": list(self.grid_z), "grid_post": list(self.grid_post)}


def fit_two_group(z: np.ndarray, *, step: float = 0.05, z_max: float = 60.0) -> TwoGroupFit:
    """Ước lượng ``posterior(z) = 1 - lfdr(z)`` theo Efron với null thực nghiệm.

    1. Null thực nghiệm: ``c0`` = trung vị, ``s0`` = 1,4826 x MAD (phần thân).
    2. ``pi0`` = tỷ lệ quan sát trong dải trung tâm ``|z - c0| < s0`` chia cho tỷ
       lệ kỳ vọng dưới null (0,6827), chặn trong [0,5; 1].
    3. ``f`` = KDE Gauss, băng thông Silverman bền ``0,9 min(sd, IQR/1,34) n^-1/5``.
    4. ``lfdr = min(1, pi0 f0 / f)``; ép đơn điệu không tăng theo z ở phía phải
       (bằng chứng mạnh hơn không bao giờ cho xác suất thấp hơn) và = 1 ở phía
       dưới trung vị (bằng chứng yếu hơn bình thường không phải dấu hiệu bất thường).
    """
    zz = np.asarray(z, dtype="float64")
    zz = zz[np.isfinite(zz)]
    if len(zz) < 20:
        return TwoGroupFit(pi0=1.0, c0=0.0, s0=1.0, grid_z=(0.0, 10.0), grid_post=(0.0, 0.0))
    c0 = float(np.median(zz))
    s0 = max(1.4826 * float(np.median(np.abs(zz - c0))), 0.25)
    central = float(np.mean(np.abs(zz - c0) < s0))
    pi0 = float(np.clip(central / 0.6827, 0.5, 1.0))
    iqr = float(np.subtract(*np.quantile(zz, [0.75, 0.25])))
    bw = 0.9 * min(float(np.std(zz)), iqr / 1.34 if iqr > 0 else float(np.std(zz))) \
        * len(zz) ** (-0.2)
    bw = max(bw, 0.05)
    gz = np.arange(min(float(zz.min()), c0 - 5 * s0), max(float(zz.max()) + 5 * bw, z_max), step)
    # KDE theo lô để không tạo ma trận quá lớn.
    f = np.zeros(len(gz))
    for i in range(0, len(zz), 512):
        d = (gz[:, None] - zz[None, i:i + 512]) / bw
        f += np.exp(-0.5 * d * d).sum(axis=1)
    f = f / (len(zz) * bw * np.sqrt(2 * np.pi))
    f0 = stats.norm.pdf(gz, c0, s0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lfdr = np.where(f > 1e-300, pi0 * f0 / f, 0.0)
    lfdr = np.clip(lfdr, 0.0, 1.0)
    lfdr = np.where(gz <= c0, 1.0, lfdr)
    lfdr = np.minimum.accumulate(lfdr)          # không tăng theo z
    post = 1.0 - lfdr
    return TwoGroupFit(pi0=pi0, c0=c0, s0=s0, grid_z=tuple(np.round(gz, 4)),
                       grid_post=tuple(np.round(post, 6)))


def two_sided_p(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype="float64")
    return np.where(np.isfinite(z), 2.0 * stats.norm.sf(np.abs(z)), np.nan)


def one_sided_p(z: np.ndarray) -> np.ndarray:
    """P(Z >= z) - dùng cho tiêu chí chỉ có một chiều bất thường."""
    z = np.asarray(z, dtype="float64")
    return np.where(np.isfinite(z), stats.norm.sf(z), np.nan)


# --------------------------------------------------------------------------
# Thống kê theo nhóm, O(n)
# --------------------------------------------------------------------------
def group_sum(codes: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    return np.bincount(codes, weights=values, minlength=n_groups)


def group_corr(
    codes: np.ndarray, x: np.ndarray, y: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hệ số tương quan Pearson trong từng nhóm, bỏ qua cặp có NaN.

    Trả về ``(r, n)``. Dùng tổng luỹ thừa nên O(n) và chính xác tới sai số làm
    tròn (đã trừ trung bình nhóm trước khi nhân để tránh triệt tiêu số học).
    """
    ok = np.isfinite(x) & np.isfinite(y)
    c, xx, yy = codes[ok], x[ok], y[ok]
    n = np.bincount(c, minlength=n_groups).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.bincount(c, weights=xx, minlength=n_groups) / n
        my = np.bincount(c, weights=yy, minlength=n_groups) / n
        dx = xx - mx[c]
        dy = yy - my[c]
        sxy = np.bincount(c, weights=dx * dy, minlength=n_groups)
        sxx = np.bincount(c, weights=dx * dx, minlength=n_groups)
        syy = np.bincount(c, weights=dy * dy, minlength=n_groups)
        r = sxy / np.sqrt(sxx * syy)
    r = np.where((n >= 3) & (sxx > 1e-12) & (syy > 1e-12), r, np.nan)
    return np.clip(r, -1.0, 1.0), n


def group_mean_var(
    codes: np.ndarray, x: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trung bình, phương sai mẫu (ddof=1) và cỡ mẫu trong từng nhóm, bỏ NaN."""
    ok = np.isfinite(x)
    c, xx = codes[ok], x[ok]
    n = np.bincount(c, minlength=n_groups).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.bincount(c, weights=xx, minlength=n_groups) / n
        ss = np.bincount(c, weights=(xx - m[c]) ** 2, minlength=n_groups)
        var = np.where(n > 1, ss / (n - 1), np.nan)
    return m, var, n


def shrunk_hierarchical_mean(
    values: np.ndarray,
    course: np.ndarray,
    group: np.ndarray,
    *,
    lam: float = 2.0,
    global_value: float | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, float], float]:
    """Mặt bằng kỳ vọng của một đại lượng cấp lớp: môn -> nhóm môn -> toàn tầng.

    Co ngót hai tầng theo **số lớp**: môn mới chỉ có một lớp lấy mặt bằng nhóm
    môn; nhóm ít lớp lấy mặt bằng toàn tầng. Trả về giá trị kỳ vọng cho từng lớp
    và bảng tra theo môn / nhóm (để chấm lớp mới mà không cần dữ liệu gốc).
    """
    import pandas as pd

    v = pd.Series(np.asarray(values, dtype="float64"))
    crs = pd.Series(np.asarray(course, dtype=object))
    grp = pd.Series(np.asarray(group, dtype=object))
    ok = v.notna()
    gv = float(v[ok].median()) if global_value is None else float(global_value)
    g_agg = v[ok].groupby(grp[ok]).agg(["sum", "size"])
    g_val = (g_agg["sum"] + lam * gv) / (g_agg["size"] + lam)
    c_agg = pd.DataFrame({"v": v[ok], "c": crs[ok], "g": grp[ok]}).groupby("c").agg(
        s=("v", "sum"), k=("v", "size"), g=("g", "first"))
    c_prior = c_agg["g"].map(g_val).astype("float64").fillna(gv)
    c_val = (c_agg["s"] + lam * c_prior) / (c_agg["k"] + lam)
    out = crs.map(c_val).astype("float64")
    out = out.fillna(grp.map(g_val).astype("float64")).fillna(gv)
    return (out.to_numpy(), {str(k): float(x) for k, x in c_val.items()},
            {str(k): float(x) for k, x in g_val.items()}, gv)
