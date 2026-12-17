"""Giải pháp 1 - Phát hiện học phần có điểm bất thường (phiên bản 2).

Kiến trúc: **hiệu chuẩn một lần, chấm nhiều lần**
-------------------------------------------------
::

    row_predictions  ->  class_statistics  ->  calibrate  ->  score
    (dự báo từng lượt)   (quan sát + null       (tau, offset    (z, p, kết hợp Cauchy,
                          Monte Carlo)           môn, 2 nhóm)    xác suất hậu nghiệm)

``calibrate`` chạy trên toàn bộ dữ liệu lịch sử; ``AnomalyCalibration`` được lưu
lại để **chấm một lớp mới** ngay khi giảng viên nộp điểm (``scoring.score_new_class``).

1. Null có điều chỉnh rủi ro
----------------------------
Với mỗi lớp, mô phỏng phân phối điểm lớp đó **sẽ có nếu được chấm như mặt bằng
bình thường của chính môn đó**, cho đúng những sinh viên đó::

    X* = clip(round(mu + beta_năm + beta_kỳ + beta_môn + theta_i^(-c) + u_c + s_ic*e*g_c, 1), 0, 10)

* ``theta_i^(-c)``: năng lực leave-one-out; ``s_ic``: nhiễu chấm + độ bất định năng lực;
* ``e``: rút từ phân phối thực nghiệm của phần dư chuẩn hoá (giữ đuôi trái dày);
* ``u_c ~ N(0, tau_c^2)``, ``log g_c ~ N(0, tau_D,c^2)``: biến thiên **nguyên nhân
  chung** giữa các lớp *của chính môn đó* (giảng viên, đề thi khác nhau trong
  phạm vi bình thường), ước lượng riêng từng môn, co ngót về mức chung kiểu
  limma (Smyth 2004), leave-one-out để lớp bất thường không tự che mình.

Cách làm tự động tính tới cỡ lớp, thành phần năng lực, hiệu ứng trần 10 điểm,
làm tròn 0,1 - những thứ ngưỡng cố định (như "> 60% điểm A") không tính được.
Đây là "điều chỉnh rủi ro" của so sánh bệnh viện (Spiegelhalter 2005) và cách
lý thuyết đo lường mô hình hoá độ nghiêm khắc / xu hướng trung tâm của người
chấm (Myford & Wolfe 2003; Engelhard 1994).

2. Kiểm định từng tiêu chí, so với chính môn đó
-----------------------------------------------
Mỗi thống kê cho ``y = quan sát - kỳ vọng`` trừ tiếp **độ lệch điển hình của các
lớp khác cùng môn** (khuyến nghị BTC), chuẩn hoá bằng phương sai null, rồi hiệu
chuẩn empirical null (Efron 2004) để phần thân phân phối z ~ N(0, 1).

=====  ==========================================  ================================
Mã     Tiêu chí (theo đề bài)                      Hiện thực
=====  ==========================================  ================================
S1     Lệch điểm TB lớp so với mặt bằng (Z, p)     ``level``
S2     sigma -> 0, tỷ lệ A > giới hạn kiểm soát    ``dispersion``, ``a_rate``
S3     Bất tương quan với năng lực nền tảng        ``decoupling``
+      Biến dạng phân phối                         ``shape`` - sát trần/sàn, rời rạc
+      Điểm quá trình lệch điểm thi                ``component`` - gợi ý của BTC:
                                                   KTTX do GV tự chấm, thi do 2 GV
=====  ==========================================  ================================

3. Anomaly Score = xác suất hậu nghiệm
--------------------------------------
Các p-value được kết hợp bằng **Cauchy combination có trọng số** (Liu & Xie
2020, hợp lệ dưới mọi cấu trúc phụ thuộc - các tiêu chí tương quan mạnh) thành
``z_kết_hợp``. Mô hình hai nhóm (Efron 2004, empirical null) cho
``Anomaly Score = P(lớp là bất thường | bằng chứng) = 1 - local FDR``. Một tiêu chí
cực đoan tự nó đủ đẩy điểm lên (đúng tinh thần biểu đồ kiểm soát), nhiều tiêu
chí tương quan cùng bật không bị "đếm trùng".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as cfg
from .ability import AbilityFit, bipartite_components, loo_theta
from .schema import G
from .stats_utils import (
    FunnelFit,
    TwoGroupFit,
    bh_fdr,
    cauchy_combination,
    fit_funnel,
    fit_two_group,
    group_corr,
    loo_group_offset,
    moderated_group_tau2,
    one_sided_p,
    shrunk_hierarchical_mean,
    soft_ramp,
    two_sided_p,
)

log = logging.getLogger(__name__)

LABEL_INFLATION = "HIGH_INFLATION"
LABEL_STEEP = "UNUSUALLY_STEEP"
LABEL_DISTRIBUTION = "SUSPICIOUS_DISTRIBUTION"
LABEL_NORMAL = "NORMAL"
LABEL_INSUFFICIENT = "INSUFFICIENT_DATA"

SIGNALS = ("level", "dispersion", "a_rate", "decoupling", "shape", "component")
SUBSCORE_COLS = tuple(f"s_{k}" for k in SIGNALS)
#: Thống kê được mô phỏng phân phối null.
MC_STATS = ("mean", "logsd", "a", "fail", "ceil", "floor", "uniq", "skew", "fisher")
#: Tiêu chí -> thống kê funnel tương ứng.
FUNNEL_KEYS = ("level", "dispersion", "a", "fail", "ceil", "floor", "uniq", "skew",
               "decoupling", "component")
#: Tiêu chí được so với **độ lệch điển hình của các lớp khác cùng môn** (khuyến
#: nghị BTC). ``component`` đã so với mặt bằng môn ngay trong định nghĩa.
RELATIVE_KEYS = ("level", "dispersion", "a", "fail", "ceil", "floor", "uniq", "skew",
                 "decoupling")

# Tên cũ, giữ để tương thích ngược.
_soft_ramp = soft_ramp
_bh_fdr = bh_fdr


# --------------------------------------------------------------------------
# Hiệu chuẩn (lưu lại được)
# --------------------------------------------------------------------------
@dataclass(eq=False)
class AnomalyCalibration:
    """Toàn bộ tham số cần để chấm một lớp bất kỳ - kể cả lớp mới.

    ``eq=False``: so sánh theo danh tính. pandas 3 so sánh ``DataFrame.attrs`` khi
    ghép bảng; so sánh trường mảng numpy sẽ lỗi "truth value is ambiguous".
    """

    funnels: dict[str, FunnelFit]
    residual_grid: np.ndarray                  # phân vị phần dư chuẩn hoá (null Monte Carlo)
    gap_slope: float                           # độ dốc khoảng cách KTTX-Thi theo năng lực
    gap_course: dict[str, float] = field(default_factory=dict)
    gap_group: dict[str, float] = field(default_factory=dict)
    gap_global: float = 0.0
    kttx_course: dict[str, float] = field(default_factory=dict)
    exam_course: dict[str, float] = field(default_factory=dict)
    mc_replicates: int = 200
    mc_seed: int = 20260911
    #: key -> {"course": {...}, "group": {...}, "global": float}
    offsets: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Biến thiên nguyên nhân chung giữa các lớp: mức chung và bảng riêng từng môn.
    tau_level: float = 0.0
    tau_logsd: float = 0.0
    tau_level_course: dict[str, float] = field(default_factory=dict)
    tau_logsd_course: dict[str, float] = field(default_factory=dict)
    two_group: TwoGroupFit | None = None
    #: Phương sai nguyên nhân chung bổ sung theo từng tiêu chí: mức chung + bảng theo môn.
    crit_tau2_global: dict[str, float] = field(default_factory=dict)
    crit_tau2_course: dict[str, dict[str, float]] = field(default_factory=dict)

    def offset_for(self, key: str, course_id: pd.Series, group: pd.Series) -> np.ndarray:
        """Độ lệch điển hình của môn (bảng đầy đủ) - dùng khi chấm lớp mới."""
        t = self.offsets.get(key)
        if not t:
            return np.zeros(len(course_id))
        out = course_id.astype(str).map(t["course"]).astype("float64")
        out = out.fillna(group.astype(str).map(t["group"]).astype("float64"))
        return out.fillna(float(t["global"])).to_numpy()

    def tau2_for(self, kind: str, course_id: pd.Series) -> np.ndarray:
        table = self.tau_level_course if kind == "level" else self.tau_logsd_course
        glob = (self.tau_level if kind == "level" else self.tau_logsd) ** 2
        return course_id.astype(str).map(table).astype("float64").fillna(glob).to_numpy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "funnels": {k: f.to_dict() for k, f in self.funnels.items()},
            "residual_grid": self.residual_grid.tolist(),
            "gap_slope": self.gap_slope,
            "gap_course": self.gap_course, "gap_group": self.gap_group,
            "gap_global": self.gap_global,
            "kttx_course": self.kttx_course, "exam_course": self.exam_course,
            "mc_replicates": self.mc_replicates, "mc_seed": self.mc_seed,
            "offsets": self.offsets,
            "tau_level": self.tau_level, "tau_logsd": self.tau_logsd,
            "tau_level_course": self.tau_level_course,
            "tau_logsd_course": self.tau_logsd_course,
            "two_group": self.two_group.to_dict() if self.two_group else None,
            "crit_tau2_global": self.crit_tau2_global,
            "crit_tau2_course": self.crit_tau2_course,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnomalyCalibration":
        tg = d.get("two_group")
        return cls(
            funnels={k: FunnelFit(**{kk: v[kk] for kk in ("center", "tau2", "phi", "n_units")})
                     for k, v in d["funnels"].items()},
            residual_grid=np.asarray(d["residual_grid"], dtype="float64"),
            gap_slope=float(d["gap_slope"]),
            gap_course=d.get("gap_course", {}), gap_group=d.get("gap_group", {}),
            gap_global=float(d.get("gap_global", 0.0)),
            kttx_course=d.get("kttx_course", {}), exam_course=d.get("exam_course", {}),
            mc_replicates=int(d.get("mc_replicates", 200)),
            mc_seed=int(d.get("mc_seed", 20260911)),
            offsets=d.get("offsets", {}),
            tau_level=float(d.get("tau_level", 0.0)),
            tau_logsd=float(d.get("tau_logsd", 0.0)),
            tau_level_course=d.get("tau_level_course", {}),
            tau_logsd_course=d.get("tau_logsd_course", {}),
            two_group=TwoGroupFit(pi0=tg["pi0"], c0=tg["c0"], s0=tg["s0"],
                                  grid_z=tuple(tg.get("grid_z", ())),
                                  grid_post=tuple(tg.get("grid_post", ()))) if tg else None,
            crit_tau2_global=d.get("crit_tau2_global", {}),
            crit_tau2_course=d.get("crit_tau2_course", {}),
        )


# --------------------------------------------------------------------------
# Bước 1 - dự báo cấp lượt điểm
# --------------------------------------------------------------------------
def row_predictions(df: pd.DataFrame, fit: AbilityFit, *, theta_source: str = "loo") -> pd.DataFrame:
    """Điểm kỳ vọng ``x_hat`` và độ lệch chuẩn dự báo ``s`` cho từng lượt chấm được.

    ``theta_source="loo"`` (batch): năng lực leave-one-out từ chính ``df``.
    ``theta_source="fit"`` (lớp mới): năng lực đã ước lượng từ dữ liệu lịch sử -
    lớp mới chưa có trong mô hình nên đây chính là ước lượng "ngoài mẫu".
    SV hoàn toàn mới có ``theta = 0``, ``Var = sigma_theta^2``.
    """
    sc = df[df[G.is_scorable]].copy()
    s2e = fit.sigma2_e if np.isfinite(fit.sigma2_e) else fit.sigma_resid**2
    if theta_source == "fit":
        th, var, n_hist = fit.theta_posterior(sc[G.student_id].to_numpy())
        m_other = n_hist
    else:
        lt = loo_theta(df, fit).loc[sc.index]
        th = lt["theta_loo"].to_numpy()
        var = lt["theta_loo_var"].to_numpy()
        m_other = lt["m_other_courses"].to_numpy()
    base = fit.baseline(sc[G.course_id].to_numpy(), sc[G.term_index].to_numpy())
    out = pd.DataFrame({
        G.class_key: sc[G.class_key].to_numpy(),
        G.student_id: sc[G.student_id].to_numpy(),
        "x": sc[G.score_10].to_numpy(dtype="float64"),
        "baseline": base,
        "theta_loo": th,
        "m_other": m_other,
        "kttx": pd.to_numeric(sc[G.kttx], errors="coerce").to_numpy(dtype="float64"),
        "exam": pd.to_numeric(sc[G.final_exam], errors="coerce").to_numpy(dtype="float64"),
    }, index=sc.index)
    out["x_hat"] = out["baseline"] + out["theta_loo"]
    out["s_pred"] = np.sqrt(s2e + var)
    out["anchored"] = out["m_other"] >= 1
    return out


def residual_grid(pred: pd.DataFrame, n_q: int = 1001) -> np.ndarray:
    """Phân vị của phần dư chuẩn hoá ``(x - x_hat)/s`` - phân phối "nhiễu chấm" thực nghiệm."""
    u = ((pred["x"] - pred["x_hat"]) / pred["s_pred"]).to_numpy(dtype="float64")
    u = u[np.isfinite(u)]
    return np.quantile(u, np.linspace(0.0, 1.0, n_q))


# --------------------------------------------------------------------------
# Bước 2 - thống kê cấp lớp: quan sát + phân phối null Monte Carlo
# --------------------------------------------------------------------------
def _per_group_stats(codes: np.ndarray, x: np.ndarray, k: int,
                     theta: np.ndarray, anchored: np.ndarray) -> dict[str, np.ndarray]:
    """Các thống kê phân phối trong từng nhóm, cùng một công thức cho quan sát và mô phỏng."""
    n = np.bincount(codes, minlength=k).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        s1 = np.bincount(codes, weights=x, minlength=k)
        mean = s1 / n
        d = x - mean[codes]
        m2 = np.bincount(codes, weights=d * d, minlength=k) / n
        m3 = np.bincount(codes, weights=d**3, minlength=k) / n
        var1 = np.where(n > 1, m2 * n / (n - 1), np.nan)
        sd = np.sqrt(var1)
        # Độ lệch Fisher-Pearson hiệu chỉnh (như pandas.Series.skew).
        g1 = m3 / np.power(m2, 1.5)
        skew = np.where((n > 2) & (m2 > 1e-12), g1 * np.sqrt(n * (n - 1)) / (n - 2), 0.0)
        out = {
            "n": n,
            "mean": mean,
            "logsd": np.log(np.maximum(sd, 0.05)),
            "sd": sd,
            "a": np.bincount(codes, weights=(x >= cfg.A_THRESHOLD_10), minlength=k) / n,
            "fail": np.bincount(codes, weights=(x < cfg.PASS_THRESHOLD_10), minlength=k) / n,
            "ceil": np.bincount(codes, weights=(x >= cfg.CEILING_SCORE), minlength=k) / n,
            "floor": np.bincount(codes, weights=(x <= cfg.FLOOR_SCORE), minlength=k) / n,
            "skew": skew,
        }
    keys = codes.astype(np.int64) * 1001 + np.rint(x * 10).astype(np.int64)
    uk = np.unique(keys)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["uniq"] = np.bincount((uk // 1001).astype(np.intp), minlength=k) / n
    r, n_a = group_corr(codes[anchored], x[anchored], theta[anchored], k)
    out["fisher"] = np.arctanh(np.clip(r, -0.999, 0.999))
    out["n_anchor"] = n_a
    return out


def _monte_carlo_null(
    codes: np.ndarray, k: int, x_hat: np.ndarray, s_pred: np.ndarray,
    theta: np.ndarray, anchored: np.ndarray, grid: np.ndarray,
    *, replicates: int, seed: int,
    tau_level_k: np.ndarray | None = None, tau_logsd_k: np.ndarray | None = None,
    chunk: int = 25,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Trung bình và phương sai null của từng thống kê, cho từng lớp.

    ``tau_level_k`` / ``tau_logsd_k`` (độ dài k): độ lệch chuẩn của biến thiên
    nguyên nhân chung cho từng lớp. Mỗi lớp mô phỏng nhận một dịch mức và một hệ
    số giãn ngẫu nhiên; mọi thống kê dẫn xuất (tỷ lệ A, tỷ lệ trượt, khối sát
    trần/sàn...) nhờ vậy kế thừa đúng mức phân tán quá mức - kể cả các tỷ lệ dồn
    về 0 mà hiệu chỉnh funnel thông thường xử lý kém.
    """
    rng = np.random.default_rng(seed)
    r = len(x_hat)
    p_grid = np.linspace(0.0, 1.0, len(grid))
    acc = {s: [np.zeros(k), np.zeros(k), np.zeros(k)] for s in MC_STATS}
    # Giới hạn ~4 triệu giá trị mô phỏng mỗi khối để bộ nhớ không tăng theo n.
    chunk = int(max(1, min(chunk, 4_000_000 // max(r, 1))))
    for start in range(0, replicates, chunk):
        b = min(chunk, replicates - start)
        u = np.interp(rng.random((b, r)), p_grid, grid)
        shift = (rng.standard_normal((b, k)) * tau_level_k[None, :])[:, codes] \
            if tau_level_k is not None else 0.0
        gain = np.exp(rng.standard_normal((b, k)) * tau_logsd_k[None, :])[:, codes] \
            if tau_logsd_k is not None else 1.0
        xs = np.clip(np.round(x_hat[None, :] + shift + s_pred[None, :] * u * gain, 1),
                     0.0, cfg.MAX_SCORE_10)
        big_codes = (np.arange(b)[:, None] * k + codes[None, :]).ravel()
        st = _per_group_stats(big_codes, xs.ravel(), b * k, np.tile(theta, b),
                              np.tile(anchored, b))
        for s in MC_STATS:
            v = st[s].reshape(b, k)
            ok = np.isfinite(v)
            acc[s][0] += ok.sum(axis=0)
            acc[s][1] += np.where(ok, v, 0.0).sum(axis=0)
            acc[s][2] += np.where(ok, v * v, 0.0).sum(axis=0)
    out = {}
    for s, (cnt, sm, sq) in acc.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            m = sm / cnt
            var = np.where(cnt > 1, (sq - cnt * m * m) / (cnt - 1), np.nan)
        out[s] = (m, np.maximum(var, 0.0))
    return out


def common_cause_variation(
    obs: dict[str, np.ndarray], null0: dict[str, tuple[np.ndarray, np.ndarray]],
    course: np.ndarray, group: np.ndarray, n: np.ndarray, *, min_n: int, prior_df: float,
) -> dict[str, Any]:
    """Biến thiên nguyên nhân chung của mức điểm và log-sigma: mức chung + riêng từng môn.

    Ước lượng từ null *không* có hiệu ứng lớp (giai đoạn 1): phần phân tán vượt
    quá nhiễu lấy mẫu chính là biến thiên nguyên nhân chung.
    """
    power = n >= min_n
    out: dict[str, Any] = {}
    for name, stat in (("level", "mean"), ("logsd", "logsd")):
        y = obs[stat] - null0[stat][0]
        v = np.maximum(null0[stat][1], 1e-6)
        y = y - loo_group_offset(y, course, group, mask=power)[0]
        glob = fit_funnel(y, v, mask=power)
        t2, table = moderated_group_tau2(y, v, course, tau2_global=glob.tau2,
                                         prior_df=prior_df, mask=power)
        out[f"tau2_{name}_k"] = t2
        out[f"tau_{name}"] = float(np.sqrt(glob.tau2))
        out[f"tau_{name}_course"] = table
    return out


def gap_slope(pred: pd.DataFrame) -> float:
    """Độ dốc *trong lớp* của (KTTX - Thi) theo năng lực LOO.

    SV yếu thường có khoảng cách quá trình-thi lớn hơn (điểm quá trình bị nén ở
    mức cao, điểm thi mới phân hoá). Ước lượng "within" (khử trung bình lớp).
    """
    p = pred[np.isfinite(pred["kttx"]) & np.isfinite(pred["exam"]) & pred["anchored"]]
    if len(p) < 50:
        return 0.0
    g = p["kttx"] - p["exam"]
    t = p["theta_loo"]
    gd = g - g.groupby(p[G.class_key]).transform("mean")
    td = t - t.groupby(p[G.class_key]).transform("mean")
    den = float((td * td).sum())
    return float((gd * td).sum() / den) if den > 1e-9 else 0.0


def class_statistics(
    df: pd.DataFrame,
    fit: AbilityFit,
    *,
    calib: AnomalyCalibration | None = None,
    class_prof: pd.DataFrame | None = None,
    config: cfg.AnomalyConfig | None = None,
    pred: pd.DataFrame | None = None,
    theta_source: str = "loo",
) -> pd.DataFrame:
    """Thống kê quan sát và phân phối null cho từng lớp học phần.

    ``calib=None`` (batch): ước lượng phân phối nhiễu, độ dốc thành phần và biến
    thiên nguyên nhân chung từ chính ``df``. Có ``calib`` (chấm lớp mới): dùng
    tham số đã hiệu chuẩn, không cần dữ liệu lịch sử.
    """
    config = config or cfg.DEFAULT_CONFIG.anomaly
    pred = row_predictions(df, fit, theta_source=theta_source) if pred is None else pred
    if class_prof is None:
        from .preprocess import class_profile
        class_prof = class_profile(df)

    cats = pd.Categorical(pred[G.class_key])
    classes = cats.categories
    codes = cats.codes.astype(np.intp)
    k = len(classes)
    prof_i = class_prof.set_index(G.class_key).reindex(classes)
    course = prof_i["course_id"].astype(str)
    group = prof_i["course_group"].astype(str)
    x = pred["x"].to_numpy(dtype="float64")
    theta = pred["theta_loo"].to_numpy(dtype="float64")
    anchored = pred["anchored"].to_numpy(dtype=bool)
    x_hat = pred["x_hat"].to_numpy(dtype="float64")
    s_pred = pred["s_pred"].to_numpy(dtype="float64")

    obs = _per_group_stats(codes, x, k, theta, anchored)
    if calib is None:
        grid = residual_grid(pred)
        slope = gap_slope(pred)
        # Giai đoạn 1: null chỉ có nhiễu lấy mẫu -> biến thiên nguyên nhân chung.
        null0 = _monte_carlo_null(codes, k, x_hat, s_pred, theta, anchored, grid,
                                  replicates=max(config.mc_replicates // 2, 50),
                                  seed=config.mc_seed + 1)
        cc = common_cause_variation(obs, null0, course.to_numpy(), group.to_numpy(), obs["n"],
                                    min_n=config.min_class_size,
                                    prior_df=config.tau_prior_df)
        t2_level, t2_logsd = cc["tau2_level_k"], cc["tau2_logsd_k"]
    else:
        grid, slope = calib.residual_grid, calib.gap_slope
        cc = {"tau_level": calib.tau_level, "tau_logsd": calib.tau_logsd,
              "tau_level_course": calib.tau_level_course,
              "tau_logsd_course": calib.tau_logsd_course}
        t2_level = calib.tau2_for("level", course)
        t2_logsd = calib.tau2_for("logsd", course)

    # Giai đoạn 2: null gồm cả biến thiên nguyên nhân chung của chính môn đó.
    null = _monte_carlo_null(
        codes, k, x_hat, s_pred, theta, anchored, grid,
        replicates=config.mc_replicates, seed=config.mc_seed,
        tau_level_k=np.sqrt(t2_level), tau_logsd_k=np.sqrt(t2_logsd),
    )

    st = pd.DataFrame(index=pd.Index(classes, name=G.class_key))
    st["n_model"] = obs["n"]
    st["n_anchor"] = obs["n_anchor"]
    st["tau_level_class"] = np.sqrt(t2_level)
    st["expected_mean"] = null["mean"][0]
    st["expected_sd"] = np.exp(null["logsd"][0])
    st["expected_a_rate"] = null["a"][0]
    st["expected_fail_rate"] = null["fail"][0]
    st["expected_ceiling_mass"] = null["ceil"][0]
    st["expected_floor_mass"] = null["floor"][0]
    st["ability_corr"] = np.tanh(obs["fisher"])
    st["expected_ability_corr"] = np.tanh(null["fisher"][0])
    for key, s in (("level", "mean"), ("dispersion", "logsd"), ("a", "a"), ("fail", "fail"),
                   ("ceil", "ceil"), ("floor", "floor"), ("uniq", "uniq"), ("skew", "skew"),
                   ("decoupling", "fisher")):
        st[f"y_{key}"] = obs[s] - null[s][0]
        st[f"v_{key}"] = np.maximum(null[s][1], 1e-6)
    measurable = obs["n_anchor"] >= config.min_anchor_students
    st.loc[~measurable, ["y_decoupling", "v_decoupling"]] = np.nan
    st["ability_corr_measurable"] = measurable

    # --- Thành phần quá trình vs thi (thống kê trực tiếp) -------------------
    st["gap_adj_mean"] = np.nan
    st["gap_adj_var"] = np.nan
    comp = pred[np.isfinite(pred["kttx"]) & np.isfinite(pred["exam"])]
    if len(comp):
        ccodes = pd.Categorical(comp[G.class_key], categories=classes).codes.astype(np.intp)
        gadj = (comp["kttx"] - comp["exam"] - slope * comp["theta_loo"]).to_numpy()
        n_g = np.bincount(ccodes, minlength=k).astype("float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            mg = np.bincount(ccodes, weights=gadj, minlength=k) / n_g
            vg = np.bincount(ccodes, weights=(gadj - mg[ccodes]) ** 2, minlength=k) / (n_g - 1)
        st["gap_adj_mean"] = mg
        st["gap_adj_var"] = vg

    st = class_prof.set_index(G.class_key).join(st, how="left").reset_index()
    st.attrs["residual_grid"] = tuple(float(v) for v in grid)
    st.attrs["gap_slope"] = slope
    st.attrs["common_cause"] = {k_: v for k_, v in cc.items() if not k_.startswith("tau2_")}
    return st


# --------------------------------------------------------------------------
# Bước 3 - p-value từng tiêu chí (dùng chung cho hiệu chuẩn và chấm)
# --------------------------------------------------------------------------
def _component_xy(out: pd.DataFrame, gap_course: dict, gap_group: dict, gap_global: float,
                  min_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    has = out["n_components"].fillna(0).to_numpy() >= min_n
    exp_gap = out["course_id"].astype(str).map(gap_course).astype("float64")
    exp_gap = exp_gap.fillna(out["course_group"].astype(str).map(gap_group).astype("float64"))
    exp_gap = exp_gap.fillna(gap_global).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(has, out["gap_adj_mean"].to_numpy(dtype="float64") - exp_gap, np.nan)
        v = out["gap_adj_var"].to_numpy(dtype="float64") / out["n_components"].to_numpy()
    return y, v, exp_gap


def _apply_offsets(out: pd.DataFrame, calib: AnomalyCalibration | None,
                   config: cfg.AnomalyConfig, loo: bool) -> pd.DataFrame:
    power = out["n"].to_numpy() >= config.min_class_size
    for key in RELATIVE_KEYS:
        if loo or calib is None:
            off = loo_group_offset(out[f"y_{key}"].to_numpy(dtype="float64"),
                                   out["course_id"].to_numpy(), out["course_group"].to_numpy(),
                                   mask=power)[0]
        else:
            off = calib.offset_for(key, out["course_id"], out["course_group"])
        out[f"off_{key}"] = off
        out[f"y_{key}"] = out[f"y_{key}"] - off
    return out


def _effective_variance(out: pd.DataFrame, tau2_global: dict[str, float],
                        tau2_course: dict[str, dict[str, float]] | None,
                        config: cfg.AnomalyConfig, loo: bool) -> pd.DataFrame:
    """``v_eff = v + tau^2_{tiêu chí, môn}``: biến thiên nguyên nhân chung riêng từng môn.

    Batch: ước lượng leave-one-out trên các lớp khác cùng môn. Lớp mới: tra bảng.
    """
    power = out["n"].to_numpy() >= config.min_class_size
    course = out["course_id"].astype(str)
    for key in FUNNEL_KEYS:
        if not config.criterion_course_variance:
            out[f"t2_{key}"] = 0.0
            out[f"veff_{key}"] = out[f"v_{key}"]
            continue
        g2 = float(tau2_global.get(key, 0.0))
        if loo or tau2_course is None:
            t2, _ = moderated_group_tau2(out[f"y_{key}"].to_numpy(dtype="float64"),
                                         out[f"v_{key}"].to_numpy(dtype="float64"),
                                         course.to_numpy(), tau2_global=g2,
                                         prior_df=config.tau_prior_df, mask=power)
        else:
            t2 = course.map(tau2_course.get(key, {})).astype("float64").fillna(g2).to_numpy()
        out[f"t2_{key}"] = t2
        out[f"veff_{key}"] = out[f"v_{key}"] + t2
    return out


def _criterion_pvalues(out: pd.DataFrame, funnels: dict[str, FunnelFit]) -> pd.DataFrame:
    for key in FUNNEL_KEYS:
        out[f"z_{key}"] = funnels[key].z(out[f"y_{key}"], out[f"veff_{key}"])
    return _criterion_pvalues_from_z(out)


def _criterion_pvalues_from_z(out: pd.DataFrame) -> pd.DataFrame:
    out["level_p"] = two_sided_p(out["z_level"])
    out["a_rate_p"] = np.minimum(1.0, 2.0 * np.fmin(one_sided_p(out["z_a"]),
                                                    one_sided_p(out["z_fail"])))
    out["dispersion_p"] = two_sided_p(out["z_dispersion"])
    out["decoupling_p"] = one_sided_p(-out["z_decoupling"])
    out["shape_p"] = cauchy_combination(np.column_stack([
        two_sided_p(out["z_ceil"]), two_sided_p(out["z_floor"]),
        one_sided_p(-out["z_uniq"]), two_sided_p(out["z_skew"])]))
    out["component_p"] = two_sided_p(out["z_component"])
    return out


def _combined(out: pd.DataFrame, config: cfg.AnomalyConfig) -> tuple[np.ndarray, np.ndarray]:
    pm = out[[f"{k}_p" for k in SIGNALS]].to_numpy(dtype="float64")
    w = np.array([config.weights[k] for k in SIGNALS], dtype="float64")
    p = cauchy_combination(pm, w)
    z = sps.norm.isf(np.clip(p, 1e-300, 1.0 - 1e-16))
    return p, np.where(np.isfinite(p), z, np.nan)


def _component_columns(out: pd.DataFrame, calib_tables: tuple, config: cfg.AnomalyConfig,
                       loo: bool) -> pd.DataFrame:
    """Gắn ``y_component``/``v_component``/``expected_gap`` (LOO ở batch, tra bảng khi online)."""
    gap_course, gap_group, gap_global = calib_tables
    power = out["n"].to_numpy() >= config.min_class_size
    has = out["n_components"].fillna(0).to_numpy() >= config.min_anchor_students
    y, v, exp_gap = _component_xy(out, gap_course, gap_group, gap_global,
                                  config.min_anchor_students)
    if loo:
        gap_vals = np.where(has, out["gap_adj_mean"].to_numpy(dtype="float64"), np.nan)
        exp_gap = loo_group_offset(gap_vals, out["course_id"].to_numpy(),
                                   out["course_group"].to_numpy(), mask=power & has)[0]
        y = gap_vals - exp_gap
    out["expected_gap"] = exp_gap
    out["y_component"] = y
    out["v_component"] = v
    return out


# --------------------------------------------------------------------------
# Bước 4 - hiệu chuẩn
# --------------------------------------------------------------------------
def calibrate(st: pd.DataFrame, *, config: cfg.AnomalyConfig | None = None) -> AnomalyCalibration:
    """Ước lượng mọi tham số cần để chấm: funnel, mặt bằng của môn, mô hình 2 nhóm."""
    config = config or cfg.DEFAULT_CONFIG.anomaly
    out = st.copy()
    power = out["n"].to_numpy() >= config.min_class_size
    course = out["course_id"].to_numpy()
    group = out["course_group"].to_numpy()

    has_comp = out["n_components"].fillna(0).to_numpy() >= config.min_anchor_students
    gap_vals = np.where(has_comp, out["gap_adj_mean"].to_numpy(dtype="float64"), np.nan)
    _, gap_course, gap_group, gap_global = shrunk_hierarchical_mean(gap_vals, course, group)
    _, kttx_course, _, _ = shrunk_hierarchical_mean(
        np.where(has_comp, out["kttx_mean"], np.nan), course, group)
    _, exam_course, _, _ = shrunk_hierarchical_mean(
        np.where(has_comp, out["exam_mean"], np.nan), course, group)
    out = _component_columns(out, (gap_course, gap_group, gap_global), config, loo=True)

    offsets: dict[str, dict[str, Any]] = {}
    for key in RELATIVE_KEYS:
        y = out[f"y_{key}"].to_numpy(dtype="float64")
        _, ctab, gtab, gglob = loo_group_offset(y, course, group, mask=power)
        offsets[key] = {"course": ctab, "group": gtab, "global": gglob}
    out = _apply_offsets(out, None, config, loo=True)

    # (a) phân tán chung theo tiêu chí; (b) phần riêng của từng môn (co ngót, LOO);
    # (c) funnel cuối trên phương sai hiệu dụng - hiệu chuẩn phần dư còn lại.
    crit_g2 = {key: fit_funnel(out[f"y_{key}"].to_numpy(dtype="float64"),
                               out[f"v_{key}"].to_numpy(dtype="float64"), mask=power).tau2
               for key in FUNNEL_KEYS}
    crit_course: dict[str, dict[str, float]] = {}
    for key in FUNNEL_KEYS:
        _, crit_course[key] = moderated_group_tau2(
            out[f"y_{key}"].to_numpy(dtype="float64"), out[f"v_{key}"].to_numpy(dtype="float64"),
            out["course_id"].astype(str).to_numpy(), tau2_global=crit_g2[key],
            prior_df=config.tau_prior_df, mask=power)
    out = _effective_variance(out, crit_g2, None, config, loo=True)
    funnels = {key: fit_funnel(out[f"y_{key}"].to_numpy(dtype="float64"),
                               out[f"veff_{key}"].to_numpy(dtype="float64"), mask=power)
               for key in FUNNEL_KEYS}
    out = _criterion_pvalues(out, funnels)
    _, zc = _combined(out, config)
    two = fit_two_group(zc[power & np.isfinite(zc)])

    cc = st.attrs.get("common_cause", {})
    calib = AnomalyCalibration(
        funnels=funnels,
        residual_grid=np.asarray(st.attrs.get("residual_grid", np.zeros(3)), dtype="float64"),
        gap_slope=float(st.attrs.get("gap_slope", 0.0)),
        gap_course=gap_course, gap_group=gap_group, gap_global=gap_global,
        kttx_course=kttx_course, exam_course=exam_course,
        mc_replicates=config.mc_replicates, mc_seed=config.mc_seed,
        offsets=offsets,
        tau_level=float(cc.get("tau_level", 0.0)), tau_logsd=float(cc.get("tau_logsd", 0.0)),
        tau_level_course=cc.get("tau_level_course", {}),
        tau_logsd_course=cc.get("tau_logsd_course", {}),
        two_group=two,
        crit_tau2_global=crit_g2, crit_tau2_course=crit_course,
    )
    tl = np.sqrt(np.array(list(calib.tau_level_course.values()) or [0.0]))
    log.info(
        "Giải pháp 1 - hiệu chuẩn: tau_mức chung=%.3f (theo môn: trung vị %.3f, %.3f-%.3f) | "
        "tau_log_sigma=%.3f | local FDR: pi0=%.3f, null thực nghiệm N(%.2f, %.2f), "
        "P(bất thường) đạt 0,5 tại z=%.2f",
        calib.tau_level, float(np.median(tl)), float(tl.min()), float(tl.max()),
        calib.tau_logsd, two.pi0, two.c0, two.s0, _z_at(two, 0.5),
    )
    return calib


def _z_at(two: TwoGroupFit, prob: float) -> float:
    gz, gp = np.asarray(two.grid_z), np.asarray(two.grid_post)
    idx = np.flatnonzero(gp >= prob)
    return float(gz[idx[0]]) if len(idx) else float("nan")


# --------------------------------------------------------------------------
# Bước 5 - chấm điểm
# --------------------------------------------------------------------------
def score(
    st: pd.DataFrame,
    calib: AnomalyCalibration,
    *,
    config: cfg.AnomalyConfig | None = None,
    lambda_class: float = 0.0,
    loo_offsets: bool = True,
) -> pd.DataFrame:
    """z, p từng tiêu chí -> kết hợp -> Anomaly Score, nhãn, bằng chứng.

    ``loo_offsets=True`` (batch): mặt bằng của môn tính trên các lớp *khác* cùng
    môn. ``False`` (chấm lớp mới): tra bảng đã hiệu chuẩn.
    """
    config = config or cfg.DEFAULT_CONFIG.anomaly
    out = st.copy()

    def ramp_z(z) -> np.ndarray:
        return soft_ramp(np.asarray(z, dtype="float64"), config.z_knee, config.z_sat)

    def R(name: str, values) -> np.ndarray:
        knee, sat = config.ramps[name]
        return soft_ramp(np.asarray(values, dtype="float64"), knee, sat)

    has_comp = out["n_components"].fillna(0).to_numpy() >= config.min_anchor_students
    out = _component_columns(out, (calib.gap_course, calib.gap_group, calib.gap_global),
                             config, loo=loo_offsets)
    out["kttx_dev"] = out["kttx_mean"] - out["course_id"].astype(str).map(
        calib.kttx_course).astype("float64")
    out["exam_dev"] = out["exam_mean"] - out["course_id"].astype(str).map(
        calib.exam_course).astype("float64")

    out = _apply_offsets(out, calib, config, loo=loo_offsets)
    # Kỳ vọng hiển thị cho người đọc = kỳ vọng mô phỏng + độ lệch điển hình của môn.
    out["expected_mean"] = out["expected_mean"] + out["off_level"]
    out["expected_sd"] = out["expected_sd"] * np.exp(out["off_dispersion"])
    for key, col in (("a", "expected_a_rate"), ("fail", "expected_fail_rate"),
                     ("ceil", "expected_ceiling_mass"), ("floor", "expected_floor_mass")):
        out[col] = (out[col] + out[f"off_{key}"]).clip(0.0, 1.0)
    out["expected_ability_corr"] = np.tanh(
        np.arctanh(out["expected_ability_corr"].clip(-0.999, 0.999)) + out["off_decoupling"])

    out = _effective_variance(out, calib.crit_tau2_global,
                              None if loo_offsets else calib.crit_tau2_course, config,
                              loo=loo_offsets)
    out = _criterion_pvalues(out, calib.funnels)
    # Lớp quá nhỏ: các thống kê hình dạng/phân tán suy biến (1 SV có sigma = 0) -
    # không coi là bằng chứng.
    tiny = out["n"].to_numpy() < config.tiny_class_size
    for key in ("dispersion", "a", "fail", "ceil", "floor", "uniq", "skew", "decoupling",
                "component"):
        out.loc[tiny, f"z_{key}"] = np.nan
    out = _criterion_pvalues_from_z(out)
    for k in SIGNALS:
        out[f"{k}_q"] = bh_fdr(out[f"{k}_p"].to_numpy(dtype="float64"))
    out["level_q_bh"] = out["level_q"]                 # tên cũ cho dashboard / API
    out["level_t"] = out["z_level"]
    out["combined_p"], out["combined_z"] = _combined(out, config)
    out["combined_q"] = bh_fdr(out["combined_p"].to_numpy(dtype="float64"))

    # --- Điểm thành phần (cường độ bằng chứng từng tiêu chí, để giải thích) --
    out["s_level"] = ramp_z(np.abs(out["z_level"]))
    hard_sigma = np.where(out["sd_score"].to_numpy() < config.sigma_critical,
                          config.sigma_critical_evidence, 0.0)
    out["s_dispersion_stat"] = ramp_z(-out["z_dispersion"])
    out["s_dispersion"] = np.maximum.reduce([
        out["s_dispersion_stat"], 0.6 * ramp_z(out["z_dispersion"]), hard_sigma])
    out["s_a_rate_high"] = np.maximum(
        R("a_rate_absolute", out["a_rate"] - config.a_rate_control), ramp_z(out["z_a"]))
    out["s_a_rate_low"] = np.maximum(
        R("fail_rate_absolute", out["fail_rate"] - config.fail_rate_control),
        ramp_z(out["z_fail"]))
    out["s_a_rate_deficit"] = (ramp_z(-out["z_a"]) if config.a_rate_deficit_signal
                               else np.zeros(len(out)))
    out["s_a_rate_low"] = np.maximum(out["s_a_rate_low"], out["s_a_rate_deficit"])
    out = out.copy()   # gom khối bộ nhớ (tránh PerformanceWarning phân mảnh)
    out["s_a_rate"] = np.maximum(out["s_a_rate_high"], out["s_a_rate_low"])
    out["s_a_rate_stat"] = ramp_z(out["z_a"])
    out["s_decoupling"] = np.where(out["ability_corr_measurable"],
                                   ramp_z(-out["z_decoupling"]), 0.0)
    out["s_ceiling"] = np.maximum(
        R("ceiling", out["ceiling_mass"] - config.ceiling_mass_control), ramp_z(out["z_ceil"]))
    out["s_floor"] = np.maximum(
        R("floor", out["floor_mass"] - config.floor_mass_control), ramp_z(out["z_floor"]))
    tail = np.maximum(out["s_ceiling"], out["s_floor"])
    discrete = np.maximum(
        R("discreteness", config.discreteness_control - out["entropy_scores"]),
        ramp_z(-out["z_uniq"]))
    skewness = ramp_z(np.abs(out["z_skew"]))
    a, b, c = config.shape_mix
    out["s_shape"] = np.clip(np.maximum(a * tail + b * discrete + c * skewness,
                                        config.shape_tail_alone * tail), 0, 1)
    out["s_component"] = np.where(has_comp, ramp_z(np.abs(out["z_component"])), 0.0)
    out["n_signals_active"] = sum((out[c_] >= config.subscore_active_threshold).astype(int)
                                  for c_ in SUBSCORE_COLS)
    out = out.copy()   # gom các cột vừa thêm thành khối liền (tránh phân mảnh bộ nhớ)
    # Quy tắc nghiệp vụ tuyệt đối của đề bài - hiển thị để tham chiếu, không quyết định điểm.
    out["rule_a_rate_over_control"] = out["a_rate"] > config.a_rate_control
    out["rule_sigma_collapse"] = out["sd_score"] < config.sigma_critical

    # --- Anomaly Score ------------------------------------------------------
    pm = out[[f"{k}_p" for k in SIGNALS]].to_numpy(dtype="float64")
    pm_inf = np.where(np.isfinite(pm), pm, np.inf)
    any_p = np.isfinite(pm).any(axis=1)
    out["dominant_criterion"] = np.where(
        any_p, np.array(SIGNALS, dtype=object)[np.argmin(pm_inf, axis=1)], "")
    tg = calib.two_group or fit_two_group(out["combined_z"].to_numpy(dtype="float64"))
    # Xác suất hậu nghiệm lớp là bất thường (1 - local FDR, Efron) - luôn được báo cáo.
    out["anomaly_probability"] = tg.posterior(out["combined_z"].to_numpy(dtype="float64")).round(4)
    if config.score_method == "weighted":
        out["anomaly_score_raw"] = _weighted_score(out, config, has_comp)
    else:
        out["anomaly_score_raw"] = out["anomaly_probability"]
    out["anomaly_score"] = out["anomaly_score_raw"].round(4)

    # --- Lực thống kê ------------------------------------------------------
    out["has_power"] = out["n"] >= config.min_class_size
    out.loc[~out["has_power"], "anomaly_score"] = (
        out.loc[~out["has_power"], "anomaly_score"] * config.low_power_discount).round(4)
    # Lớp dưới ``tiny_class_size`` SV chỉ được báo INSUFFICIENT_DATA, không vào danh sách gắn cờ.
    out.loc[tiny, "anomaly_score"] = np.minimum(out.loc[tiny, "anomaly_score"],
                                                config.score_flag - 0.01).round(4)
    flagged = out["anomaly_score"] >= config.score_flag
    out["single_criterion_trigger"] = np.where(flagged, out["dominant_criterion"], "")

    # --- Độ dễ bất thường ước lượng (dùng cho hiệu chỉnh) ------------------
    # Lệch mức so với kỳ vọng VÀ so với các lớp khác cùng môn, co ngót nhẹ theo
    # cỡ lớp đúng như hệ số co ngót lớp của mô hình năng lực.
    n_arr = out["n"].to_numpy(dtype="float64")
    shrink = n_arr / (n_arr + max(lambda_class, 0.0))
    out["level_dev"] = out["y_level"] - calib.funnels["level"].center
    out["resid_leniency"] = out["level_dev"] * shrink
    out["level_se"] = np.sqrt(out["v_level"] + calib.funnels["level"].tau2)
    out["sigma_expected"] = out["expected_sd"]
    out["sigma_ratio"] = out["sd_score"] / out["expected_sd"].replace(0, np.nan)
    out["a_rate_expected"] = out["expected_a_rate"]
    out["fail_rate_expected"] = out["expected_fail_rate"]

    out["anomaly_label"] = _assign_labels(out, config)
    out["severity"] = np.select(
        [out["anomaly_score"] >= config.score_critical, flagged],
        ["CRITICAL", "WATCH"], default="OK",
    )
    out["component_driver"] = _component_driver(out)
    out["evidence"] = _build_evidence(out, config)

    out = (
        out.assign(_m=out["combined_z"].fillna(-np.inf))
        .sort_values(["anomaly_score", "_m", "n"], ascending=False, kind="mergesort")
        .drop(columns="_m")
        .reset_index(drop=True)
    )
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def _weighted_score(out: pd.DataFrame, config: cfg.AnomalyConfig, has_comp: np.ndarray) -> np.ndarray:
    """Phương án cũ (để so sánh): trung bình có trọng số + cộng hưởng + sàn một tiêu chí."""
    avail = {
        "level": np.isfinite(out["z_level"].to_numpy()),
        "dispersion": np.isfinite(out["z_dispersion"].to_numpy()),
        "a_rate": np.ones(len(out), dtype=bool),
        "decoupling": out["ability_corr_measurable"].to_numpy(dtype=bool),
        "shape": np.ones(len(out), dtype=bool),
        "component": has_comp & np.isfinite(out["z_component"].to_numpy()),
    }
    w = config.weights
    num = sum(np.where(avail[k], out[f"s_{k}"], 0.0) * w[k] for k in SIGNALS)
    den = sum(np.where(avail[k], w[k], 0.0) for k in SIGNALS)
    raw = np.clip(num / np.maximum(den, 1e-9), 0, 1)
    combined = np.clip(raw * (1.0 + config.resonance_bonus_per_signal
                              * np.maximum(out["n_signals_active"] - 1, 0)), 0, 1)
    floor_score = np.zeros(len(out))
    for k in config.single_criterion_signals:
        col = {"a_rate": "s_a_rate_stat", "dispersion": "s_dispersion_stat"}.get(k, f"s_{k}")
        sk = out[col].to_numpy(dtype="float64")
        qk = out[f"{k}_q"].fillna(1.0).to_numpy(dtype="float64")
        ok = (sk >= config.single_criterion_min_evidence) & (qk < config.single_criterion_max_q)
        floor_score = np.maximum(floor_score, np.where(ok, sk * config.single_criterion_weight, 0))
    return np.maximum(combined, floor_score)


def _assign_labels(out: pd.DataFrame, config: cfg.AnomalyConfig) -> np.ndarray:
    """Nhãn theo hướng lệch mức khi lệch mức là bằng chứng đáng kể; còn lại là phân phối."""
    score_ = out["anomaly_score"].to_numpy()
    y = out["y_level"].to_numpy()
    p_lvl = out["level_p"].fillna(1.0).to_numpy()
    z_a = out["z_a"].fillna(0.0).to_numpy()
    z_f = out["z_fail"].fillna(0.0).to_numpy()
    flagged = score_ >= config.score_flag
    tiny = out["n"].to_numpy() < config.tiny_class_size
    # Hướng lệch: mức điểm lệch có ý nghĩa và đủ lớn về nghiệp vụ, HOẶC tỷ lệ A /
    # tỷ lệ trượt vượt kỳ vọng rõ rệt cùng chiều với mức điểm.
    sig = (p_lvl <= config.level_label_max_p) & (np.abs(y) >= config.level_label_min_dev)
    up = flagged & (y > 0) & (sig | (z_a >= config.direction_rate_z))
    if config.a_rate_deficit_signal:
        z_f = np.maximum(z_f, -z_a)
    down = flagged & (y < 0) & (sig | (z_f >= config.direction_rate_z))
    labels = np.full(len(out), LABEL_NORMAL, dtype=object)
    labels = np.where(flagged, LABEL_DISTRIBUTION, labels)
    labels = np.where(up, LABEL_INFLATION, labels)
    labels = np.where(down, LABEL_STEEP, labels)
    labels = np.where(tiny, LABEL_INSUFFICIENT, labels)
    return labels


def _component_driver(out: pd.DataFrame) -> np.ndarray:
    """Lạm phát nằm ở thành phần nào: quá trình (GV tự chấm), thi (2 GV chấm), hay cả hai."""
    k = out["kttx_dev"].to_numpy(dtype="float64")
    e = out["exam_dev"].to_numpy(dtype="float64")
    lvl = out["y_level"].to_numpy(dtype="float64")
    thr = 0.5
    res = np.full(len(out), "", dtype=object)
    up = lvl > 0
    res = np.where(up & (k > thr) & (e > thr), "CẢ QUÁ TRÌNH VÀ THI", res)
    res = np.where(up & (k > thr) & ~(e > thr), "QUÁ TRÌNH", res)
    res = np.where(up & ~(k > thr) & (e > thr), "THI", res)
    dn = lvl < 0
    res = np.where(dn & (k < -thr) & (e < -thr), "CẢ QUÁ TRÌNH VÀ THI", res)
    res = np.where(dn & (k < -thr) & ~(e < -thr), "QUÁ TRÌNH", res)
    res = np.where(dn & ~(k < -thr) & (e < -thr), "THI", res)
    return np.where(np.isfinite(k) & np.isfinite(e), res, "")


def _fmt(v: float, nd: int = 2) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def _build_evidence(out: pd.DataFrame, config: cfg.AnomalyConfig) -> pd.Series:
    """Câu giải thích cho từng lớp (Explainable AI) - mọi con số truy ngược được."""
    th = config.evidence_min_subscore
    texts = []
    for r in out.itertuples(index=False):
        p: list[str] = []
        if r.s_level >= th or r.anomaly_label in (LABEL_INFLATION, LABEL_STEEP):
            p.append(
                f"lệch mức {r.y_level:+.2f} điểm so với kỳ vọng (môn, năm học, năng lực SV, "
                f"các lớp khác cùng môn) — z={_fmt(r.z_level)}, p={r.level_p:.2g}")
        if r.s_dispersion >= th:
            p.append(f"σ={_fmt(r.sd_score)} so với kỳ vọng {_fmt(r.expected_sd)} "
                     f"(tỷ số {_fmt(r.sigma_ratio)}, z={_fmt(r.z_dispersion)})")
        if r.s_a_rate_high >= th:
            p.append(f"tỷ lệ điểm A {100 * r.a_rate:.1f}% (kỳ vọng {100 * r.expected_a_rate:.1f}%, "
                     f"ngưỡng tham chiếu của đề bài {100 * config.a_rate_control:.0f}%)")
        if getattr(r, "s_a_rate_deficit", 0.0) >= th:
            p.append(f"tỷ lệ điểm A chỉ {100 * r.a_rate:.1f}% "
                     f"(kỳ vọng {100 * r.expected_a_rate:.1f}%) — điểm bị chấm chặt hơn mặt bằng")
        if r.s_a_rate_low >= th and r.fail_rate > r.expected_fail_rate:
            p.append(f"tỷ lệ không đạt {100 * r.fail_rate:.1f}% "
                     f"(kỳ vọng {100 * r.expected_fail_rate:.1f}%)")
        if r.s_decoupling >= th:
            p.append(f"điểm gần như không tương quan với năng lực nền tảng "
                     f"(r={_fmt(r.ability_corr)}, kỳ vọng {_fmt(r.expected_ability_corr)})")
        if r.s_shape >= th:
            if r.s_ceiling >= r.s_floor:
                p.append(f"phân phối biến dạng: {100 * r.ceiling_mass:.1f}% điểm ≥ 9,5 "
                         f"(kỳ vọng {100 * r.expected_ceiling_mass:.1f}%); chỉ "
                         f"{int(r.unique_scores)} giá trị điểm khác nhau trên {int(r.n)} SV")
            else:
                p.append(f"phân phối biến dạng: {100 * r.floor_mass:.1f}% điểm ≤ 5,0 "
                         f"(kỳ vọng {100 * r.expected_floor_mass:.1f}%); chỉ "
                         f"{int(r.unique_scores)} giá trị điểm khác nhau trên {int(r.n)} SV")
        if r.s_component >= th:
            if r.y_component > 0:
                p.append(f"điểm quá trình (GV tự chấm) TB {_fmt(r.kttx_mean)} cao hơn điểm thi "
                         f"{_fmt(r.exam_mean)} vượt mức thường thấy của môn "
                         f"{r.y_component:+.2f} điểm (z={_fmt(r.z_component)})")
            else:
                p.append(f"điểm thi TB {_fmt(r.exam_mean)} cao bất thường so với điểm quá trình "
                         f"{_fmt(r.kttx_mean)} ({r.y_component:+.2f} điểm so với mức thường thấy "
                         f"của môn, z={_fmt(r.z_component)}) — cần rà soát đề/coi thi")
        flagged = r.anomaly_score >= config.score_flag
        if flagged and r.component_driver:
            p.append(f"nguồn lệch: {r.component_driver.lower()} "
                     f"(quá trình {r.kttx_dev:+.2f}, thi {r.exam_dev:+.2f} so với TB của môn)")
        if flagged and not r.ability_corr_measurable:
            p.append("chưa kiểm được tương quan với năng lực nền tảng (SV trong lớp hầu như "
                     "không có học phần khác trong dữ liệu)")
        if flagged and getattr(r, "identification", "") == "NHOM_TUONG_DUONG":
            p.append("so sánh dựa trên mặt bằng của chính môn qua các năm "
                     "(giả định nhóm tương đương)")
        if flagged:
            p.append(f"xác suất hậu nghiệm là bất thường {100 * r.anomaly_probability:.0f}% "
                     f"(bằng chứng kết hợp z={_fmt(r.combined_z)})")
        if not r.has_power:
            p.append(f"lớp chỉ {int(r.n)} SV có điểm - lực thống kê thấp, điểm đã chiết khấu "
                     f"{int(100 * (1 - config.low_power_discount))}%")
        texts.append("; ".join(p) if p else "không có tín hiệu bất thường đáng kể")
    return pd.Series(texts, index=out.index)


def refine_tables_for_online(out: pd.DataFrame, calib: AnomalyCalibration,
                             config: cfg.AnomalyConfig) -> AnomalyCalibration:
    """Ước lượng lại các bảng "mặt bằng của môn" chỉ từ lớp KHÔNG bị gắn cờ.

    Khi chấm một lớp mới, mặt bằng và biến thiên bình thường của môn không được
    phép bị kéo lệch bởi chính các lớp bất thường trong quá khứ (nhiễm bẩn
    đường cơ sở - baseline contamination). Ở chế độ batch, leave-one-out đã loại
    chính lớp đang xét; bước này loại thêm mọi lớp đã bị gắn cờ.
    """
    clean = (out["anomaly_score"] < config.score_flag).to_numpy()
    power = out["n"].to_numpy() >= config.min_class_size
    mask = clean & power
    course = out["course_id"].to_numpy()
    group = out["course_group"].to_numpy()
    for key in RELATIVE_KEYS:
        raw_y = (out[f"y_{key}"] + out[f"off_{key}"]).to_numpy(dtype="float64")
        _, ctab, gtab, gglob = loo_group_offset(raw_y, course, group, mask=mask)
        calib.offsets[key] = {"course": ctab, "group": gtab, "global": gglob}
    has_comp = out["n_components"].fillna(0).to_numpy() >= config.min_anchor_students
    gap_vals = np.where(has_comp & clean, out["gap_adj_mean"].to_numpy(dtype="float64"), np.nan)
    _, calib.gap_course, calib.gap_group, calib.gap_global = shrunk_hierarchical_mean(
        gap_vals, course, group)
    # tau theo môn: phần phương sai null của mức điểm trừ đi phần tau đã cộng vào.
    raw_y = (out["y_level"] + out["off_level"]).to_numpy(dtype="float64")
    v1 = np.maximum(out["v_level"].to_numpy(dtype="float64")
                    - out["tau_level_class"].to_numpy(dtype="float64") ** 2, 1e-6)
    _, calib.tau_level_course = moderated_group_tau2(
        raw_y - loo_group_offset(raw_y, course, group, mask=mask)[0], v1,
        out["course_id"].astype(str).to_numpy(), tau2_global=calib.tau_level ** 2,
        prior_df=config.tau_prior_df, mask=mask)
    return calib


# --------------------------------------------------------------------------
# API chính (giữ chữ ký cũ)
# --------------------------------------------------------------------------
def detect_anomalies(
    df: pd.DataFrame,
    class_prof: pd.DataFrame,
    fit: AbilityFit,
    loo_ability: pd.Series | None = None,
    *,
    config: cfg.AnomalyConfig | None = None,
) -> pd.DataFrame:
    """Chấm điểm bất thường cho toàn bộ lớp học phần của ``df`` (chế độ batch).

    ``loo_ability`` được giữ trong chữ ký để tương thích; phiên bản 2 dùng năng
    lực LOO theo mô hình (``ability.loo_theta``), đã khử độ dễ của từng lớp.
    Hiệu chuẩn được gắn vào ``attrs["calibration"]`` để lưu và dùng lại.
    """
    config = config or cfg.DEFAULT_CONFIG.anomaly
    st = class_statistics(df, fit, class_prof=class_prof, config=config)
    keep = dict(st.attrs)
    comp = bipartite_components(df)
    st = st.merge(comp, left_on=G.class_key, right_index=True, how="left")
    st.attrs.update(keep)
    calib = calibrate(st, config=config)
    out = score(st, calib, config=config, lambda_class=fit.lambda_class).copy()
    calib = refine_tables_for_online(out, calib, config)

    out["resid_leniency_model"] = out[G.class_key].map(fit.residual_leniency).astype("float64")
    out["delta"] = out[G.class_key].map(fit.delta).astype("float64")
    out.attrs["calibration"] = calib
    out.attrs["components"] = comp.attrs

    n_flag = int((out["anomaly_score"] >= config.score_flag).sum())
    log.info(
        "Giải pháp 1: chấm %d lớp | gắn cờ %d (>= %.2f) | CRITICAL %d | nhãn: %s | "
        "tiêu chí trội ở lớp gắn cờ: %s",
        len(out), n_flag, config.score_flag, int((out["severity"] == "CRITICAL").sum()),
        out["anomaly_label"].value_counts().to_dict(),
        out.loc[out["single_criterion_trigger"] != "", "single_criterion_trigger"]
        .value_counts().to_dict(),
    )
    return out


# --------------------------------------------------------------------------
# Đối chiếu chéo bằng học máy không giám sát
# --------------------------------------------------------------------------
def ecod_scores(x: np.ndarray) -> np.ndarray:
    """ECOD (Li et al. 2022, IEEE TKDE 35:12181) - không tham số, giải thích được.

    Với mỗi chiều, ước lượng xác suất đuôi bằng ECDF; chọn đuôi theo dấu độ
    lệch của chiều đó; điểm ngoại lai = tổng -log(xác suất đuôi) qua các chiều.
    Cài đặt gọn bằng numpy (tương đương ``pyod.models.ecod`` ở chế độ mặc định).
    """
    n, _ = x.shape
    rank_lo = sps.rankdata(x, axis=0, method="max") / n          # P(X <= x)
    rank_hi = sps.rankdata(-x, axis=0, method="max") / n         # P(X >= x)
    sk = sps.skew(x, axis=0, nan_policy="omit")
    o_left = -np.log(rank_lo).sum(axis=1)
    o_right = -np.log(rank_hi).sum(axis=1)
    o_auto = -np.where(sk[None, :] < 0, np.log(rank_lo), np.log(rank_hi)).sum(axis=1)
    return np.maximum.reduce([o_left, o_right, o_auto])


def cross_check_isolation_forest(
    anomaly_table: pd.DataFrame,
    *,
    config: cfg.AnomalyConfig | None = None,
) -> pd.DataFrame:
    """Đối chiếu chéo bằng Isolation Forest và ECOD trên đặc trưng thô.

    Bộ chấm chính là mô hình thống kê **giải thích được** (Khoa cần biết *vì
    sao*); hai bộ ML không giám sát đóng vai trò kiểm chứng độc lập. Đồng thuận
    cao -> kết luận vững; lệch nhiều -> có thể đang bỏ sót dạng bất thường mới.
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    config = config or cfg.DEFAULT_CONFIG.anomaly
    feats = ["mean_score", "sd_score", "a_rate", "pass_rate", "ceiling_mass",
             "skew", "entropy_scores", "resid_leniency", "ability_corr",
             "sigma_ratio", "absent_rate", "gap_mean", "kttx_sd"]
    feats = [f for f in feats if f in anomaly_table.columns]

    x = anomaly_table[feats].to_numpy(dtype="float64")
    x = SimpleImputer(strategy="median").fit_transform(x)
    x = StandardScaler().fit_transform(x)

    model = IsolationForest(
        n_estimators=config.iforest_n_estimators,
        contamination=config.iforest_contamination,
        random_state=config.iforest_random_state,
        n_jobs=1,
    ).fit(x)
    raw = -model.score_samples(x)
    lo, hi = float(raw.min()), float(raw.max())
    out = anomaly_table.copy()
    out["iforest_score"] = (raw - lo) / (hi - lo) if hi > lo else 0.0
    out["iforest_outlier"] = model.predict(x) == -1

    ec = ecod_scores(x)
    out["ecod_score"] = sps.rankdata(ec) / len(ec)
    out["ml_consensus"] = (sps.rankdata(out["iforest_score"]) / len(out) + out["ecod_score"]) / 2

    flagged = out["anomaly_score"] >= config.score_flag
    top_ml = out["ml_consensus"] >= np.quantile(out["ml_consensus"],
                                                1 - config.iforest_contamination)
    rho = float(out["anomaly_score"].corr(out["iforest_score"], method="spearman"))
    rho_ecod = float(out["anomaly_score"].corr(out["ecod_score"], method="spearman"))
    agree = int((flagged & top_ml).sum())
    log.info(
        "Đối chiếu ML: Spearman(quy tắc, IF)=%.3f | Spearman(quy tắc, ECOD)=%.3f | "
        "%d/%d lớp gắn cờ nằm trong top %.0f%% đồng thuận ML",
        rho, rho_ecod, agree, int(flagged.sum()), 100 * config.iforest_contamination,
    )
    out.attrs.update(anomaly_table.attrs)
    out.attrs["iforest_spearman"] = rho
    out.attrs["ecod_spearman"] = rho_ecod
    out.attrs["ml_agreement"] = {"flagged": int(flagged.sum()), "in_ml_top": agree}
    return out
