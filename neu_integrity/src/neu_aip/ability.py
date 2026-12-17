"""Lõi thống kê: mô hình cộng tính hai chiều Năng lực - Độ dễ.

Vấn đề cần giải
---------------
Một lớp học phần có điểm trung bình 9,2 có thể vì hai lý do khác hẳn nhau: lớp
quy tụ sinh viên giỏi (chính đáng), hoặc lớp chấm dễ / đề dễ (lạm phát điểm).
Thống kê mô tả (z-score điểm TB lớp) **không tách được hai trường hợp này**.

Mô hình
-------
Trên các lượt chấm được::

    X_{i,c} = mu + theta_i + delta_c + eps_{i,c}

đây là mô hình **hiệu ứng ngẫu nhiên chéo** (crossed random effects) quen thuộc
trong đo lường giáo dục - cùng họ với mô hình "achievement index" của Johnson
(1997, *Statistical Science* 12:251), "adjusted GPA" của Caulkins, Larkey & Wei
(1996), và mô hình độ nghiêm khắc của người chấm trong Many-Facet Rasch
(Myford & Wolfe 2003). Trong kinh tế lượng lao động nó chính là mô hình AKM
(Abowd-Kramarz-Margolis) trên đồ thị hai phía công nhân-doanh nghiệp.

Ước lượng
---------
* **Backfitting** (Buja, Hastie & Tibshirani 1989) cho nghiệm GLS của mô hình
  hiệu ứng ngẫu nhiên chéo, chi phí O(N) mỗi vòng; Ghosh, Hastie & Owen (2022,
  *Annals of Statistics* 50:560) chứng minh tính hội tụ và độ phức tạp O(N) cho
  đúng thuật toán này ở quy mô hàng triệu quan sát.
* **Thành phần phương sai bằng EM** (xấp xỉ hậu nghiệm chéo): hệ số co ngót
  ``lambda = sigma_e^2 / sigma_hiệu_ứng^2`` được ước lượng từ dữ liệu thay vì đặt
  tay - đây mới là empirical Bayes đúng nghĩa.
* **Bền với ngoại lai** (Huber/IRLS): một lượt điểm bất thường (bỏ thi giữa
  chừng, nhập sai) không kéo lệch năng lực của cả một sinh viên.

Tách độ khó chính đáng khỏi độ dễ bất thường
--------------------------------------------
``delta_c`` còn lẫn độ khó thực của môn, nên phân rã tiếp::

    delta_c = beta_year + beta_sem + beta_course(m) + r_c

``r_c`` là **độ dễ bất thường còn lại** - đúng khuyến nghị của BTC: *"so sánh
giữa các môn nên dựa vào độ lệch so với chính môn đó qua các năm"*.

Định danh (identification)
--------------------------
Hiệu ứng của SV và của lớp chỉ so sánh được trong cùng **thành phần liên thông**
của đồ thị SV-lớp (Abowd, Creecy & Kramarz 2002; Kline, Saggio & Sølvsten 2020,
*Econometrica* 88:1859). Một lớp mà không SV nào học lớp khác trong dữ liệu thì
mô hình không thể tách "SV giỏi" khỏi "chấm dễ" - khi đó so sánh dựa trên giả
định *nhóm tương đương* (SV các lớp cùng môn có năng lực tương đương). Hệ thống
báo cáo rõ cơ sở so sánh này cho từng lớp (``identification``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from .schema import G

log = logging.getLogger(__name__)


@dataclass
class AbilityFit:
    """Kết quả khớp mô hình."""

    mu: float
    theta: pd.Series        # index = student_id
    delta: pd.Series        # index = class_key
    course_effect: pd.Series        # index = course_id  (độ khó chính đáng của môn)
    term_effect: pd.Series          # index = term_index (xu thế toàn khoa)
    residual_leniency: pd.Series    # index = class_key  (r_c - độ dễ bất thường)
    sigma_resid: float      # căn trung bình bình phương phần dư cấp lượt điểm
    n_obs: int
    n_iter: int
    converged: bool
    explained_var: float    # R^2 của mô hình hai chiều
    # --- bổ sung ở phiên bản 2 ---
    lambda_student: float = 3.0
    lambda_class: float = 8.0
    sigma2_theta: float = float("nan")
    sigma2_delta: float = float("nan")
    sigma2_e: float = float("nan")
    vc_iterations: int = 0
    student_n: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    class_n: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    year_effect: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    semester_effect: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    base_year: int = 0
    robust_downweighted_share: float = 0.0
    score_col: str = G.score_10

    def as_frames(self) -> dict[str, pd.DataFrame]:
        return {
            "theta": self.theta.rename(G.theta).reset_index(),
            "delta": self.delta.rename(G.delta).reset_index(),
            "residual_leniency": self.residual_leniency.rename("resid_leniency").reset_index(),
        }

    # ------------------------------------------------------------------
    def year_effect_for(self, year_code: np.ndarray) -> np.ndarray:
        """Hiệu ứng năm học; năm chưa có trong dữ liệu lấy năm gần nhất đã biết.

        "Mang tiếp" hiệu ứng của năm cuối là giả định hợp lý nhất cho dữ liệu
        học kỳ mới: mặt bằng chấm điểm trôi chậm theo năm.
        """
        yc = np.asarray(year_code, dtype="float64")
        if self.year_effect.empty:
            return np.zeros(yc.shape)
        known = self.year_effect.index.to_numpy(dtype="float64")
        vals = self.year_effect.to_numpy(dtype="float64")
        # Chỉ số của năm đã biết lớn nhất <= yc (khớp đúng nếu yc đã biết).
        idx = np.clip(np.searchsorted(known, np.nan_to_num(yc, nan=known[0]),
                                      side="right") - 1, 0, len(known) - 1)
        return np.where(np.isfinite(yc), vals[idx], 0.0)

    def baseline(self, course_id: np.ndarray, term_index: np.ndarray) -> np.ndarray:
        """Mặt bằng chính đáng ``mu + beta_year + beta_sem + beta_course`` của một lớp."""
        t = np.asarray(term_index, dtype="float64")
        year_code = np.floor(t / 3.0)
        sem_code = np.mod(t, 3.0)
        b_y = self.year_effect_for(year_code)
        b_s = pd.Series(sem_code).map(self.semester_effect).astype("float64").fillna(0.0)
        b_m = pd.Series(np.asarray(course_id, dtype=object)).map(
            self.course_effect).astype("float64").fillna(0.0)
        return self.mu + b_y + b_s.to_numpy() + b_m.to_numpy()

    def theta_posterior(self, student_id: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(theta_hat, var, n_obs)`` cho danh sách SV; SV mới -> (0, sigma_theta^2, 0)."""
        sid = pd.Series(np.asarray(student_id, dtype=object))
        th = sid.map(self.theta).astype("float64")
        n = sid.map(self.student_n).astype("float64").fillna(0.0)
        s2e = self.sigma2_e if np.isfinite(self.sigma2_e) else self.sigma_resid**2
        var = s2e / (n + self.lambda_student)
        return th.fillna(0.0).to_numpy(), var.to_numpy(), n.to_numpy()


# --------------------------------------------------------------------------
# Backfitting có co ngót, trọng số bền và thành phần phương sai
# --------------------------------------------------------------------------
def _backfit(
    x: np.ndarray, s_codes: np.ndarray, c_codes: np.ndarray, n_s: int, n_c: int,
    w: np.ndarray, lam_s: float, lam_c: float,
    theta: np.ndarray, delta: np.ndarray, *, max_iter: int, tol: float,
) -> tuple[float, np.ndarray, np.ndarray, int, bool]:
    """Một lượt backfitting tới hội tụ với lambda và trọng số cố định."""
    ws = np.bincount(s_codes, weights=w, minlength=n_s)
    wc = np.bincount(c_codes, weights=w, minlength=n_c)
    sw = float(w.sum())
    mu = float(np.sum(w * (x - theta[s_codes] - delta[c_codes])) / sw)
    it, converged = 0, False
    for it in range(1, max_iter + 1):
        y = x - mu
        new_delta = np.bincount(c_codes, weights=w * (y - theta[s_codes]),
                                minlength=n_c) / (wc + lam_c)
        new_theta = np.bincount(s_codes, weights=w * (y - new_delta[c_codes]),
                                minlength=n_s) / (ws + lam_s)
        new_mu = float(np.sum(w * (x - new_theta[s_codes] - new_delta[c_codes])) / sw)
        shift = max(float(np.abs(new_delta - delta).max()),
                    float(np.abs(new_theta - theta).max()), abs(new_mu - mu))
        theta, delta, mu = new_theta, new_delta, new_mu
        if shift < tol:
            converged = True
            break
    return mu, theta, delta, it, converged


def fit_ability_leniency(
    df: pd.DataFrame,
    *,
    config: cfg.AbilityModelConfig | None = None,
    score_col: str = G.score_10,
) -> AbilityFit:
    """Khớp ``X = mu + theta_i + delta_c + eps`` bằng backfitting có co ngót EB.

    Chỉ dùng các lượt ``is_scorable`` (đã loại điểm vắng thi). Lớp quá nhỏ vẫn
    được đưa vào fit để không mất thông tin về sinh viên, nhưng hiệu ứng của
    chúng bị co ngót mạnh.
    """
    config = config or cfg.DEFAULT_CONFIG.ability

    cols = [G.student_id, G.class_key, score_col, G.course_id, G.term_index]
    work = df.loc[df[G.is_scorable], cols].dropna(subset=[score_col])
    if work.empty:
        raise ValueError("Không có lượt điểm hợp lệ để khớp mô hình.")

    s_cat = pd.Categorical(work[G.student_id])
    c_cat = pd.Categorical(work[G.class_key])
    s_codes = s_cat.codes.astype(np.intp)
    c_codes = c_cat.codes.astype(np.intp)
    n_s, n_c = len(s_cat.categories), len(c_cat.categories)
    x = work[score_col].to_numpy(dtype="float64")
    N = len(x)

    lam_s, lam_c = float(config.lambda_student), float(config.lambda_class)
    theta, delta = np.zeros(n_s), np.zeros(n_c)
    w = np.ones(N)
    total_it, converged, outer = 0, False, 0
    s2e = s2t = s2d = float("nan")
    n_outer = config.vc_max_outer if (config.estimate_variance_components or config.robust) else 1

    for outer in range(1, n_outer + 1):
        mu, theta, delta, it, converged = _backfit(
            x, s_codes, c_codes, n_s, n_c, w, lam_s, lam_c, theta, delta,
            max_iter=config.max_iter, tol=config.tol,
        )
        total_it += it
        resid = x - mu - theta[s_codes] - delta[c_codes]

        changed = False
        if config.robust:
            scale = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
            scale = scale if scale > 1e-9 else float(np.std(resid)) or 1.0
            a = np.abs(resid)
            w_new = np.where(a <= config.huber_k * scale, 1.0,
                             config.huber_k * scale / np.maximum(a, 1e-12))
            changed |= float(np.abs(w_new - w).max()) > 1e-3
            w = w_new

        if config.estimate_variance_components:
            ws = np.bincount(s_codes, weights=w, minlength=n_s)
            wc = np.bincount(c_codes, weights=w, minlength=n_c)
            s2e_prev = float(np.sum(w * resid**2) / w.sum()) if np.isnan(s2e) else s2e
            v_t = s2e_prev / (ws + lam_s)
            v_d = s2e_prev / (wc + lam_c)
            s2e = float((np.sum(w * resid**2) + np.sum(ws * v_t) + np.sum(wc * v_d)) / w.sum())
            s2t = float(np.mean(theta**2 + v_t))
            s2d = float(np.mean(delta**2 + v_d))
            new_ls = float(np.clip(s2e / max(s2t, 1e-12), config.lambda_min, config.lambda_max))
            new_lc = float(np.clip(s2e / max(s2d, 1e-12), config.lambda_min, config.lambda_max))
            rel = max(abs(new_ls - lam_s) / lam_s, abs(new_lc - lam_c) / lam_c)
            lam_s, lam_c = new_ls, new_lc
            changed |= rel > config.vc_tol
        if not changed:
            break

    # Lượt cuối với tham số đã chốt.
    mu, theta, delta, it, converged = _backfit(
        x, s_codes, c_codes, n_s, n_c, w, lam_s, lam_c, theta, delta,
        max_iter=config.max_iter, tol=config.tol,
    )
    total_it += it

    # Định danh: dồn mức trung bình về mu để theta, delta đều căn giữa.
    theta_mean, delta_mean = float(theta.mean()), float(delta.mean())
    theta = theta - theta_mean
    delta = delta - delta_mean
    mu += theta_mean + delta_mean

    fitted = mu + theta[s_codes] + delta[c_codes]
    resid = x - fitted
    sigma_resid = float(np.sqrt(np.sum(resid**2) / max(N - 1, 1)))
    tss = float(np.sum((x - x.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / tss if tss > 0 else np.nan
    if not np.isfinite(s2e):
        s2e = sigma_resid**2

    theta_s = pd.Series(theta, index=pd.Index(s_cat.categories, name=G.student_id))
    delta_s = pd.Series(delta, index=pd.Index(c_cat.categories, name=G.class_key))
    student_n = pd.Series(np.bincount(s_codes, minlength=n_s).astype("float64"),
                          index=theta_s.index)
    class_n = pd.Series(np.bincount(c_codes, minlength=n_c).astype("float64"),
                        index=delta_s.index)

    course_eff, term_eff, resid_len, year_eff, sem_eff = _decompose_leniency(
        work, delta_s, config)
    base_year = int(pd.to_numeric(
        df[G.academic_year].astype("string").str.extract(r"(\d{4})", expand=False),
        errors="coerce").min()) if G.academic_year in df.columns else 0

    downweighted = float(np.mean(w < 0.999))
    log.info(
        "Mô hình năng lực-độ dễ: n=%d, SV=%d, lớp=%d, vòng=%d (%s), EM %d lượt | "
        "lambda_SV=%.2f lambda_lớp=%.2f | sigma_e=%.3f sigma_theta=%.3f sigma_delta=%.3f | "
        "R2=%.3f | Huber hạ trọng số %.1f%% lượt",
        N, n_s, n_c, total_it, "hội tụ" if converged else "đạt max_iter", outer,
        lam_s, lam_c, np.sqrt(s2e), np.sqrt(s2t) if np.isfinite(s2t) else np.nan,
        np.sqrt(s2d) if np.isfinite(s2d) else np.nan, r2, 100 * downweighted,
    )
    return AbilityFit(
        mu=mu, theta=theta_s, delta=delta_s,
        course_effect=course_eff, term_effect=term_eff, residual_leniency=resid_len,
        sigma_resid=sigma_resid, n_obs=N, n_iter=total_it,
        converged=converged, explained_var=r2,
        lambda_student=lam_s, lambda_class=lam_c,
        sigma2_theta=s2t, sigma2_delta=s2d, sigma2_e=s2e, vc_iterations=outer,
        student_n=student_n, class_n=class_n,
        year_effect=year_eff, semester_effect=sem_eff, base_year=base_year,
        robust_downweighted_share=downweighted, score_col=score_col,
    )


def _decompose_leniency(
    work: pd.DataFrame,
    delta: pd.Series,
    config: cfg.AbilityModelConfig,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Phân rã ``delta_c = beta_year + beta_sem + beta_course + r_c``.

    Mô hình cộng tính thứ hai ở **cấp lớp học phần**, trọng số theo sĩ số lớp.
    Mọi hiệu ứng co ngót theo **số lớp** trong nhóm (không theo số lượt điểm),
    vì đơn vị quan sát ở đây là lớp học phần.
    """
    cls = (
        work.groupby(G.class_key, observed=True)
        .agg(course_id=(G.course_id, "first"),
             term_index=(G.term_index, "first"),
             n=(G.course_id, "size"))
    )
    cls["delta"] = delta.reindex(cls.index).astype("float64")
    cls["year_code"] = (cls["term_index"] // 3).astype("int64")
    cls["sem_code"] = (cls["term_index"] % 3).astype("int64")

    d = cls["delta"].to_numpy(dtype="float64")
    w = cls["n"].to_numpy(dtype="float64")
    w = w / w.mean()

    y_cat = pd.Categorical(cls["year_code"])
    s_cat = pd.Categorical(cls["sem_code"])
    m_cat = pd.Categorical(cls["course_id"])
    y_codes, s_codes, m_codes = (c.codes.astype(np.intp) for c in (y_cat, s_cat, m_cat))
    n_y, n_s, n_m = len(y_cat.categories), len(s_cat.categories), len(m_cat.categories)

    def wshrink(resid: np.ndarray, codes: np.ndarray, k: int, lam: float) -> np.ndarray:
        num = np.bincount(codes, weights=resid * w, minlength=k)
        den = np.bincount(codes, weights=w, minlength=k)
        return num / (den + lam)

    b_y, b_s, b_m = np.zeros(n_y), np.zeros(n_s), np.zeros(n_m)
    for _ in range(config.decomp_max_iter):
        prev = (b_y.copy(), b_s.copy(), b_m.copy())
        b_y = wshrink(d - b_s[s_codes] - b_m[m_codes], y_codes, n_y, config.lambda_year_classes)
        b_s = wshrink(d - b_y[y_codes] - b_m[m_codes], s_codes, n_s,
                      config.lambda_semester_classes)
        b_m = wshrink(d - b_y[y_codes] - b_s[s_codes], m_codes, n_m,
                      config.lambda_course_classes)
        if max(float(np.abs(a - b).max()) for a, b in
               zip((b_y, b_s, b_m), prev)) < config.decomp_tol:
            break

    r_c = d - b_y[y_codes] - b_s[s_codes] - b_m[m_codes]

    year_effect = pd.Series(b_y, index=pd.Index(np.asarray(y_cat.categories, dtype="int64"),
                                                name="year_code"))
    sem_effect = pd.Series(b_s, index=pd.Index(np.asarray(s_cat.categories, dtype="int64"),
                                               name="sem_code"))
    term_effect = pd.Series(
        b_y[y_codes] + b_s[s_codes], index=cls["term_index"].to_numpy()
    ).groupby(level=0).first()
    term_effect.index.name = "term_index"
    term_effect.attrs["year_effect"] = year_effect.to_dict()
    term_effect.attrs["semester_effect"] = sem_effect.to_dict()

    course_eff = pd.Series(b_m, index=pd.Index(m_cat.categories, name=G.course_id))

    return (
        course_eff.rename("course_effect"),
        term_effect.rename("term_effect"),
        pd.Series(r_c, index=cls.index).rename("resid_leniency"),
        year_effect.rename("year_effect"),
        sem_effect.rename("semester_effect"),
    )


# --------------------------------------------------------------------------
# Dùng mô hình
# --------------------------------------------------------------------------
def attach_model_columns(df: pd.DataFrame, fit: AbilityFit) -> pd.DataFrame:
    """Gắn theta / delta / điểm kỳ vọng / phần dư vào bảng điểm cấp lượt."""
    out = df.copy()
    out[G.theta] = out[G.student_id].map(fit.theta).astype("float64")
    out[G.delta] = out[G.class_key].map(fit.delta).astype("float64")
    out["resid_leniency"] = out[G.class_key].map(fit.residual_leniency).astype("float64")
    out[G.expected] = fit.mu + out[G.theta].fillna(0.0) + out[G.delta].fillna(0.0)
    out[G.residual] = out[G.score_10] - out[G.expected]
    return out


def loo_theta(df: pd.DataFrame, fit: AbilityFit, score_col: str = G.score_10) -> pd.DataFrame:
    """Năng lực **leave-one-out** theo mô hình, cho từng dòng của ``df``.

    ``theta_i^{(-c)} = sum_{c' != c} (X_ic' - mu - delta_c') / (m_i + lambda_SV)``

    Dùng chung cho Giải pháp 1 (lệch mức, bất tương quan) và Giải pháp 2
    (REVIEW_REQUIRED). LOO là bắt buộc: nếu dùng ``theta_i`` thường, chính điểm
    đang kiểm tra đã góp phần tạo ra dự báo của nó - mô hình sẽ tự bao che cho
    ngoại lai. Khác với trung bình thô điểm các môn khác, đại lượng này đã khử
    độ dễ của từng lớp mà SV từng học.

    Trả về các cột ``theta_loo``, ``theta_loo_var`` (phương sai hậu nghiệm
    ``sigma_e^2 / (m + lambda)``), ``m_other_courses``.
    """
    sc = df[G.is_scorable].fillna(False).astype(bool)
    x = pd.to_numeric(df[score_col], errors="coerce").where(sc)
    delta = df[G.class_key].map(fit.delta).astype("float64").fillna(0.0)
    contrib = (x - fit.mu - delta).where(sc)
    by_student = df[G.student_id]
    tot = contrib.groupby(by_student, observed=True).transform("sum")
    cnt = sc.groupby(by_student, observed=True).transform("sum")
    m_other = (cnt - sc.astype("int64")).clip(lower=0)
    theta_loo = (tot - contrib.fillna(0.0)) / (m_other + fit.lambda_student)
    s2e = fit.sigma2_e if np.isfinite(fit.sigma2_e) else fit.sigma_resid**2
    return pd.DataFrame({
        "theta_loo": theta_loo.astype("float64"),
        "theta_loo_var": (s2e / (m_other + fit.lambda_student)).astype("float64"),
        "m_other_courses": m_other.astype("int64"),
    }, index=df.index)


def leave_one_out_ability(df: pd.DataFrame, score_col: str = G.score_10) -> pd.Series:
    """Trung bình **thô** điểm của SV ở các lớp khác (giữ cho tương thích ngược).

    Phiên bản 2 dùng ``loo_theta`` (đã khử độ dễ của lớp) cho mọi tín hiệu.
    """
    sc = df[G.is_scorable]
    x = df[score_col].where(sc)
    by_student = df[G.student_id]
    total = x.groupby(by_student, observed=True).transform("sum")
    count = sc.groupby(by_student, observed=True).transform("sum")
    loo = (total - x.fillna(0.0)) / (count - sc.astype("int64")).replace(0, np.nan)
    return loo.rename("loo_ability")


def bipartite_components(df: pd.DataFrame) -> pd.DataFrame:
    """Thành phần liên thông của đồ thị hai phía SV-lớp (trên lượt chấm được).

    Trả về một dòng mỗi lớp: ``component_id``, ``component_n_classes``,
    ``in_main_component`` (thuộc thành phần lớn nhất), ``anchor_share`` (tỷ lệ
    SV của lớp có ít nhất một lớp khác trong dữ liệu - "neo" để tách năng lực
    khỏi độ dễ) và ``identification``:

    * ``NEO_NANG_LUC``       - đủ SV có neo: so sánh dựa trên năng lực đo ở lớp khác;
    * ``NHOM_TUONG_DUONG``   - hầu như không SV nào có neo: so sánh dựa trên giả
      định SV các lớp cùng môn có năng lực tương đương (thiết kế "equivalent
      groups" trong lý thuyết quy đổi điểm - Kolen & Brennan 2014).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    sc = df.loc[df[G.is_scorable], [G.student_id, G.class_key]].drop_duplicates()
    s_cat = pd.Categorical(sc[G.student_id])
    c_cat = pd.Categorical(sc[G.class_key])
    ns, nc = len(s_cat.categories), len(c_cat.categories)
    s_codes = s_cat.codes.astype(np.int64)
    c_codes = c_cat.codes.astype(np.int64)
    a = coo_matrix((np.ones(len(sc)), (s_codes, ns + c_codes)), shape=(ns + nc, ns + nc))
    _, lab = connected_components(a, directed=False)
    cls_lab = lab[ns:]
    sizes = pd.Series(cls_lab).value_counts()
    main = int(sizes.index[0]) if len(sizes) else -1

    deg = pd.Series(np.bincount(s_codes, minlength=ns), index=s_cat.categories)
    sc = sc.assign(_anchor=sc[G.student_id].map(deg).to_numpy() >= 2)
    anchor = sc.groupby(G.class_key, observed=True)["_anchor"].mean()

    out = pd.DataFrame({
        "component_id": cls_lab,
        "component_n_classes": pd.Series(cls_lab).map(sizes).to_numpy(),
        "in_main_component": cls_lab == main,
    }, index=pd.Index(c_cat.categories, name=G.class_key))
    out["anchor_share"] = anchor.reindex(out.index).fillna(0.0).to_numpy()
    out["identification"] = np.where(out["anchor_share"] >= 0.2, "NEO_NANG_LUC",
                                     "NHOM_TUONG_DUONG")
    out.attrs["n_components"] = int(len(sizes))
    out.attrs["main_share_classes"] = float(sizes.iloc[0] / nc) if nc else float("nan")
    return out
