"""Giải pháp 2 - Khắc phục và điều chỉnh điểm.

Vì sao không dùng chuẩn hoá Z-score thuần
-----------------------------------------
Đề bài gợi ý ``Z_{i,c} = (X_{i,c} - mu_c) / sigma_c``. Công thức này đơn giản
nhưng có ba hệ quả không chấp nhận được trong môi trường học vụ thật:

1. **Ép mọi lớp về cùng điểm trung bình.** Một lớp thực sự xuất sắc (quy tụ SV
   giỏi) bị kéo xuống y như một lớp chấm dễ. Đó là trừng phạt SV giỏi.
2. **Khuếch đại nhiễu ở lớp bị nén sigma.** Khi ``sigma_c -> 0``, phép chia làm
   nổ phương sai: chênh lệch 0,1 điểm do làm tròn biến thành chênh lệch vài độ
   lệch chuẩn.
3. **Hiệu chỉnh cả lớp bình thường.** 97,5% lớp trong dữ liệu này không có dấu
   hiệu bất thường; can thiệp vào chúng chỉ thêm nhiễu.

Thiết kế thay thế: hiệu chỉnh hai tầng, có cổng tin cậy
-------------------------------------------------------
::

    Adjusted_{i,c} = clip( X_{i,c} - gamma_c * r_hat_c          <- tầng 1: mức
                           + gamma_c * (k_c - 1) * (X_{i,c} - mu_c),  <- tầng 2: độ phân tán
                           0, 10 )

* **Tầng 1 (mức)** trừ đi ``r_hat_c`` - phần độ dễ *bất thường* đã được mô hình
  năng lực-độ dễ bóc tách, **không** trừ độ khó chính đáng của môn. Lớp giỏi
  thật giữ nguyên điểm cao vì ``r_hat_c`` của nó xấp xỉ 0.
* **Tầng 2 (độ phân tán)** giãn lại phân phối của lớp bị nén sigma về mức kỳ
  vọng của chính môn đó, với ``k_c = sigma_kỳ_vọng / sigma_lớp`` bị chặn trên.
  Xử lý đúng triệu chứng "σ → 0" mà đề bài nêu: khi cả lớp cùng 9,5 thì điểm đã
  mất hết khả năng phân biệt năng lực.
* **Cổng tin cậy ``gamma_c``** nội suy từ ``Anomaly Score``: 0 khi dưới
  ``gate_start``, 1 khi vượt ``gate_full``. Nhờ vậy **không hiệu chỉnh lớp bình
  thường**, và mức can thiệp tỷ lệ với sức mạnh bằng chứng.

Ba tính chất được bảo đảm (có kiểm thử trong ``tests/``)
-------------------------------------------------------
* **Bảo toàn thứ hạng trong lớp** - ``k_c > 0`` nên phép biến đổi đơn điệu tăng
  theo ``X``. Không SV nào bị vượt bởi bạn có điểm gốc thấp hơn.
* **Bị chặn** - luôn nằm trong [0; 10], và dịch mức không quá ``max_level_shift``.
* **Không ảnh hưởng lớp sạch** - ``gamma_c = 0`` thì ``Adjusted == X``.

Nguyên tắc nghiệp vụ
--------------------
Theo lưu ý của Ban tổ chức tại buổi tập huấn, việc điều chỉnh điểm là **công cụ
phân tích vĩ mô để Khoa và giảng viên tham khảo**, không phải lệnh hạ/nâng điểm
cá nhân sinh viên. Vì vậy module này **không bao giờ ghi đè** ``score_10``: nó
luôn xuất thêm cột song song (*shadow grade*) và giữ nguyên điểm gốc, để mọi so
sánh "trước - sau" đều truy vết được.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from .ability import AbilityFit, loo_theta
from .preprocess import to_point_4
from .schema import G
from .stats_utils import group_corr

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Cổng tin cậy và chiết khấu tín chỉ
# --------------------------------------------------------------------------
def confidence_gate(
    anomaly_score: pd.Series | np.ndarray,
    *,
    config: cfg.RemediationConfig | None = None,
) -> np.ndarray:
    """``gamma_c`` - tỷ lệ mức hiệu chỉnh được áp dụng, nội suy theo bằng chứng.

    Nội suy tuyến tính thay vì bậc thang để tránh "vách": hai lớp có điểm bất
    thường 0,499 và 0,501 không được nhận hai mức can thiệp khác hẳn nhau.
    """
    config = config or cfg.DEFAULT_CONFIG.remediation
    s = np.asarray(anomaly_score, dtype="float64")
    span = max(config.gate_full - config.gate_start, 1e-9)
    return np.clip((s - config.gate_start) / span, 0.0, 1.0)


def credit_discount_alpha(
    anomaly_score: pd.Series | np.ndarray,
    *,
    config: cfg.RemediationConfig | None = None,
) -> np.ndarray:
    """``alpha_c in (0, 1]`` - trọng số tin cậy của học phần khi tính GPA.

    Đề bài gợi ý "trọng số chiết khấu theo Anomaly Score". Ở đây ``alpha_c``
    **không** dùng để hiệu chỉnh điểm lần hai (sẽ thành hiệu chỉnh kép), mà
    dùng làm **trọng số tin cậy** trong Giải pháp 3: điểm của một lớp bất
    thường vẫn được hiệu chỉnh, nhưng vì nó mang ít thông tin về năng lực thực
    hơn, nó đóng góp ít hơn vào TCI.

    Giảm tuyến tính từ 1,0 xuống ``alpha_floor``; không bao giờ về 0 để một học
    phần không bị loại hẳn khỏi hồ sơ sinh viên.
    """
    config = config or cfg.DEFAULT_CONFIG.remediation
    s = np.clip(np.asarray(anomaly_score, dtype="float64"), 0.0, 1.0)
    return 1.0 - (1.0 - config.alpha_floor) * s


# --------------------------------------------------------------------------
# Hiệu chỉnh cấp lớp
# --------------------------------------------------------------------------
def build_class_adjustment_plan(
    anomaly_table: pd.DataFrame,
    *,
    fit: AbilityFit | None = None,
    config: cfg.RemediationConfig | None = None,
) -> pd.DataFrame:
    """Lập kế hoạch hiệu chỉnh cho từng lớp: ``gamma_c``, ``shift_c``, ``k_c``, ``alpha_c``.

    Tách riêng khỏi bước áp dụng để Khoa có thể xem và phê duyệt kế hoạch trước
    khi nó tác động tới bất kỳ bảng điểm nào.

    Tham số ``fit`` chỉ bắt buộc ở chế độ ``cross_cohort``, vì khi đó cần hiệu
    ứng thời gian ``beta_year + beta_sem`` đã ước lượng.
    """
    config = config or cfg.DEFAULT_CONFIG.remediation
    if config.temporal_mode not in cfg.TEMPORAL_MODES:
        raise ValueError(
            f"temporal_mode không hợp lệ: {config.temporal_mode!r}. "
            f"Chọn một trong {cfg.TEMPORAL_MODES}."
        )

    keep = [
        G.class_key, "academic_year", "semester", "term_index", "course_id",
        "course_group", "n", "mean_score", "sd_score", "sigma_expected", "a_rate",
        "resid_leniency", "anomaly_score", "anomaly_label", "severity",
        "component_driver", "identification",
    ]
    plan = anomaly_table[[c for c in keep if c in anomaly_table.columns]].copy()

    plan["gamma"] = confidence_gate(plan["anomaly_score"], config=config)
    plan["alpha"] = credit_discount_alpha(plan["anomaly_score"], config=config)

    # --- Tầng 1: dịch mức -------------------------------------------------
    # Chặn biên độ để một lớp không bị dịch quá max_level_shift điểm, kể cả khi
    # mô hình ước lượng r_c rất lớn (ví dụ lớp chỉ 1-2 SV, ước lượng không vững).
    #
    # Quy ước dấu: `level_shift` là lượng được **trừ** khỏi điểm gốc.
    #   level_shift > 0  <-> lớp chấm dễ (r_c > 0)      -> điểm bị HẠ
    #   level_shift < 0  <-> lớp bị ép điểm (r_c < 0)   -> điểm được NÂNG
    raw_shift = plan["gamma"] * plan["resid_leniency"]
    plan["anomaly_shift"] = raw_shift.clip(-config.max_level_shift, config.max_level_shift)

    # --- Tầng 1b: hiệu chỉnh liên khoá (chỉ ở chế độ cross_cohort) ---------
    # Khác tầng anomaly ở hai điểm cốt lõi:
    #   1. KHÔNG qua cổng gamma. Xu thế theo năm không phải "bất thường của một
    #      lớp" mà là dịch chuyển hệ thống của mặt bằng chấm điểm, ước lượng từ
    #      100-170 lớp mỗi năm nên rất vững - không có lý do gì để chiết khấu.
    #   2. Áp cho MỌI lớp của năm đó, kể cả lớp hoàn toàn bình thường, vì đây là
    #      phép quy về một gốc chung chứ không phải phép sửa lỗi.
    plan["cohort_shift"] = 0.0
    if config.temporal_mode == "cross_cohort":
        if fit is None:
            raise ValueError(
                "Chế độ cross_cohort cần tham số `fit` để lấy hiệu ứng thời gian."
            )
        if "term_index" not in plan.columns:
            raise ValueError("Thiếu cột `term_index` trong bảng bất thường.")
        # `term_effect` đã căn giữa quanh 0 theo thiết kế của mô hình, nên trừ
        # trực tiếp tức là quy mọi học kỳ về mặt bằng trung bình 7 năm. Không
        # khoá nào được ưu tiên làm gốc.
        plan["cohort_shift"] = (
            plan["term_index"].map(fit.term_effect).astype("float64").fillna(0.0)
        )

    plan["level_shift"] = plan["anomaly_shift"] + plan["cohort_shift"]
    # `score_shift` là lượng điểm thực tế cộng vào - cột dành cho người đọc,
    # để không ai phải tự suy luận dấu.
    plan["score_shift"] = -plan["level_shift"]
    # Lớp mà mô hình đề xuất dịch mạnh hơn mức trần cho phép: Khoa cần biết
    # rằng bất thường còn lớn hơn những gì hệ thống đã bù.
    plan["shift_capped"] = (raw_shift.abs() - config.max_level_shift) > 1e-9
    plan["temporal_mode"] = config.temporal_mode

    # --- Tầng 2: giãn lại độ phân tán -------------------------------------
    # Chỉ giãn (k >= 1), không nén. Lớp phân cực quá mức là vấn đề khác, không
    # xử lý bằng cách bóp phương sai - làm vậy sẽ xoá thông tin thật.
    needs_rescale = (
        (plan["sd_score"] < config.min_sigma_for_rescale)
        & (plan["sd_score"] > 1e-9)
        & (plan["gamma"] > 0)
    )
    k_target = (plan["sigma_expected"] / plan["sd_score"].replace(0, np.nan)).clip(
        lower=1.0, upper=config.max_sigma_gain
    )
    # Pha trộn theo gamma: bằng chứng yếu thì giãn ít.
    k_eff = 1.0 + plan["gamma"] * (k_target - 1.0)
    plan["sigma_gain_k"] = np.where(needs_rescale, k_eff.fillna(1.0), 1.0)
    plan["rescaled"] = needs_rescale

    plan["adjustment_applied"] = (
        (plan["level_shift"].abs() > 1e-9) | (plan["sigma_gain_k"] - 1.0).abs().gt(1e-9)
    )
    plan["adjustment_direction"] = np.select(
        [plan["level_shift"] > 1e-9, plan["level_shift"] < -1e-9],
        ["HẠ MỨC (lớp chấm dễ)", "NÂNG MỨC (lớp bị ép điểm)"],
        default="GIỮ MỨC",
    )

    n_adj = int(plan["adjustment_applied"].sum())
    log.info(
        "Giải pháp 2 - kế hoạch: %d/%d lớp được hiệu chỉnh (%.1f%%) | "
        "hạ mức %d | nâng mức %d | giãn lại sigma %d | chạm trần biên độ %d",
        n_adj, len(plan), 100.0 * n_adj / max(len(plan), 1),
        int((plan["level_shift"] > 1e-9).sum()),
        int((plan["level_shift"] < -1e-9).sum()),
        int(plan["rescaled"].sum()),
        int(plan["shift_capped"].sum()),
    )
    return plan


# --------------------------------------------------------------------------
# Áp dụng cấp lượt điểm
# --------------------------------------------------------------------------
def adjust_scores(
    x: np.ndarray,
    level_shift: np.ndarray | float,
    k: np.ndarray | float,
    class_mean: np.ndarray | float,
    *,
    max_total_shift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Phép hiệu chỉnh hai tầng - **nguồn duy nhất** cho cả batch lẫn Web API.

    ``adjusted = centre + k (x - shift - centre)``, ``centre = TB_lớp - shift``;
    rồi chặn tổng biên độ dịch của từng SV và chặn về [0; 10]. Đơn điệu tăng theo
    ``x`` (k > 0, clip đơn điệu) nên bảo toàn thứ hạng trong lớp.

    Trả về ``(chưa chặn, đã chặn)``.
    """
    x = np.asarray(x, dtype="float64")
    centre = np.asarray(class_mean, dtype="float64") - level_shift
    raw = centre + np.asarray(k, dtype="float64") * ((x - level_shift) - centre)
    capped = x + np.clip(raw - x, -max_total_shift, max_total_shift)
    return raw, np.clip(capped, 0.0, cfg.MAX_SCORE_10)


def apply_adjustment(
    df: pd.DataFrame,
    plan: pd.DataFrame,
    *,
    config: cfg.RemediationConfig | None = None,
) -> pd.DataFrame:
    """Áp kế hoạch hiệu chỉnh lên bảng điểm cấp lượt.

    **Không ghi đè ``score_10``.** Thêm các cột song song:
    ``adjusted_score``, ``adjusted_point_4``, ``alpha_credit_weight``,
    ``score_delta``, cùng các cột trung gian để truy vết.
    """
    config = config or cfg.DEFAULT_CONFIG.remediation
    cols = [G.class_key, "gamma", "alpha", "level_shift", "anomaly_shift",
            "cohort_shift", "sigma_gain_k", "shift_capped", "mean_score",
            "anomaly_score", "anomaly_label"]
    out = df.merge(plan[cols], on=G.class_key, how="left", suffixes=("", "_cls"))

    # Lớp không có trong kế hoạch (ví dụ tầng PROJECT, hoặc lớp chưa có điểm):
    # mặc định không hiệu chỉnh.
    out["gamma"] = out["gamma"].fillna(0.0)
    out["alpha"] = out["alpha"].fillna(1.0)
    out["level_shift"] = out["level_shift"].fillna(0.0)
    out["anomaly_shift"] = out["anomaly_shift"].fillna(0.0)
    out["cohort_shift"] = out["cohort_shift"].fillna(0.0)
    out["sigma_gain_k"] = out["sigma_gain_k"].fillna(1.0)
    out["anomaly_score"] = out["anomaly_score"].fillna(0.0)

    x = out[G.score_10]
    class_mean = out["mean_score"].where(out["mean_score"].notna(), x)
    raw_adj, capped_adj = adjust_scores(
        x.to_numpy(dtype="float64"), out["level_shift"].to_numpy(dtype="float64"),
        out["sigma_gain_k"].to_numpy(dtype="float64"), class_mean.to_numpy(dtype="float64"),
        max_total_shift=config.max_total_shift,
    )
    out["raw_total_shift"] = raw_adj - x
    out["total_shift_capped"] = (out["raw_total_shift"].abs() - config.max_total_shift) > 1e-9
    adjusted = pd.Series(capped_adj, index=out.index)

    out[G.adjusted] = adjusted.round(2)
    # Điểm 0 (vắng thi / bỏ học) không phản ánh độ dễ của lớp, giữ nguyên. Lượt
    # "Thi = 0 nhưng HP > 0" vẫn đi qua CÙNG phép biến đổi đơn điệu với cả lớp
    # (điểm quá trình của họ cũng chịu độ dễ của lớp) - nếu giữ nguyên riêng họ,
    # thứ hạng trong lớp có thể bị đảo.
    zero = out[G.score_10].fillna(-1.0) <= 0.0
    out.loc[zero, G.adjusted] = out.loc[zero, G.score_10]
    # Dòng chưa có điểm thì không có điểm hiệu chỉnh.
    out.loc[out[G.score_10].isna(), G.adjusted] = np.nan

    out[G.adjusted_4] = to_point_4(out[G.adjusted])
    out[G.alpha] = out["alpha"]
    out["score_delta"] = out[G.adjusted] - out[G.score_10]

    moved = out["score_delta"].abs() > 0.05
    log.info(
        "Giải pháp 2 - áp dụng: %d/%d lượt điểm thay đổi (%.2f%%) | "
        "biên độ: min %.2f, max %+.2f, |TB| %.3f | chạm trần tổng biên độ %d lượt",
        int(moved.sum()), len(out), 100.0 * moved.mean(),
        float(out["score_delta"].min(skipna=True)),
        float(out["score_delta"].max(skipna=True)),
        float(out["score_delta"].abs().mean(skipna=True)),
        int(out["total_shift_capped"].sum()),
    )
    return out


# --------------------------------------------------------------------------
# REVIEW_REQUIRED: dự báo năng lực và khoảng tin cậy
# --------------------------------------------------------------------------
def flag_review_required(
    df: pd.DataFrame,
    fit: AbilityFit,
    *,
    config: cfg.RemediationConfig | None = None,
    anomaly_flag: float = 0.50,
) -> pd.DataFrame:
    """Gắn cờ ``REVIEW_REQUIRED`` và **đề xuất điểm hiệu chỉnh** cho lượt điểm lệch dự báo.

    Đề bài: *"dùng hồi quy hoặc học máy để dự báo điểm kỳ vọng X̂ từ điểm các
    môn cơ sở ngành. Nếu |X − X̂| vượt khoảng tin cậy 95%, hệ thống gán nhãn
    REVIEW_REQUIRED và đề xuất điểm hiệu chỉnh (Adjusted_Score)."*

    * Dự báo ``X̂ = mu + theta_i^(-c) + delta_c`` với năng lực **leave-one-out**
      (``ability.loo_theta``) - nếu dùng theta thường, mô hình tự bao che ngoại lai.
    * Sai số dự báo ``se = sqrt(sigma_e^2 + Var(theta^(-c)))``: SV ít môn có khoảng
      rộng hơn nên khó bị gắn cờ oan.
    * **Khoảng dự báo conformal** (Lei et al. 2018, *JASA* 113:1094; Barber et al.
      2021, *Ann. Statist.* 49:486 - jackknife+): lấy phân vị 2,5% và 97,5% của
      phần dư LOO chuẩn hoá thực nghiệm thay cho ±1,96. Phần dư điểm học phần lệch
      trái rõ (đuôi trượt môn), nên khoảng đối xứng gắn cờ thừa phía "thấp hơn dự
      báo" và thiếu phía "cao hơn dự báo" - đúng phía cần cho phát hiện lạm phát.
    * ``review_suggested_score``: điểm tham chiếu = cận gần nhất của khoảng dự báo
      (thay đổi nhỏ nhất để nhất quán với năng lực đã thể hiện). Chỉ là **đề xuất
      để rà soát**, không đưa vào TCI - TCI dùng hiệu chỉnh cấp lớp, tránh hiệu
      chỉnh kép và tránh can thiệp điểm cá nhân.
    """
    config = config or cfg.DEFAULT_CONFIG.remediation
    out = df.copy()

    sc = out[G.is_scorable].fillna(False).astype(bool)
    lt = loo_theta(out, fit)
    delta = out[G.class_key].map(fit.delta).astype("float64").fillna(0.0)
    m_other = lt["m_other_courses"]

    out["theta_loo"] = lt["theta_loo"]
    out["m_other_courses"] = m_other
    out["predicted_score"] = (fit.mu + lt["theta_loo"] + delta).clip(0.0, cfg.MAX_SCORE_10)
    out["prediction_error"] = out[G.score_10] - out["predicted_score"]
    s2e = fit.sigma2_e if np.isfinite(fit.sigma2_e) else fit.sigma_resid**2
    se_pred = np.sqrt(s2e + lt["theta_loo_var"])
    out["prediction_se"] = se_pred
    out["prediction_z"] = out["prediction_error"] / se_pred.replace(0, np.nan)

    enough = m_other >= config.review_min_other_courses
    eligible = sc & enough & out["prediction_z"].notna()
    alpha = 1.0 - config.review_level
    if config.review_conformal and int(eligible.sum()) >= 200:
        u = out.loc[eligible, "prediction_z"].to_numpy(dtype="float64")
        n = len(u)
        # Phân vị conformal có hiệu chỉnh hữu hạn mẫu ceil((n+1)(1-a/2))/n.
        q_lo = float(np.quantile(u, max(np.floor((n + 1) * (alpha / 2)) / n, 0.0)))
        q_hi = float(np.quantile(u, min(np.ceil((n + 1) * (1 - alpha / 2)) / n, 1.0)))
    else:
        q_lo, q_hi = -config.review_ci, config.review_ci
    out["prediction_ci_lo"] = (out["predicted_score"] + q_lo * se_pred).clip(0, 10)
    out["prediction_ci_hi"] = (out["predicted_score"] + q_hi * se_pred).clip(0, 10)
    out.attrs["review_quantiles"] = (q_lo, q_hi)

    above = out[G.score_10] > out["prediction_ci_hi"]
    below = out[G.score_10] < out["prediction_ci_lo"]
    out[G.review_flag] = (eligible & (above | below)).fillna(False)
    out["review_suggested_score"] = np.where(
        out[G.review_flag],
        out[G.score_10].clip(out["prediction_ci_lo"], out["prediction_ci_hi"]).round(1),
        np.nan,
    )
    # Ưu tiên rà soát: lớp đã bị gắn cờ bất thường VÀ lượt điểm lệch cùng chiều.
    a_score = out["anomaly_score"] if "anomaly_score" in out.columns else pd.Series(0.0, index=out.index)
    lvl = out["level_shift"] if "level_shift" in out.columns else pd.Series(0.0, index=out.index)
    same_dir = (above & (lvl > 0)) | (below & (lvl < 0))
    out["review_priority"] = np.select(
        [out[G.review_flag] & (a_score.fillna(0) >= anomaly_flag) & same_dir,
         out[G.review_flag]],
        ["CAO", "THƯỜNG"], default="")
    out["review_reason"] = np.select(
        [~sc, ~enough, out[G.review_flag] & above, out[G.review_flag] & below],
        ["không có điểm hợp lệ",
         "chưa đủ học phần khác để dự báo (cần ≥ "
         + str(config.review_min_other_courses) + ")",
         "điểm CAO hơn khoảng dự báo 95%",
         "điểm THẤP hơn khoảng dự báo 95%"],
        default="trong khoảng dự báo 95%",
    )

    n_flag = int(out[G.review_flag].sum())
    n_elig = int(eligible.sum())
    log.info(
        "Giải pháp 2 - REVIEW_REQUIRED: %d/%d lượt đủ điều kiện (%.2f%%) | cao hơn dự báo %d | "
        "thấp hơn dự báo %d | ưu tiên CAO %d | phân vị conformal [%.2f; %.2f]",
        n_flag, n_elig, 100.0 * n_flag / max(n_elig, 1),
        int((out[G.review_flag] & above).sum()), int((out[G.review_flag] & below).sum()),
        int((out["review_priority"] == "CAO").sum()), q_lo, q_hi,
    )
    return out


def verify_adjustment_properties(adjusted_df: pd.DataFrame) -> dict[str, object]:
    """Kiểm chứng ba tính chất bảo đảm của bộ hiệu chỉnh, trên dữ liệu thật.

    Chạy ngay trong pipeline (không chỉ trong unit test) để báo cáo kỹ thuật
    dẫn được số liệu kiểm chứng trên chính bộ dữ liệu của BTC.
    """
    d = adjusted_df[adjusted_df[G.adjusted].notna() & adjusted_df[G.score_10].notna()]

    in_range = bool(d[G.adjusted].between(0.0, cfg.MAX_SCORE_10).all())

    # Bảo toàn thứ hạng: trong mỗi lớp, sắp theo điểm gốc tăng dần thì điểm
    # hiệu chỉnh phải không giảm. KHÔNG kiểm bằng "Spearman == 1": điểm làm tròn
    # 2 chữ số nên hai điểm gốc khác nhau có thể cho cùng điểm hiệu chỉnh - bằng
    # nhau thì được phép, đảo thứ tự thì không. Vector hoá: sắp (lớp, điểm gốc,
    # điểm hiệu chỉnh) rồi xét hiệu liên tiếp trong cùng lớp.
    srt = d.sort_values([G.class_key, G.score_10, G.adjusted], kind="mergesort")
    same_cls = srt[G.class_key].to_numpy()[1:] == srt[G.class_key].to_numpy()[:-1]
    drop = np.diff(srt[G.adjusted].to_numpy(dtype="float64")) < -1e-9
    bad = same_cls & drop
    inv = pd.Series(bad.astype(int), index=srt[G.class_key].to_numpy()[1:]).groupby(level=0).sum()
    n_classes = int(d[G.class_key].nunique())
    monotone = bool(bad.sum() == 0)

    cats = pd.Categorical(d[G.class_key])
    rk_x = d.groupby(G.class_key, observed=True)[G.score_10].rank().to_numpy(dtype="float64")
    rk_a = d.groupby(G.class_key, observed=True)[G.adjusted].rank().to_numpy(dtype="float64")
    rho_arr, n_arr = group_corr(cats.codes.astype(np.intp), rk_x, rk_a, len(cats.categories))
    rho = pd.Series(rho_arr)[n_arr >= 3].dropna()

    # Lớp sạch phải không đổi điểm. Ở chế độ cross_cohort, phép quy về mặt bằng
    # chung áp cho mọi lớp theo thiết kế, nên "sạch" phải tính thêm điều kiện
    # không có dịch chuyển liên khoá.
    clean = d[(d["gamma"] <= 1e-12) & (d["cohort_shift"].abs() <= 1e-12)]
    clean_untouched = bool((clean["score_delta"].abs() < 1e-9).all())

    res = {
        "trong_khoang_0_10": in_range,
        "bao_toan_thu_hang_moi_lop": monotone,
        "so_cap_bi_dao_thu_tu": int(inv.sum()),
        "so_lop_kiem_thu_thu_hang": n_classes,
        "spearman_nho_nhat_co_gia_tri_bang_nhau":
            float(rho.min()) if len(rho) else float("nan"),
        "lop_sach_khong_doi_diem": clean_untouched,
        "so_luot_lop_sach": int(len(clean)),
        "bien_do_dich_lon_nhat": float(d["score_delta"].abs().max()),
    }
    log.info("Giải pháp 2 - kiểm chứng tính chất: %s", res)
    return res
