"""Làm sạch và làm giàu bảng điểm trước khi vào thuật toán.

Bốn việc quyết định chất lượng mọi kết quả phía sau:

1. **Kiểm tra chất lượng** (module ``quality``): đối chiếu Điểm HP với điểm tái
   dựng từ CC/KTTX/Thi, phát hiện dòng trùng, điểm ngoài khoảng.

2. **Tách "điểm do vắng thi" khỏi phân phối điểm.** Từ điển dữ liệu BTC ghi rõ
   ``Điểm HP = 0`` và ``Thi = 0`` đều gồm cả SV vắng thi/bỏ học. Một SV vắng thi
   nhưng có điểm quá trình sẽ có HP 0,5-4,5 - nếu để nguyên, lớp bình thường có
   vài SV bỏ thi sẽ tụt mean, phình sigma, bị gán UNUSUALLY_STEEP oan, và SV đó
   chiếm chỗ trong danh sách REVIEW_REQUIRED (trên dữ liệu BTC: 178/1.515 cờ cũ
   là SV vắng thi). Ta đánh dấu ``is_absent_like`` và loại khỏi mọi phép tính
   mu, sigma, mô hình năng lực (nhưng vẫn giữ dòng để báo cáo tỷ lệ bỏ học).

3. **Trục thời gian tuyệt đối** ``term_index`` để so sánh một môn qua các năm và
   áp trọng số thời gian trong TCI.

4. **Phân tầng so sánh.** Đồ án/thực tập/khoá luận chấm theo cơ chế khác hẳn học
   phần lớp nên tách riêng (``stratum``).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as cfg
from . import quality
from .schema import G
from .stats_utils import group_corr, group_mean_var

log = logging.getLogger(__name__)

# Giữ tên cũ để không vỡ mã phụ thuộc; giá trị nằm trong config.
CEILING_SCORE = cfg.CEILING_SCORE
FLOOR_SCORE = cfg.FLOOR_SCORE


# --------------------------------------------------------------------------
# Quy đổi thang điểm
# --------------------------------------------------------------------------
def to_point_4(score_10: pd.Series | np.ndarray) -> np.ndarray:
    """Quy đổi thang 10 -> thang 4 theo quy chế đào tạo NEU (vector hoá)."""
    x = np.asarray(score_10, dtype="float64")
    out = np.full(x.shape, np.nan)
    valid = ~np.isnan(x)
    for low, _letter, point in reversed(cfg.GRADE_SCALE_4):
        out = np.where(valid & (x >= low), point, out)
    return out


def to_letter(score_10: pd.Series | np.ndarray) -> np.ndarray:
    x = np.asarray(score_10, dtype="float64")
    out = np.full(x.shape, None, dtype=object)
    valid = ~np.isnan(x)
    for low, letter, _point in reversed(cfg.GRADE_SCALE_4):
        out = np.where(valid & (x >= low), letter, out)
    return out


# --------------------------------------------------------------------------
# Trục thời gian
# --------------------------------------------------------------------------
def start_year(academic_year: pd.Series) -> pd.Series:
    """'2023-2024' -> 2023. Chịu được cả dạng chỉ ghi một năm ('2024')."""
    return pd.to_numeric(
        academic_year.astype("string").str.extract(r"(\d{4})", expand=False),
        errors="coerce",
    )


_start_year = start_year   # tên cũ


def add_term_axis(df: pd.DataFrame, *, base_year: int | None = None) -> pd.DataFrame:
    """Thêm ``term_index`` (số nguyên tăng dần) và ``term_label`` (để hiển thị).

    Học kỳ 3 (hè) được xếp ngay sau học kỳ 2 của cùng năm học. ``base_year``
    cho phép đặt cùng gốc thời gian với mô hình đã khớp khi chấm dữ liệu mới.
    """
    df = df.copy()
    y0 = start_year(df[G.academic_year])
    sem = pd.to_numeric(df[G.semester], errors="coerce").fillna(1).clip(1, 3)
    if base_year is None:
        base_year = int(y0.min()) if y0.notna().any() else 0
    df[G.term_index] = ((y0 - base_year) * 3 + (sem - 1)).astype("float64")
    df[G.term_label] = (
        df[G.academic_year].astype("string") + " HK" + sem.astype("int64").astype("string")
    )
    df.attrs["base_year"] = int(base_year)
    return df


# --------------------------------------------------------------------------
# Làm sạch
# --------------------------------------------------------------------------
def mark_quality_flags(
    df: pd.DataFrame, config: cfg.QualityConfig | None = None
) -> pd.DataFrame:
    """Đánh dấu dòng nào dùng được để tính thống kê điểm.

    ``is_absent_like``: Điểm HP = 0, hoặc (nếu bật) Thi = 0 mà HP > 0. Theo từ
    điển BTC cả hai là hỗn hợp "làm bài được 0" và "vắng thi/bỏ học"; ta không
    phân biệt được nên xử lý bảo thủ: loại khỏi thống kê phân phối, đếm riêng.

    ``is_scorable``: có điểm HP, không absent-like -> dùng cho mọi thuật toán.
    """
    config = config or cfg.DEFAULT_CONFIG.quality
    df = df.copy()
    s = pd.to_numeric(df[G.score_10], errors="coerce")
    absent = s.notna() & (s <= 0.0)
    if config.exam_absent_as_absent and "qc_exam_absent" in df.columns:
        absent |= df["qc_exam_absent"].fillna(False).astype(bool)
    df[G.is_absent_like] = absent
    df[G.is_scorable] = s.notna() & ~absent
    df[G.grade_point_4] = to_point_4(s)
    df[G.letter_grade] = to_letter(s)
    df[G.class_key] = df[G.class_id]
    return df


def add_strata(df: pd.DataFrame) -> pd.DataFrame:
    """Phân tầng so sánh: đồ án/thực tập tách khỏi học phần lớp."""
    df = df.copy()
    df["stratum"] = np.where(df[G.is_project], "PROJECT", "COURSEWORK")
    return df


def build_grades(
    raw_grades: pd.DataFrame,
    *,
    config: cfg.PipelineConfig = cfg.DEFAULT_CONFIG,
    base_year: int | None = None,
) -> pd.DataFrame:
    """Pipeline tiền xử lý đầy đủ cho bảng điểm."""
    df = quality.annotate(raw_grades, config.quality)
    df = add_term_axis(df, base_year=base_year)
    by = df.attrs.get("base_year")
    df = mark_quality_flags(df, config.quality)
    df = add_strata(df)

    # Sĩ số lớp tính lại trên dữ liệu chấm được (khác `class_size_raw` của BTC).
    df["class_size_scorable"] = df.groupby(G.class_key)[G.is_scorable].transform("sum")
    df["student_n_scorable"] = df.groupby(G.student_id)[G.is_scorable].transform("sum")
    df.attrs["base_year"] = by

    log.info(
        "Tiền xử lý: %d dòng | chấm được %d | vắng thi/điểm 0 %d (trong đó Thi=0 mà HP>0: %d) "
        "| thiếu điểm %d",
        len(df), int(df[G.is_scorable].sum()), int(df[G.is_absent_like].sum()),
        int(df["qc_exam_absent"].sum()), int(pd.to_numeric(df[G.score_10],
                                                          errors="coerce").isna().sum()),
    )
    return df


# --------------------------------------------------------------------------
# Hồ sơ lớp học phần
# --------------------------------------------------------------------------
def class_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp mức lớp học phần trên các lượt chấm được - vector hoá hoàn toàn.

    Một dòng cho mỗi lớp, gồm thống kê phân phối mà Giải pháp 1 cần, thống kê
    điểm thành phần (quá trình vs thi) và tỷ lệ vắng thi. Không dùng
    ``groupby.apply`` để giữ O(n) khi mở rộng tới n > 10^6.
    """
    sc = df[df[G.is_scorable]].copy()
    sc["_a"] = sc[G.score_10] >= cfg.A_THRESHOLD_10
    sc["_pass"] = sc[G.score_10] >= cfg.PASS_THRESHOLD_10
    sc["_ceil"] = sc[G.score_10] >= cfg.CEILING_SCORE
    sc["_floor"] = sc[G.score_10] <= cfg.FLOOR_SCORE
    g = sc.groupby(G.class_key, observed=True)

    prof = g.agg(
        academic_year=(G.academic_year, "first"),
        semester=(G.semester, "first"),
        term_index=(G.term_index, "first"),
        term_label=(G.term_label, "first"),
        course_id=(G.course_id, "first"),
        course_group=(G.course_group, "first"),
        credits=(G.credits, "first"),
        is_project=(G.is_project, "first"),
        is_ep=(G.is_ep, "first"),
        stratum=("stratum", "first"),
        n=(G.score_10, "size"),
        mean_score=(G.score_10, "mean"),
        sd_score=(G.score_10, "std"),
        median_score=(G.score_10, "median"),
        min_score=(G.score_10, "min"),
        max_score=(G.score_10, "max"),
        skew=(G.score_10, "skew"),
        a_rate=("_a", "mean"),
        pass_rate=("_pass", "mean"),
        ceiling_mass=("_ceil", "mean"),
        floor_mass=("_floor", "mean"),
        unique_scores=(G.score_10, "nunique"),
    )
    q = g[G.score_10].quantile([0.25, 0.75]).unstack()
    prof["q25"] = q[0.25]
    prof["q75"] = q[0.75]
    prof["fail_rate"] = 1.0 - prof["pass_rate"]

    # Tỷ lệ vắng thi/bỏ học tính trên toàn bộ dòng của lớp (kể cả absent-like).
    allg = df.groupby(G.class_key, observed=True)
    prof["n_rows_total"] = allg.size()
    prof["absent_rate"] = allg[G.is_absent_like].mean()

    prof["sd_score"] = prof["sd_score"].fillna(0.0)
    prof["entropy_scores"] = prof["unique_scores"] / prof["n"].clip(lower=1)

    # --- Điểm thành phần: quá trình (KTTX, GV tự chấm) vs thi (hai GV chấm) ---
    # Từ điển dữ liệu BTC: "điểm quá trình phần lớn do giảng viên tự chấm, điểm
    # thi cuối kỳ do hai giảng viên chấm, nên hai thành phần này không cùng tiêu
    # chuẩn". Đây là dữ liệu neo tự nhiên để phát hiện lạm phát ở thành phần
    # do một người chấm (ý tưởng "điều tiết thống kê" điểm quá trình theo điểm
    # thi của HKEAA / NESA).
    cats = pd.Categorical(sc[G.class_key], categories=prof.index)
    codes = cats.codes.astype(np.intp)
    k = len(prof)
    kttx = pd.to_numeric(sc[G.kttx], errors="coerce").to_numpy(dtype="float64")
    exam = pd.to_numeric(sc[G.final_exam], errors="coerce").to_numpy(dtype="float64")
    both = np.isfinite(kttx) & np.isfinite(exam)
    gap = np.where(both, kttx - exam, np.nan)
    m_k, v_k, _ = group_mean_var(codes, np.where(both, kttx, np.nan), k)
    m_e, v_e, _ = group_mean_var(codes, np.where(both, exam, np.nan), k)
    m_g, v_g, n_g = group_mean_var(codes, gap, k)
    r_ke, _ = group_corr(codes, kttx, exam, k)
    prof["n_components"] = n_g.astype("int64")
    prof["kttx_mean"] = m_k
    prof["kttx_sd"] = np.sqrt(v_k)
    prof["exam_mean"] = m_e
    prof["exam_sd"] = np.sqrt(v_e)
    prof["gap_mean"] = m_g
    prof["gap_var"] = v_g
    prof["kttx_exam_corr"] = r_ke
    return prof.reset_index()
