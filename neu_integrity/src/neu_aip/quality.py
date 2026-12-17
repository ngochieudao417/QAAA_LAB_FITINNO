"""Kiểm tra chất lượng dữ liệu điểm - lớp phòng thủ đầu tiên.

Bối cảnh đề bài liệt kê ba nguyên nhân gây bất thường điểm: chênh lệch độ khó
đề thi, thiếu nhất quán thang chấm giữa các nhóm lớp, và **lỗi dữ liệu**. Hai
nguyên nhân đầu do Giải pháp 1 phát hiện; nguyên nhân thứ ba phải chặn từ đầu
vào, nếu không nó sẽ bị nhận nhầm thành "lớp bất thường" hoặc "sinh viên bất
thường".

Các kiểm tra (đều vector hoá, O(n)):

==========================  ===================================================
Cờ                          Ý nghĩa
==========================  ===================================================
``qc_component_checked``    Dòng có đủ CC/KTTX/Thi theo cơ cấu trọng số suy ra
``qc_component_mismatch``   Điểm HP lệch điểm tái dựng > ``component_tolerance``
``qc_component_severe``     Lệch >= ``component_severe`` - nghi nhập sai điểm
``qc_exam_absent``          Thi = 0 nhưng HP > 0: vắng thi, HP chỉ còn điểm quá trình
``qc_out_of_range``         Có điểm ngoài [0; 10]
``qc_duplicate``            Một SV xuất hiện nhiều lần trong cùng một lớp học phần
==========================  ===================================================

Thêm hai kiểm tra cấp thực thể: lớp học phần phải thuộc đúng một (năm, học kỳ,
môn) như từ điển dữ liệu cam kết; sinh viên phải thuộc đúng một khoá.

Module **không sửa** dữ liệu gốc - chỉ gắn cờ và báo cáo; quyết định loại dòng
nào khỏi thống kê thuộc về ``preprocess`` (và được ghi rõ trong báo cáo).
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg
from .schema import G

log = logging.getLogger(__name__)

_SCHEME_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")


def parse_weight_scheme(s: pd.Series) -> pd.DataFrame:
    """'10/40/50' -> (0.10, 0.40, 0.50). Chuỗi không hợp lệ hoặc tổng != 100 -> NaN."""
    ext = s.astype("string").str.extract(_SCHEME_RE)
    w = ext.apply(pd.to_numeric, errors="coerce").astype("float64") / 100.0
    w.columns = ["w_cc", "w_kttx", "w_exam"]
    bad = (w.sum(axis=1) - 1.0).abs() > 1e-6
    w.loc[bad] = np.nan
    return w


def reconstruct_score(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Điểm HP tái dựng từ thành phần theo cơ cấu trọng số suy ra của lớp.

    Thành phần có trọng số 0 được phép trống; thành phần có trọng số > 0 mà
    trống thì không tái dựng được (NaN).
    """
    w = parse_weight_scheme(df[G.weight_scheme]).set_axis(df.index)
    parts = {"w_cc": G.cc, "w_kttx": G.kttx, "w_exam": G.final_exam}
    rec = pd.Series(0.0, index=df.index)
    ok = w.notna().all(axis=1)
    for wcol, col in parts.items():
        val = pd.to_numeric(df[col], errors="coerce")
        need = w[wcol] > 0
        ok &= ~(need & val.isna())
        rec = rec + (w[wcol] * val.fillna(0.0))
    return rec.where(ok), w


def annotate(df: pd.DataFrame, config: cfg.QualityConfig | None = None) -> pd.DataFrame:
    """Gắn các cột ``qc_*`` vào bảng điểm (không sửa cột gốc)."""
    config = config or cfg.DEFAULT_CONFIG.quality
    out = df.copy()
    score = pd.to_numeric(out[G.score_10], errors="coerce")

    rec, w = reconstruct_score(out)
    out["score_reconstructed"] = rec.round(2)
    diff = (score - rec).abs()
    checked = rec.notna() & score.notna()
    out["qc_component_checked"] = checked
    out["qc_component_gap"] = diff.where(checked)
    out["qc_component_mismatch"] = checked & (diff > config.component_tolerance)
    out["qc_component_severe"] = checked & (diff >= config.component_severe)

    exam = pd.to_numeric(out[G.final_exam], errors="coerce")
    out["qc_exam_absent"] = (exam == 0) & (score > 0)

    comps = [G.cc, G.kttx1, G.kttx2, G.kttx, G.final_exam, G.score_10]
    rng = pd.DataFrame({c: pd.to_numeric(out[c], errors="coerce") for c in comps})
    out["qc_out_of_range"] = ((rng < 0) | (rng > cfg.MAX_SCORE_10)).any(axis=1)

    out["qc_duplicate"] = out.duplicated([G.student_id, G.class_id], keep=False)
    return out


def class_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Lớp học phần vi phạm cam kết "mỗi lớp thuộc đúng một năm, học kỳ, môn"."""
    g = df.groupby(G.class_id, observed=True)
    nun = g[[G.academic_year, G.semester, G.course_id]].nunique()
    bad = nun[(nun > 1).any(axis=1)]
    return bad.reset_index()


def student_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Sinh viên được ghi nhiều khoá khác nhau."""
    nun = df.groupby(G.student_id, observed=True)[G.cohort].nunique()
    return nun[nun > 1].rename("n_cohorts").reset_index()


def build_report(df: pd.DataFrame, *, max_examples: int = 15) -> dict[str, Any]:
    """Báo cáo chất lượng dữ liệu - nguồn cho endpoint ``/api/v1/data-quality``."""
    if "qc_component_checked" not in df.columns:
        df = annotate(df)
    n = len(df)
    checked = df["qc_component_checked"]
    mism = df["qc_component_mismatch"]
    severe = df["qc_component_severe"]

    by_class = (
        df[checked]
        .groupby(G.class_id, observed=True)
        .agg(n_checked=("qc_component_checked", "size"),
             n_mismatch=("qc_component_mismatch", "sum"),
             max_gap=("qc_component_gap", "max"))
    )
    by_class["mismatch_rate"] = by_class["n_mismatch"] / by_class["n_checked"]
    worst = by_class[by_class["n_mismatch"] > 0].sort_values(
        ["n_mismatch", "max_gap"], ascending=False).head(max_examples)

    ex_cols = [G.class_id, G.student_id, G.cc, G.kttx, G.final_exam, G.score_10,
               "score_reconstructed", G.weight_scheme]
    severe_rows = df.loc[severe, ex_cols].head(max_examples)

    cls_bad = class_consistency(df)
    stu_bad = student_consistency(df)

    def _rec(frame: pd.DataFrame) -> list[dict[str, Any]]:
        frame = frame.astype(object).where(frame.notna(), None)
        return frame.to_dict(orient="records")

    report = {
        "tong_dong": int(n),
        "doi_chieu_thanh_phan": {
            "so_dong_doi_chieu_duoc": int(checked.sum()),
            "ty_le_doi_chieu_duoc_pct": round(100.0 * checked.mean(), 2),
            "so_dong_lech": int(mism.sum()),
            "so_dong_lech_nghiem_trong": int(severe.sum()),
            "ty_le_lech_tren_dong_doi_chieu_pct":
                round(100.0 * mism.sum() / max(int(checked.sum()), 1), 3),
            "lop_co_nhieu_dong_lech": _rec(worst.reset_index().round(3)),
            "vi_du_dong_lech_nghiem_trong": _rec(severe_rows),
        },
        "vang_thi_nhung_co_diem_hp": int(df["qc_exam_absent"].sum()),
        "diem_ngoai_khoang_0_10": int(df["qc_out_of_range"].sum()),
        "dong_trung_sv_lop": int(df["qc_duplicate"].sum()),
        "thieu_diem_hp": int(pd.to_numeric(df[G.score_10], errors="coerce").isna().sum()),
        "diem_hp_bang_0": int((pd.to_numeric(df[G.score_10], errors="coerce") == 0).sum()),
        "lop_vi_pham_mot_nam_hoc_ky_mon": _rec(cls_bad.head(max_examples)),
        "so_lop_vi_pham": int(len(cls_bad)),
        "sinh_vien_nhieu_khoa": int(len(stu_bad)),
        "chinh_sach_xu_ly": [
            "Điểm HP = 0 và (nếu bật) Thi = 0 nhưng HP > 0 được coi là vắng thi: "
            "loại khỏi mọi thống kê phân phối và khỏi mô hình năng lực, đếm riêng.",
            "Dòng lệch thành phần KHÔNG bị loại - chỉ gắn cờ để Phòng Đào tạo đối "
            "chiếu, vì cơ cấu trọng số là suy ra chứ không phải chính thức.",
            "Không sửa bất kỳ giá trị gốc nào.",
        ],
    }
    log.info(
        "Chất lượng dữ liệu: đối chiếu được %d/%d dòng | lệch %d (nghiêm trọng %d) | "
        "vắng thi có HP %d | trùng %d | lớp vi phạm %d",
        int(checked.sum()), n, int(mism.sum()), int(severe.sum()),
        int(df["qc_exam_absent"].sum()), int(df["qc_duplicate"].sum()), len(cls_bad),
    )
    return report
