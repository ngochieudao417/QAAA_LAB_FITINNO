"""Chấm điểm trực tuyến - dùng ĐÚNG các hàm của pipeline batch, không cài đặt lại.

Hai tác vụ cho tích hợp Smart Campus:

* ``classify_student`` - nhận điểm của một sinh viên, trả TCI, khoảng tin cậy,
  xác suất từng mức xếp loại (đề bài: "Web API nhận dữ liệu điểm và trả kết quả
  phân loại").
* ``score_new_class`` - nhận **bảng điểm của một lớp mới** (ví dụ lúc giảng viên
  nộp điểm cuối kỳ) và trả Anomaly Score, nhãn, bằng chứng, kế hoạch hiệu chỉnh
  dựa trên mô hình đã hiệu chuẩn từ dữ liệu lịch sử - phát hiện bất thường
  *trước khi* điểm được công bố, thay vì rà soát hồi tố.

Bản cũ cài đặt lại phép hiệu chỉnh và công thức TCI ngay trong ``web/api.py``
(nguy cơ lệch với báo cáo); bản này gọi ``solution2_remediation.adjust_scores``,
``solution3_tci.band_probabilities``... - một nguồn sự thật duy nhất.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg
from . import preprocess
from . import solution1_anomaly as s1
from . import solution2_remediation as s2
from . import solution3_tci as s3
from .schema import GRADES_COLUMNS, G


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


# --------------------------------------------------------------------------
# Phân loại một sinh viên
# --------------------------------------------------------------------------
def classify_student(
    courses: list[dict[str, Any]],
    result,
    *,
    student_id: str = "SV_MOI",
    config: cfg.PipelineConfig | None = None,
) -> dict[str, Any]:
    """TCI và phân loại cho một danh sách học phần ``{class_id, course_id, score_10, credits, term_index}``."""
    config = config or cfg.DEFAULT_CONFIG
    tci_cfg = config.tci
    rem = config.remediation
    plan = result.plan.set_index(G.class_key)
    max_term = float(pd.to_numeric(result.grades[G.term_index], errors="coerce").max())

    rows: list[dict[str, Any]] = []
    unknown: list[str] = []
    for c in courses:
        x = float(c["score_10"])
        if c["class_id"] in plan.index:
            p = plan.loc[c["class_id"]]
            shift, k, mean = float(p["level_shift"]), float(p["sigma_gain_k"]), float(p["mean_score"])
            alpha, a_score, a_label = float(p["alpha"]), float(p["anomaly_score"]), str(p["anomaly_label"])
        else:
            unknown.append(c["class_id"])
            shift, k, mean, alpha, a_score, a_label = 0.0, 1.0, x, 1.0, 0.0, "UNKNOWN_CLASS"
        adj = float(s2.adjust_scores(np.array([x]), shift, k, mean,
                                     max_total_shift=rem.max_total_shift)[1][0])
        term = max_term if c.get("term_index") is None else float(c["term_index"])
        w_rec = float(s3.recency_weight(np.array([term]), reference_term=max_term,
                                        config=tci_cfg)[0])
        credits = float(c.get("credits") or 3.0)
        rows.append({
            "class_id": c["class_id"], "course_id": c.get("course_id"), "credits": credits,
            "score_10": x, "grade_point_4": float(preprocess.to_point_4(np.array([x]))[0]),
            "adjusted_score": round(adj, 2),
            "adjusted_point_4": float(preprocess.to_point_4(np.array([round(adj, 2)]))[0]),
            "score_delta": round(adj - x, 2), "anomaly_score": round(a_score, 4),
            "anomaly_label": a_label, "alpha_credit_weight": round(alpha, 4),
            "recency_weight": round(w_rec, 4), "w_tci": round(credits * alpha * w_rec, 4),
        })

    t = pd.DataFrame(rows)
    w = t["w_tci"].to_numpy(dtype="float64")
    wn = t["credits"].to_numpy(dtype="float64")
    tci = float(np.average(t["adjusted_point_4"], weights=w)) if w.sum() > 0 else float("nan")
    nominal = float(np.average(t["grade_point_4"], weights=wn)) if wn.sum() > 0 else float("nan")
    n_eff = float(w.sum() ** 2 / np.sum(w**2)) if w.sum() > 0 else 0.0
    sigma_within = float(result.students.attrs.get("sigma_within_student_gp4") or 0.77)
    se = sigma_within / np.sqrt(max(n_eff, 1.0))
    z = 1.959964
    lo, hi = max(0.0, tci - z * se), min(4.0, tci + z * se)

    rated = len(t) >= tci_cfg.min_courses_for_rating
    credits_total = float(t["credits"].sum())
    confidence = str(s3.confidence_tier(np.array([credits_total]), tci_cfg)[0])
    n_bands, ambiguity = s3.band_ambiguity(np.array([lo]), np.array([hi]), np.array([rated]))
    probs = s3.band_probabilities(np.array([tci]), np.array([se]))

    notes: list[str] = []
    if unknown:
        notes.append("Không có dữ liệu bất thường cho các lớp: " + ", ".join(sorted(set(unknown)))
                     + " - điểm giữ nguyên; dùng POST /api/v1/classes/score để chấm lớp mới.")
    if not rated:
        notes.append(f"Chỉ {len(t)} học phần - dưới mức tối thiểu "
                     f"{tci_cfg.min_courses_for_rating} nên không công bố xếp loại.")
    if rated and n_bands[0] >= 3:
        notes.append("Khoảng tin cậy phủ từ 3 mức xếp loại trở lên - chưa xác định được nhãn.")

    band = str(s3._classify_band(np.array([tci]))[0]) if rated else s3.BAND_UNRATED
    return {
        "student_id": student_id,
        "tci": round(tci, 4), "gpa_danh_nghia": round(nominal, 4),
        "tci_delta": round(tci - nominal, 4),
        "tci_ci_lo": round(lo, 4), "tci_ci_hi": round(hi, 4), "tci_se": round(float(se), 4),
        "n_effective": round(n_eff, 3),
        "tci_band": band,
        "nominal_band": str(s3._classify_band(np.array([nominal]))[0]) if rated else s3.BAND_UNRATED,
        "xac_suat_tung_muc": {b: round(float(probs[b][0]), 4) for b in cfg.TCI_BAND_ORDER}
        if rated else None,
        "confidence": confidence,
        "band_ambiguity": str(ambiguity[0]),
        "so_hoc_phan": int(len(t)), "tong_tin_chi": credits_total,
        "so_hoc_phan_bat_thuong": int((t["anomaly_score"] >= config.anomaly.score_flag).sum()),
        "chi_tiet_hoc_phan": t.to_dict(orient="records"),
        "ghi_chu": notes,
    }


# --------------------------------------------------------------------------
# Chấm một lớp mới
# --------------------------------------------------------------------------
def build_class_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Bảng điểm thô (đúng schema ``io_layer.load_grades``) từ payload JSON của một lớp."""
    recs = payload["records"]
    n = len(recs)
    get = lambda r, k: r.get(k)  # noqa: E731
    df = pd.DataFrame({
        G.academic_year: pd.array([payload["academic_year"]] * n, dtype="string"),
        G.semester: [int(payload.get("semester", 1))] * n,
        G.course_id: pd.array([payload["course_id"]] * n, dtype="string"),
        G.course_group: pd.array([payload.get("course_group") or ""] * n, dtype="string"),
        G.credits: [float(payload.get("credits", 3))] * n,
        G.is_project: [bool(payload.get("is_project", False))] * n,
        G.is_ep: [bool(payload.get("is_ep", False))] * n,
        G.class_id: pd.array([payload["class_id"]] * n, dtype="string"),
        G.class_size_raw: [n] * n,
        G.student_id: pd.array([str(get(r, "student_id")) for r in recs], dtype="string"),
        G.cohort: pd.array([get(r, "cohort") for r in recs], dtype="string"),
        G.faculty: pd.array([get(r, "faculty") for r in recs], dtype="string"),
        G.cc: [_num(get(r, "cc")) for r in recs],
        G.kttx1: [_num(get(r, "kttx")) for r in recs],
        G.kttx2: [np.nan] * n,
        G.kttx: [_num(get(r, "kttx")) for r in recs],
        G.final_exam: [_num(get(r, "final_exam")) for r in recs],
        G.score_10: [_num(get(r, "score_10")) for r in recs],
        G.weight_scheme: pd.array([payload.get("weight_scheme")] * n, dtype="string"),
    })
    for c in (G.cc, G.kttx1, G.kttx2, G.kttx, G.final_exam, G.score_10):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df[list(GRADES_COLUMNS.values())]


def score_new_class(
    payload: dict[str, Any],
    result,
    *,
    temporal_mode: str = "within_cohort",
    config: cfg.PipelineConfig | None = None,
) -> dict[str, Any]:
    """Anomaly Score + bằng chứng + kế hoạch hiệu chỉnh cho MỘT lớp mới."""
    config = config or cfg.DEFAULT_CONFIG
    fit, calib = result.fit, result.calibration
    if calib is None:
        raise ValueError("Kết quả chưa có hiệu chuẩn Giải pháp 1 - chạy lại pipeline.")

    raw = build_class_frame(payload)
    if not payload.get("course_group") and "course_group" in result.anomalies.columns:
        known = result.anomalies.loc[result.anomalies["course_id"] == payload["course_id"],
                                     "course_group"]
        if len(known):
            raw[G.course_group] = known.iloc[0]
    g = preprocess.build_grades(raw, config=config, base_year=fit.base_year)
    cw = g[g["stratum"] == "COURSEWORK"].copy()
    notes: list[str] = []
    if cw.empty or not cw[G.is_scorable].any():
        raise ValueError("Lớp không có lượt điểm hợp lệ (đồ án/khoá luận hoặc toàn điểm 0).")

    prof = preprocess.class_profile(cw)
    st = s1.class_statistics(cw, fit, calib=calib, class_prof=prof, config=config.anomaly,
                             theta_source="fit")
    known_share = float(cw.loc[cw[G.is_scorable], G.student_id].map(fit.student_n)
                        .fillna(0).gt(0).mean())
    st["anchor_share"] = known_share
    st["identification"] = "NEO_NANG_LUC" if known_share >= 0.2 else "NHOM_TUONG_DUONG"
    st["in_main_component"] = known_share > 0
    out = s1.score(st, calib, config=config.anomaly, lambda_class=fit.lambda_class,
                   loo_offsets=False)

    rem = dataclasses.replace(config.remediation, temporal_mode=temporal_mode)
    plan = s2.build_class_adjustment_plan(out, fit=fit, config=rem)
    adj = s2.apply_adjustment(cw, plan, config=rem)

    if payload["course_id"] not in set(fit.course_effect.index.astype(str)):
        notes.append("Môn chưa có trong dữ liệu lịch sử - mặt bằng lấy theo nhóm môn / toàn khoa.")
    if known_share < 0.2:
        notes.append(f"Chỉ {100 * known_share:.0f}% SV có điểm lịch sử - so sánh chủ yếu dựa "
                     "trên mặt bằng của môn (giả định nhóm tương đương).")
    max_year = int(max(fit.year_effect.index)) if len(fit.year_effect) else 0
    yc = int(preprocess.start_year(pd.Series([payload["academic_year"]])).iloc[0] - fit.base_year)
    if yc > max_year:
        notes.append("Năm học mới chưa có trong mô hình - dùng mặt bằng của năm gần nhất.")

    row = out.iloc[0]
    keep = ["class_key", "course_id", "academic_year", "semester", "n", "mean_score", "sd_score",
            "a_rate", "fail_rate", "anomaly_score", "anomaly_probability", "anomaly_label",
            "severity", "evidence",
            "dominant_criterion", "combined_z", "z_level", "z_dispersion", "z_a", "z_fail",
            "z_decoupling", "z_component", "expected_mean", "expected_sd", "expected_a_rate",
            "component_driver", "identification", "rule_a_rate_over_control",
            "rule_sigma_collapse", *s1.SUBSCORE_COLS]
    lop = {k: _jsonable(row[k]) for k in keep if k in out.columns}
    p = plan.iloc[0]
    sc = adj[adj[G.score_10].notna()].sort_values(G.score_10, ascending=False)
    return {
        "lop": lop,
        "ke_hoach_hieu_chinh": {k: _jsonable(p[k]) for k in (
            "gamma", "alpha", "level_shift", "score_shift", "sigma_gain_k",
            "adjustment_applied", "adjustment_direction", "temporal_mode") if k in plan.columns},
        "diem": [{"student_id": r[G.student_id], "score_10": _jsonable(r[G.score_10]),
                  "adjusted_score": _jsonable(r[G.adjusted]),
                  "score_delta": _jsonable(r["score_delta"])} for _, r in sc.iterrows()],
        "ghi_chu": notes,
    }


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if v is pd.NA:
        return None
    return v
