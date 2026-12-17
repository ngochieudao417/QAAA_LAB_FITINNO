"""Điều phối pipeline: nạp -> kiểm tra chất lượng -> mô hình -> 3 giải pháp -> xuất kết quả.

Kiến trúc theo giai đoạn (stage)::

    run_shared()   nạp, chất lượng, tiền xử lý, mô hình năng lực-độ dễ, Giải pháp 1
       │           (không phụ thuộc chế độ hiệu chỉnh -> chỉ chạy MỘT lần)
       ├── run_mode("within_cohort")   Giải pháp 2 + 3
       └── run_mode("cross_cohort")    Giải pháp 2 + 3

Bản cũ chạy lại toàn bộ cho mỗi chế độ (gấp đôi chi phí khi khởi động API).

Chạy::

    python -m neu_aip.pipeline              # cả hai chế độ, lưu bảng + artifact cho API
    python -m neu_aip.pipeline --mode cross_cohort
    python -m neu_aip.pipeline --no-save
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import ability, io_layer, preprocess, quality
from . import config as cfg
from . import solution1_anomaly as s1
from . import solution2_remediation as s2
from . import solution3_tci as s3
from .schema import G

log = logging.getLogger(__name__)


@dataclass
class SharedStages:
    """Sản phẩm của các giai đoạn không phụ thuộc chế độ hiệu chỉnh."""

    grades: pd.DataFrame            # toàn bộ dòng đã tiền xử lý (gồm cả đồ án)
    coursework: pd.DataFrame        # học phần lớp, đã gắn cột mô hình
    projects: pd.DataFrame
    fit: ability.AbilityFit
    anomalies: pd.DataFrame
    calibration: s1.AnomalyCalibration
    quality_report: dict[str, Any]
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Toàn bộ sản phẩm của một lần chạy cho một chế độ hiệu chỉnh."""

    mode: str
    grades: pd.DataFrame            # cấp lượt điểm, đã hiệu chỉnh
    anomalies: pd.DataFrame         # cấp lớp học phần (Giải pháp 1)
    plan: pd.DataFrame              # kế hoạch hiệu chỉnh (Giải pháp 2)
    students: pd.DataFrame          # TCI + phân loại + chẩn đoán (Giải pháp 3)
    fit: ability.AbilityFit
    summary: dict[str, object]
    calibration: s1.AnomalyCalibration | None = None
    quality_report: dict[str, Any] | None = None

    def key_tables(self) -> dict[str, pd.DataFrame]:
        return {
            "solution1_anomaly_ranking": self.anomalies,
            "solution2_adjustment_plan": self.plan,
            "solution3_student_tci": self.students,
            "solution3_band_transition": s3.band_transition_matrix(self.students).reset_index(),
            "solution3_distribution_before_after": s3.distribution_before_after(self.students),
        }


# --------------------------------------------------------------------------
# Giai đoạn dùng chung
# --------------------------------------------------------------------------
def run_shared(
    *,
    raw_dir: Path | None = None,
    config: cfg.PipelineConfig | None = None,
    raw: pd.DataFrame | None = None,
) -> SharedStages:
    """Nạp dữ liệu, kiểm tra chất lượng, khớp mô hình và chạy Giải pháp 1."""
    config = config or cfg.DEFAULT_CONFIG
    timings: dict[str, float] = {}
    t = time.perf_counter()

    raw = io_layer.load_grades(raw_dir) if raw is None else raw
    grades = preprocess.build_grades(raw, config=config)
    report = quality.build_report(grades)
    timings["nap_va_tien_xu_ly"] = time.perf_counter() - t

    # Đồ án/thực tập/khoá luận chấm theo cơ chế khác -> không đưa vào mô hình so sánh.
    coursework = grades[grades["stratum"] == "COURSEWORK"].copy()
    projects = grades[grades["stratum"] == "PROJECT"].copy()
    log.info(
        "Phân tầng: học phần lớp %d lượt / %d lớp | đồ án-thực tập-khoá luận %d lượt",
        len(coursework), coursework[G.class_key].nunique(), len(projects),
    )

    t = time.perf_counter()
    fit = ability.fit_ability_leniency(coursework, config=config.ability)
    coursework = ability.attach_model_columns(coursework, fit)
    timings["mo_hinh_nang_luc"] = time.perf_counter() - t

    t = time.perf_counter()
    class_prof = preprocess.class_profile(coursework)
    anomalies = s1.detect_anomalies(coursework, class_prof, fit, config=config.anomaly)
    calibration = anomalies.attrs["calibration"]
    anomalies = s1.cross_check_isolation_forest(anomalies, config=config.anomaly)
    timings["giai_phap_1"] = time.perf_counter() - t

    return SharedStages(
        grades=grades, coursework=coursework, projects=projects, fit=fit,
        anomalies=anomalies, calibration=calibration, quality_report=report,
        timings=timings,
    )


def run_mode(
    shared: SharedStages,
    temporal_mode: str,
    *,
    config: cfg.PipelineConfig | None = None,
) -> PipelineResult:
    """Giải pháp 2 + 3 cho một chế độ hiệu chỉnh."""
    config = config or cfg.DEFAULT_CONFIG
    rem_cfg = dataclasses.replace(config.remediation, temporal_mode=temporal_mode)
    timings = dict(shared.timings)

    t = time.perf_counter()
    plan = s2.build_class_adjustment_plan(shared.anomalies, fit=shared.fit, config=rem_cfg)
    adjusted = s2.apply_adjustment(shared.coursework, plan, config=rem_cfg)
    adjusted = s2.flag_review_required(adjusted, shared.fit, config=rem_cfg,
                                       anomaly_flag=config.anomaly.score_flag)
    properties = s2.verify_adjustment_properties(adjusted)
    timings["giai_phap_2"] = time.perf_counter() - t

    t = time.perf_counter()
    tci = s3.compute_tci(adjusted, config=config.tci)
    students = s3.build_diagnostic_report(adjusted, tci, config=config.tci)
    timings["giai_phap_3"] = time.perf_counter() - t

    summary = _build_summary(
        mode=temporal_mode, shared=shared, coursework=adjusted, plan=plan,
        students=students, properties=properties, timings=timings, config=config,
    )
    log.info("Chế độ %s hoàn tất: %s", temporal_mode,
             {k: round(v, 2) for k, v in timings.items()})
    return PipelineResult(
        mode=temporal_mode, grades=adjusted, anomalies=shared.anomalies, plan=plan,
        students=students, fit=shared.fit, summary=summary,
        calibration=shared.calibration, quality_report=shared.quality_report,
    )


def run_all(
    *,
    raw_dir: Path | None = None,
    config: cfg.PipelineConfig | None = None,
    modes: tuple[str, ...] = cfg.TEMPORAL_MODES,
    raw: pd.DataFrame | None = None,
) -> tuple[SharedStages, dict[str, PipelineResult]]:
    """Chạy giai đoạn dùng chung một lần rồi rẽ nhánh cho từng chế độ."""
    shared = run_shared(raw_dir=raw_dir, config=config, raw=raw)
    return shared, {m: run_mode(shared, m, config=config) for m in modes}


def run_pipeline(
    *,
    raw_dir: Path | None = None,
    config: cfg.PipelineConfig | None = None,
    temporal_mode: str | None = None,
    raw: pd.DataFrame | None = None,
) -> PipelineResult:
    """Chạy đủ ba giải pháp cho MỘT chế độ (giữ chữ ký cũ)."""
    config = config or cfg.DEFAULT_CONFIG
    mode = temporal_mode or config.remediation.temporal_mode
    shared = run_shared(raw_dir=raw_dir, config=config, raw=raw)
    return run_mode(shared, mode, config=config)


# --------------------------------------------------------------------------
# Tổng hợp số liệu
# --------------------------------------------------------------------------
def _build_summary(
    *, mode: str, shared: SharedStages, coursework: pd.DataFrame, plan: pd.DataFrame,
    students: pd.DataFrame, properties: dict, timings: dict[str, float],
    config: cfg.PipelineConfig,
) -> dict[str, object]:
    """Tổng hợp số liệu then chốt - nguồn duy nhất cho báo cáo và dashboard."""
    grades, projects, anomalies, fit = shared.grades, shared.projects, shared.anomalies, shared.fit
    calib = shared.calibration
    sc = coursework[coursework[G.is_scorable].fillna(False)]
    rated = students[students["is_rated"]]
    a_cfg = config.anomaly

    def pct(x: float) -> float:
        return round(float(x) * 100, 2)

    year_impact = (
        sc.groupby(G.academic_year)
        .agg(diem_goc=(G.score_10, "mean"), diem_hieu_chinh=(G.adjusted, "mean"),
             n=(G.score_10, "size"))
        .assign(chenh=lambda d: d["diem_hieu_chinh"] - d["diem_goc"])
        .round(4)
    )
    cohort_impact = (
        rated.groupby("cohort")
        .agg(n=("tci", "size"), gpa_danh_nghia=("nominal_gpa", "mean"),
             tci=("tci", "mean"))
        .assign(chenh=lambda d: d["tci"] - d["gpa_danh_nghia"])
        .round(4)
    )
    comp_attrs = anomalies.attrs.get("components", {})
    q_lo, q_hi = coursework.attrs.get("review_quantiles", (np.nan, np.nan))
    flagged = anomalies["anomaly_score"] >= a_cfg.score_flag
    rq = shared.quality_report

    return {
        "che_do_hieu_chinh": mode,
        "phien_ban": "2.0.0",
        "thoi_gian_chay_giay": round(sum(timings.values()), 2),
        "thoi_gian_tung_giai_doan": {k: round(v, 3) for k, v in timings.items()},
        "du_lieu": {
            "tong_luot_diem": int(len(grades)),
            "luot_hoc_phan_lop": int(len(coursework)),
            "luot_do_an_thuc_tap": int(len(projects)),
            "luot_cham_duoc": int(len(sc)),
            "luot_diem_0_nghi_vang_thi": int((grades[G.score_10] == 0).sum()),
            "luot_vang_thi_co_diem_hp": int(grades["qc_exam_absent"].sum()),
            "luot_thieu_diem": int(grades[G.score_10].isna().sum()),
            "so_sinh_vien": int(grades[G.student_id].nunique()),
            "so_lop_hoc_phan": int(grades[G.class_key].nunique()),
            "so_mon": int(grades[G.course_id].nunique()),
            "nam_hoc": sorted(grades[G.academic_year].dropna().unique().tolist()),
        },
        "chat_luong_du_lieu": {
            "dong_doi_chieu_thanh_phan": rq["doi_chieu_thanh_phan"]["so_dong_doi_chieu_duoc"],
            "dong_lech_thanh_phan": rq["doi_chieu_thanh_phan"]["so_dong_lech"],
            "dong_lech_nghiem_trong": rq["doi_chieu_thanh_phan"]["so_dong_lech_nghiem_trong"],
            "vang_thi_co_diem_hp": rq["vang_thi_nhung_co_diem_hp"],
            "dong_trung": rq["dong_trung_sv_lop"],
            "lop_vi_pham_mot_nam_hoc_ky_mon": rq["so_lop_vi_pham"],
        },
        "mo_hinh_nang_luc_do_de": {
            "mu": round(fit.mu, 4),
            "sigma_phan_du": round(fit.sigma_resid, 4),
            "r_binh_phuong": round(float(fit.explained_var), 4),
            "so_vong_lap": fit.n_iter,
            "hoi_tu": bool(fit.converged),
            "lambda_sinh_vien_em": round(fit.lambda_student, 3),
            "lambda_lop_em": round(fit.lambda_class, 3),
            "sigma_e": round(float(np.sqrt(fit.sigma2_e)), 4),
            "sigma_theta": round(float(np.sqrt(fit.sigma2_theta)), 4),
            "sigma_delta": round(float(np.sqrt(fit.sigma2_delta)), 4),
            "ty_le_luot_ha_trong_so_huber_pct": pct(fit.robust_downweighted_share),
            "sd_nang_luc_theta": round(float(fit.theta.std()), 4),
            "sd_do_de_delta": round(float(fit.delta.std()), 4),
            "sd_do_de_bat_thuong_r": round(float(fit.residual_leniency.std()), 4),
            "so_thanh_phan_lien_thong": int(comp_attrs.get("n_components", 0)),
            "ty_le_lop_thuoc_thanh_phan_chinh_pct":
                pct(comp_attrs.get("main_share_classes", float("nan"))),
            "so_lop_so_sanh_theo_nhom_tuong_duong":
                int((anomalies.get("identification") == "NHOM_TUONG_DUONG").sum()),
            "hieu_ung_nam_hoc": {str(k): round(v, 4)
                                 for k, v in fit.term_effect.attrs["year_effect"].items()},
            "hieu_ung_hoc_ky": {str(k): round(v, 4)
                                for k, v in fit.term_effect.attrs["semester_effect"].items()},
        },
        "giai_phap_1": {
            "so_lop_cham_diem": int(len(anomalies)),
            "so_lop_gan_co": int(flagged.sum()),
            "ty_le_gan_co_pct": pct(flagged.mean()),
            "so_lop_critical": int((anomalies["severity"] == "CRITICAL").sum()),
            "phan_bo_nhan": anomalies["anomaly_label"].value_counts().to_dict(),
            "diem_bat_thuong_cao_nhat": round(float(anomalies["anomaly_score"].max()), 4),
            "kich_hoat_mot_tieu_chi": anomalies.loc[
                anomalies["single_criterion_trigger"] != "", "single_criterion_trigger"
            ].value_counts().to_dict(),
            "tau_nguyen_nhan_chung_muc_diem": round(calib.tau_level, 4),
            "tau_nguyen_nhan_chung_log_sigma": round(calib.tau_logsd, 4),
            "so_lop_lech_qua_trinh_thi_z3": int((anomalies["z_component"].abs() > 3).sum()),
            "tuong_quan_spearman_voi_isolation_forest":
                round(float(anomalies.attrs.get("iforest_spearman", float("nan"))), 4),
            "tuong_quan_spearman_voi_ecod":
                round(float(anomalies.attrs.get("ecod_spearman", float("nan"))), 4),
            "dong_thuan_ml": anomalies.attrs.get("ml_agreement", {}),
        },
        "giai_phap_2": {
            "so_lop_hieu_chinh": int(plan["adjustment_applied"].sum()),
            "so_lop_ha_muc": int((plan["level_shift"] > 1e-9).sum()),
            "so_lop_nang_muc": int((plan["level_shift"] < -1e-9).sum()),
            "so_lop_gian_lai_sigma": int(plan["rescaled"].sum()),
            "so_lop_cham_tran_bien_do": int(plan["shift_capped"].sum()),
            "luot_diem_thay_doi": int((sc["score_delta"].abs() > 0.05).sum()),
            "ty_le_luot_thay_doi_pct": pct((sc["score_delta"].abs() > 0.05).mean()),
            "diem_tb_goc": round(float(sc[G.score_10].mean()), 4),
            "diem_tb_hieu_chinh": round(float(sc[G.adjusted].mean()), 4),
            "bien_do_dich_lon_nhat": round(float(sc["score_delta"].abs().max()), 4),
            "so_luot_review_required": int(sc[G.review_flag].sum()),
            "review_cao_hon_du_bao": int((sc[G.review_flag] & (sc["prediction_error"] > 0)).sum()),
            "review_thap_hon_du_bao": int((sc[G.review_flag] & (sc["prediction_error"] < 0)).sum()),
            "review_uu_tien_cao": int((sc["review_priority"] == "CAO").sum()),
            "phan_vi_conformal": [round(float(q_lo), 3), round(float(q_hi), 3)],
            "kiem_chung_tinh_chat": properties,
        },
        "giai_phap_3": {
            "so_sinh_vien": int(len(students)),
            "so_sinh_vien_xep_loai_duoc": int(len(rated)),
            "so_sinh_vien_unrated": int((~students["is_rated"]).sum()),
            "tci_trung_binh": round(float(rated["tci"].mean()), 4),
            "gpa_danh_nghia_trung_binh": round(float(rated["nominal_gpa"].mean()), 4),
            "chenh_tci_gpa": round(float(rated["tci"].mean() - rated["nominal_gpa"].mean()), 4),
            "so_sinh_vien_doi_nhan": int(students["band_changed"].sum()),
            "ty_le_doi_nhan_pct": pct(students["band_changed"].sum() / max(len(rated), 1)),
            "phan_bo_tang_tin_cay": students["confidence"].value_counts().to_dict(),
            "ty_le_nhan_vung_theo_tang": {
                k: pct(v) for k, v in
                rated.groupby("confidence")["band_stable"].mean().to_dict().items()
            },
            "xac_suat_nhan_trung_vi": round(float(rated["band_probability"].median()), 4),
            "do_rong_khoang_thu_hang_trung_vi": round(float(
                (rated["rank_ci_hi"] - rated["rank_ci_lo"]).median()), 1)
                if "rank_ci_lo" in rated.columns else None,
            "sigma_trong_sinh_vien_gp4": students.attrs.get("sigma_within_student_gp4"),
            "phan_phoi_truoc_sau":
                s3.distribution_before_after(students).to_dict(orient="records"),
            "ma_tran_chuyen_nhan":
                s3.band_transition_matrix(students).to_dict(orient="index"),
        },
        "tac_dong_theo_nam_hoc": year_impact.reset_index().to_dict(orient="records"),
        "tac_dong_theo_khoa": cohort_impact.reset_index().to_dict(orient="records"),
        "cau_hinh": config.to_dict(),
        "dau_van_tay_cau_hinh": config.fingerprint(),
    }


# --------------------------------------------------------------------------
# Xuất kết quả
# --------------------------------------------------------------------------
def save_outputs(result: PipelineResult, *, suffix: str | None = None) -> dict[str, Path]:
    """Ghi bảng kết quả ra CSV (cho người đọc) và JSON tổng hợp."""
    cfg.ensure_dirs()
    sfx = f"__{suffix}" if suffix else f"__{result.mode}"
    written: dict[str, Path] = {}
    for name, table in result.key_tables().items():
        p = cfg.TABLE_DIR / f"{name}{sfx}.csv"
        table.to_csv(p, index=False, encoding="utf-8-sig")
        written[name] = p
    sp = cfg.TABLE_DIR / f"summary{sfx}.json"
    sp.write_text(json.dumps(result.summary, ensure_ascii=False, indent=2, default=json_default),
                  encoding="utf-8")
    written["summary"] = sp
    log.info("Đã ghi %d tệp kết quả vào %s", len(written), cfg.TABLE_DIR)
    return written


def json_default(o: object) -> object:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


_json_default = json_default   # tên cũ


def compare_modes(within: PipelineResult, cross: PipelineResult) -> pd.DataFrame:
    """So sánh TCI của cùng sinh viên giữa hai chế độ hiệu chỉnh."""
    a = within.students.set_index(G.student_id)
    b = cross.students.set_index(G.student_id)
    out = pd.DataFrame({
        "nominal_gpa": a["nominal_gpa"],
        "tci_within_cohort": a["tci"],
        "tci_cross_cohort": b["tci"].reindex(a.index),
        "band_within_cohort": a["tci_band"],
        "band_cross_cohort": b["tci_band"].reindex(a.index),
        "cohort": a["cohort"],
        "n_courses": a["n_courses"],
        "confidence": a["confidence"],
        "is_rated": a["is_rated"],
    }).reset_index()
    out["delta_cross_vs_within"] = (out["tci_cross_cohort"] - out["tci_within_cohort"]).round(4)
    rated = out[out["is_rated"]]
    log.info(
        "So sánh hai chế độ: tương quan TCI = %.4f | %d/%d SV đổi nhãn khi chuyển sang cross_cohort",
        float(rated["tci_within_cohort"].corr(rated["tci_cross_cohort"])),
        int((rated["band_within_cohort"] != rated["band_cross_cohort"]).sum()), len(rated),
    )
    return out


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="neu_aip.pipeline",
        description="NEU Academic Integrity & True Competency Analytics Platform",
    )
    ap.add_argument("--mode", choices=list(cfg.TEMPORAL_MODES), default=None,
                    help="chỉ chạy một chế độ (mặc định: cả hai)")
    ap.add_argument("--both", action="store_true", help="(giữ cho tương thích) chạy cả hai chế độ")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="thư mục chứa dữ liệu thô của BTC")
    ap.add_argument("--no-save", action="store_true", help="không ghi tệp kết quả")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    modes = (args.mode,) if args.mode and not args.both else cfg.TEMPORAL_MODES
    t0 = time.perf_counter()
    shared, results = run_all(raw_dir=args.raw_dir, modes=modes)
    log.info("Toàn bộ pipeline (%s) hoàn tất trong %.2fs", ", ".join(modes),
             time.perf_counter() - t0)

    if not args.no_save:
        from . import artifacts
        for res in results.values():
            save_outputs(res)
        if len(results) == 2:
            cmp = compare_modes(results["within_cohort"], results["cross_cohort"])
            p = cfg.TABLE_DIR / "compare_temporal_modes.csv"
            cmp.to_csv(p, index=False, encoding="utf-8-sig")
        artifacts.save(shared, results, raw_dir=args.raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
