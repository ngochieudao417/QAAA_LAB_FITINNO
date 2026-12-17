"""Web API + dashboard cho NEU Academic Integrity & True Competency Platform.

Chạy::

    uvicorn web.api:app --port 8000            # hoặc: neu-aip serve

Mở http://localhost:8000 để xem dashboard, http://localhost:8000/docs để xem
tài liệu OpenAPI tự sinh.

Thiết kế (phiên bản 2)
---------------------
* **Phục vụ artifact, không tính lại**: khi khởi động, API nạp mô hình và bảng
  kết quả đã lưu (``neu_aip.artifacts``) - dưới 1 giây. Chỉ khi chưa có artifact,
  hoặc dấu vân tay dữ liệu / cấu hình không khớp, mới chạy pipeline một lần rồi
  lưu lại. Đặt ``NEU_AIP_FORCE_RECOMPUTE=1`` để buộc tính lại.
* **Một nguồn sự thật**: mọi phép tính trực tuyến (phân loại SV, chấm lớp mới)
  gọi đúng hàm của pipeline qua ``neu_aip.scoring``.
* **Chấm lớp mới** (``POST /api/v1/classes/score``): tích hợp với hệ thống quản
  lý đào tạo ở thời điểm giảng viên nộp điểm - cảnh báo trước khi công bố.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd

# Cho phép chạy từ thư mục gốc project mà không cần cài gói.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from neu_aip import __version__  # noqa: E402
from neu_aip import artifacts, pipeline, scoring  # noqa: E402
from neu_aip import config as cfg  # noqa: E402
from neu_aip.schema import G  # noqa: E402

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "static"


# --------------------------------------------------------------------------
# Kho dữ liệu trong bộ nhớ
# --------------------------------------------------------------------------
class Store:
    """Giữ kết quả cho cả hai chế độ hiệu chỉnh; nạp từ artifact nếu còn hợp lệ."""

    def __init__(self) -> None:
        self.results: dict[str, pipeline.PipelineResult] = {}
        self.source = "chưa nạp"
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self.results:
                return
            force = os.environ.get("NEU_AIP_FORCE_RECOMPUTE") == "1"
            loaded = None if force else artifacts.load()
            if loaded:
                self.results, self.source = loaded, "artifact"
            else:
                log.info("Chưa có artifact hợp lệ - chạy pipeline cho cả hai chế độ ...")
                shared, self.results = pipeline.run_all()
                self.source = "tính mới"
                try:
                    artifacts.save(shared, self.results)
                except OSError as exc:      # thư mục chỉ đọc: vẫn phục vụ được
                    log.warning("Không lưu được artifact: %s", exc)
            log.info("Sẵn sàng (%s): %s", self.source, list(self.results))

    def get(self, mode: str) -> pipeline.PipelineResult:
        self.load()
        if mode not in self.results:
            raise HTTPException(400, f"Chế độ không hợp lệ: {mode}")
        return self.results[mode]


STORE = Store()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STORE.load()
    yield


app = FastAPI(
    title="NEU Academic Integrity & True Competency Analytics Platform",
    description=(
        "Phát hiện bất thường điểm, hiệu chỉnh điểm và phân loại năng lực thực chất. "
        "FIT Innovation 2026."
    ),
    version=__version__,
    lifespan=lifespan,
)

ModeQ = Annotated[
    Literal["within_cohort", "cross_cohort"],
    Query(description="Chế độ hiệu chỉnh: trong cùng khoá hay liên khoá"),
]


def _clean(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Thay NaN/inf bằng None, numpy scalar bằng kiểu Python để JSON hợp lệ."""
    out = []
    for r in records:
        row = {}
        for k, v in r.items():
            if isinstance(v, np.generic):
                v = v.item()
            if isinstance(v, float) and not np.isfinite(v):
                v = None
            if v is pd.NA:
                v = None
            row[k] = v
        out.append(row)
    return out


def _cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, 4)


# --------------------------------------------------------------------------
# Hệ thống
# --------------------------------------------------------------------------
@app.get("/api/v1/health", tags=["Hệ thống"])
def health() -> dict[str, Any]:
    man = artifacts.read_manifest() or {}
    return {"status": "ok", "version": __version__, "modes": list(STORE.results),
            "nguon_du_lieu": STORE.source, "artifact_tao_luc": man.get("created_at"),
            "dau_van_tay_du_lieu": man.get("data_fingerprint"),
            "dau_van_tay_cau_hinh": man.get("config_fingerprint")}


@app.get("/api/v1/model", tags=["Hệ thống"])
def model_card(mode: ModeQ = "within_cohort") -> dict[str, Any]:
    """Thẻ mô hình: tham số đã khớp, thành phần phương sai, hiệu chuẩn, liên thông."""
    res = STORE.get(mode)
    fit, calib = res.fit, res.calibration
    s = res.summary
    return {
        "phien_ban": __version__,
        "mo_hinh_nang_luc_do_de": s.get("mo_hinh_nang_luc_do_de"),
        "hieu_chuan_giai_phap_1": None if calib is None else {
            "tau_nguyen_nhan_chung_muc_diem": round(calib.tau_level, 4),
            "tau_nguyen_nhan_chung_log_sigma": round(calib.tau_logsd, 4),
            "so_mon_co_tau_rieng": len(calib.tau_level_course),
            "local_fdr": {"pi0": round(calib.two_group.pi0, 4),
                          "null_thuc_nghiem": [round(calib.two_group.c0, 3),
                                               round(calib.two_group.s0, 3)]}
            if calib.two_group else None,
            "mc_replicates": calib.mc_replicates,
        },
        "giai_phap_2": {k: s["giai_phap_2"].get(k) for k in ("phan_vi_conformal",)},
        "so_quan_sat": fit.n_obs,
        "cau_hinh_dau_van_tay": s.get("dau_van_tay_cau_hinh"),
    }


@app.get("/api/v1/data-quality", tags=["Hệ thống"])
def data_quality(mode: ModeQ = "within_cohort") -> dict[str, Any]:
    """Báo cáo chất lượng dữ liệu: đối chiếu điểm thành phần, vắng thi, trùng lặp."""
    rep = STORE.get(mode).quality_report
    if rep is None:
        raise HTTPException(404, "Chưa có báo cáo chất lượng dữ liệu")
    return rep


# --------------------------------------------------------------------------
# Tổng quan
# --------------------------------------------------------------------------
@app.get("/api/v1/summary", tags=["Tổng quan"])
def summary(mode: ModeQ = "within_cohort") -> dict[str, Any]:
    """Toàn bộ số liệu then chốt của một lần chạy - nguồn dữ liệu cho dashboard."""
    return STORE.get(mode).summary


@app.get("/api/v1/distribution", tags=["Tổng quan"])
def distribution(mode: ModeQ = "within_cohort") -> dict[str, Any]:
    """Phân phối học lực trước / sau hiệu chỉnh, kèm ma trận chuyển nhãn."""
    s = STORE.get(mode).summary
    return {
        "truoc_sau": s["giai_phap_3"]["phan_phoi_truoc_sau"],
        "ma_tran_chuyen_nhan": s["giai_phap_3"]["ma_tran_chuyen_nhan"],
        "tac_dong_theo_khoa": s["tac_dong_theo_khoa"],
        "tac_dong_theo_nam_hoc": s["tac_dong_theo_nam_hoc"],
    }


@app.get("/api/v1/gpa-histogram", tags=["Tổng quan"])
def gpa_histogram(mode: ModeQ = "within_cohort",
                  bins: int = Query(24, ge=4, le=200)) -> dict[str, Any]:
    """Histogram GPA danh nghĩa vs TCI - biểu đồ Before/After chính của báo cáo."""
    st = STORE.get(mode).students
    rated = st[st["is_rated"]]
    edges = np.linspace(0.0, 4.0, bins + 1)
    h_nom, _ = np.histogram(rated["nominal_gpa"].dropna(), bins=edges)
    h_tci, _ = np.histogram(rated["tci"].dropna(), bins=edges)
    return {
        "bin_edges": edges.round(4).tolist(),
        "bin_centers": ((edges[:-1] + edges[1:]) / 2).round(4).tolist(),
        "gpa_danh_nghia": h_nom.tolist(),
        "tci": h_tci.tolist(),
        "nguong_phan_loai": [lo for _n, lo, _h in cfg.TCI_BANDS if lo > 0],
        "n_sinh_vien": int(len(rated)),
    }


# --------------------------------------------------------------------------
# Giải pháp 1
# --------------------------------------------------------------------------
ANOMALY_COLS = [
    "rank", G.class_key, "academic_year", "semester", "course_id", "course_group",
    "n", "mean_score", "sd_score", "a_rate", "fail_rate", "pass_rate",
    "resid_leniency", "level_q_bh", "level_p", "ability_corr", "sigma_ratio",
    "expected_mean", "expected_sd", "expected_a_rate",
    "anomaly_score", "anomaly_probability", "anomaly_label", "severity", "dominant_criterion",
    "combined_z",
    "combined_q", "n_signals_active", "z_level", "z_dispersion", "z_a", "z_fail",
    "z_decoupling", "z_component", "component_driver", "identification",
    "rule_a_rate_over_control", "rule_sigma_collapse",
    "iforest_score", "iforest_outlier", "ecod_score", "evidence",
    *[f"s_{k}" for k in ("level", "dispersion", "a_rate", "decoupling", "shape", "component")],
]


@app.get("/api/v1/anomalies", tags=["Giải pháp 1 - Phát hiện bất thường"])
def list_anomalies(
    mode: ModeQ = "within_cohort",
    label: str | None = Query(None, description="Lọc theo nhãn bất thường"),
    severity: str | None = Query(None, description="OK | WATCH | CRITICAL"),
    academic_year: str | None = None,
    course_id: str | None = None,
    min_score: float = Query(0.0, ge=0.0, le=1.0),
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Bảng xếp hạng lớp học phần nghi vấn, kèm Anomaly Score (xác suất) và giải thích."""
    df = STORE.get(mode).anomalies
    m = df["anomaly_score"] >= min_score
    if label:
        m &= df["anomaly_label"] == label
    if severity:
        m &= df["severity"] == severity
    if academic_year:
        m &= df["academic_year"] == academic_year
    if course_id:
        m &= df["course_id"] == course_id
    sub = df[m]
    page = sub.iloc[offset: offset + limit][_cols(sub, ANOMALY_COLS)]
    return {"total": int(len(sub)), "offset": offset, "limit": limit,
            "items": _clean(page.to_dict(orient="records"))}


@app.get("/api/v1/anomalies/{class_id}", tags=["Giải pháp 1 - Phát hiện bất thường"])
def anomaly_detail(class_id: str, mode: ModeQ = "within_cohort") -> dict[str, Any]:
    """Chi tiết một lớp học phần: mọi tiêu chí, kế hoạch hiệu chỉnh, phân phối trước/sau."""
    res = STORE.get(mode)
    row = res.anomalies[res.anomalies[G.class_key] == class_id]
    if row.empty:
        raise HTTPException(404, f"Không có lớp học phần {class_id}")
    plan = res.plan[res.plan[G.class_key] == class_id]
    grades = res.grades[res.grades[G.class_key] == class_id]
    valid = grades[grades[G.score_10].notna()]
    return {
        "lop": _clean(row.to_dict(orient="records"))[0],
        "ke_hoach_hieu_chinh": (_clean(plan.to_dict(orient="records"))[0]
                                if not plan.empty else None),
        "diem": _clean(
            valid[_cols(valid, [G.student_id, G.cc, G.kttx, G.final_exam, G.score_10,
                                G.grade_point_4, G.adjusted, G.adjusted_4, "score_delta",
                                G.review_flag, "review_suggested_score"])]
            .sort_values(G.score_10, ascending=False).to_dict(orient="records")),
        "thong_ke_truoc_sau": {
            "n": int(len(valid)),
            "tb_goc": _f(valid[G.score_10].mean()),
            "tb_hieu_chinh": _f(valid[G.adjusted].mean()),
            "sigma_goc": _f(valid[G.score_10].std()),
            "sigma_hieu_chinh": _f(valid[G.adjusted].std()),
            "ty_le_A_goc": _f((valid[G.score_10] >= cfg.A_THRESHOLD_10).mean()),
            "ty_le_A_hieu_chinh": _f((valid[G.adjusted] >= cfg.A_THRESHOLD_10).mean()),
        },
    }


class StudentRecord(BaseModel):
    """Một lượt điểm của lớp mới."""

    student_id: str
    score_10: float | None = Field(None, ge=0.0, le=10.0)
    cc: float | None = Field(None, ge=0.0, le=10.0)
    kttx: float | None = Field(None, ge=0.0, le=10.0, description="Điểm quá trình (TB KTTX)")
    final_exam: float | None = Field(None, ge=0.0, le=10.0, description="Điểm thi cuối kỳ")
    cohort: str | None = None
    faculty: str | None = None


class NewClassRequest(BaseModel):
    """Bảng điểm của một lớp học phần mới cần chấm bất thường."""

    class_id: str = Field(..., examples=["LMOI01"])
    academic_year: str = Field(..., examples=["2025-2026"])
    semester: int = Field(1, ge=1, le=3)
    course_id: str = Field(..., examples=["M057"])
    course_group: str | None = None
    credits: float = Field(3.0, gt=0, le=20)
    is_ep: bool = False
    weight_scheme: str | None = Field(None, examples=["10/40/50"])
    mode: Literal["within_cohort", "cross_cohort"] = "within_cohort"
    records: list[StudentRecord] = Field(..., min_length=3, max_length=2000)


@app.post("/api/v1/classes/score", tags=["Giải pháp 1 - Phát hiện bất thường"])
def score_class(req: NewClassRequest) -> dict[str, Any]:
    """Chấm bất thường cho **một lớp mới** bằng mô hình đã hiệu chuẩn.

    Dùng khi giảng viên nộp bảng điểm: trả Anomaly Score (xác suất bất thường),
    nhãn, bằng chứng từng tiêu chí, kế hoạch hiệu chỉnh và điểm đề xuất từng SV.
    """
    res = STORE.get(req.mode)
    try:
        return scoring.score_new_class(req.model_dump(), res, temporal_mode=req.mode)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


# --------------------------------------------------------------------------
# Giải pháp 2
# --------------------------------------------------------------------------
@app.get("/api/v1/adjustment-plan", tags=["Giải pháp 2 - Hiệu chỉnh điểm"])
def adjustment_plan(
    mode: ModeQ = "within_cohort",
    only_applied: bool = True,
    limit: int = Query(100, ge=1, le=1000),
) -> dict[str, Any]:
    """Kế hoạch hiệu chỉnh cấp lớp - Khoa xem và phê duyệt trước khi áp dụng."""
    df = STORE.get(mode).plan
    if only_applied:
        df = df[df["adjustment_applied"]]
    df = df.sort_values("anomaly_score", ascending=False).head(limit)
    return {"total": int(len(df)), "che_do": mode, "items": _clean(df.to_dict(orient="records"))}


@app.get("/api/v1/review-required", tags=["Giải pháp 2 - Hiệu chỉnh điểm"])
def review_required(
    mode: ModeQ = "within_cohort",
    priority: str | None = Query(None, description="CAO | THƯỜNG"),
    limit: int = Query(100, ge=1, le=2000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Lượt điểm nằm ngoài khoảng dự báo 95% (conformal), kèm điểm đề xuất để rà soát."""
    df = STORE.get(mode).grades
    sub = df[df[G.review_flag].fillna(False).astype(bool)].copy()
    if priority:
        sub = sub[sub["review_priority"] == priority]
    sub["abs_z"] = sub["prediction_z"].abs()
    sub = sub.sort_values(["review_priority", "abs_z"], ascending=[True, False])
    cols = [G.student_id, G.class_key, G.course_id, G.term_label, G.score_10,
            "predicted_score", "prediction_ci_lo", "prediction_ci_hi", "prediction_z",
            "review_suggested_score", "review_priority", G.adjusted, "anomaly_label",
            "review_reason"]
    return {"total": int(len(sub)),
            "items": _clean(sub.iloc[offset: offset + limit][_cols(sub, cols)]
                            .to_dict(orient="records"))}


# --------------------------------------------------------------------------
# Giải pháp 3
# --------------------------------------------------------------------------
STUDENT_COLS = [G.student_id, "cohort", "faculty", "tci", "nominal_gpa", "tci_delta",
                "tci_ci_lo", "tci_ci_hi", "tci_se", "tci_band", "nominal_band",
                "band_changed", "band_ambiguity", "band_probability", "p_advanced",
                "p_proficient", "p_intermediate", "p_at_risk", "confidence", "n_courses",
                "credits_total", "n_effective", "n_flagged_courses", "n_review",
                "rank_tci", "rank_nominal", "rank_change", "rank_ci_lo", "rank_ci_hi",
                "is_rated"]


@app.get("/api/v1/students", tags=["Giải pháp 3 - Năng lực thực chất"])
def list_students(
    mode: ModeQ = "within_cohort",
    band: str | None = Query(None, description="Advanced | Proficient | Intermediate | At-Risk"),
    confidence: str | None = Query(None, description="HIGH | MEDIUM | LOW"),
    cohort: str | None = None,
    changed_only: bool = Query(False, description="Chỉ SV đổi nhãn so với GPA danh nghĩa"),
    rated_only: bool = True,
    sort_by: str = Query("tci", description="tci | tci_delta | rank_change | n_courses | ..."),
    descending: bool = True,
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Danh sách phân loại sinh viên theo trình độ thực chất."""
    df = STORE.get(mode).students
    m = pd.Series(True, index=df.index)
    if rated_only:
        m &= df["is_rated"]
    if band:
        m &= df["tci_band"] == band
    if confidence:
        m &= df["confidence"] == confidence
    if cohort:
        m &= df["cohort"] == cohort
    if changed_only:
        m &= df["band_changed"]
    sub = df[m]
    if sort_by not in sub.columns:
        raise HTTPException(400, f"Không sắp xếp được theo {sort_by}")
    sub = sub.sort_values(sort_by, ascending=not descending, na_position="last")
    return {"total": int(len(sub)), "offset": offset, "limit": limit,
            "items": _clean(sub.iloc[offset: offset + limit][_cols(sub, STUDENT_COLS)]
                            .to_dict(orient="records"))}


@app.get("/api/v1/students/{student_id}", tags=["Giải pháp 3 - Năng lực thực chất"])
def student_detail(student_id: str, mode: ModeQ = "within_cohort") -> dict[str, Any]:
    """Báo cáo chẩn đoán cho một sinh viên (Explainable AI)."""
    res = STORE.get(mode)
    row = res.students[res.students[G.student_id] == student_id]
    if row.empty:
        raise HTTPException(404, f"Không có sinh viên {student_id}")
    g = res.grades[res.grades[G.student_id] == student_id]
    g = g[g[G.score_10].notna()].sort_values(G.term_index)
    cols = [G.class_key, G.course_id, G.course_group, G.term_label, G.credits,
            G.score_10, G.grade_point_4, G.adjusted, G.adjusted_4, "score_delta",
            G.alpha, "anomaly_score", "anomaly_label", G.review_flag,
            "predicted_score", "prediction_ci_lo", "prediction_ci_hi",
            "review_suggested_score"]
    return {"sinh_vien": _clean(row.to_dict(orient="records"))[0],
            "hoc_phan": _clean(g[_cols(g, cols)].to_dict(orient="records"))}


class CourseRecord(BaseModel):
    """Một lượt điểm gửi vào để phân loại."""

    class_id: str = Field(..., description="Mã lớp học phần, ví dụ L0170", examples=["L0170"])
    course_id: str | None = Field(None, description="Mã môn, ví dụ M057")
    score_10: float = Field(..., ge=0.0, le=10.0, description="Điểm học phần thang 10")
    credits: float = Field(3.0, gt=0.0, le=20.0, description="Số tín chỉ")
    term_index: float | None = Field(
        None, description="Chỉ số học kỳ tuyệt đối; bỏ trống thì coi là học kỳ mới nhất")


class ClassifyRequest(BaseModel):
    """Yêu cầu phân loại cho một sinh viên."""

    student_id: str = Field("SV_MOI", examples=["SV_MOI"])
    mode: Literal["within_cohort", "cross_cohort"] = "within_cohort"
    courses: list[CourseRecord] = Field(..., min_length=1, max_length=200)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "student_id": "SV_THU_NGHIEM",
                "mode": "within_cohort",
                "courses": [
                    {"class_id": "L0170", "course_id": "M057", "score_10": 9.8, "credits": 3},
                    {"class_id": "L0822", "course_id": "M037", "score_10": 4.0, "credits": 3},
                    {"class_id": "L0168", "course_id": "M002", "score_10": 8.5, "credits": 3},
                ],
            }]
        }
    }


@app.post("/api/v1/classify", tags=["Giải pháp 3 - Năng lực thực chất"])
def classify(req: ClassifyRequest) -> dict[str, Any]:
    """Nhận dữ liệu điểm và trả kết quả phân loại năng lực thực chất (đề bài yêu cầu)."""
    res = STORE.get(req.mode)
    out = scoring.classify_student([c.model_dump() for c in req.courses], res,
                                   student_id=req.student_id)
    out["che_do"] = req.mode
    out["chi_tiet_hoc_phan"] = _clean(out["chi_tiet_hoc_phan"])
    return out


class BatchClassifyRequest(BaseModel):
    items: list[ClassifyRequest] = Field(..., min_length=1, max_length=1000)


@app.post("/api/v1/classify/batch", tags=["Giải pháp 3 - Năng lực thực chất"])
def classify_batch(req: BatchClassifyRequest) -> dict[str, Any]:
    """Phân loại nhiều sinh viên trong một lần gọi (tích hợp hệ thống quản lý đào tạo)."""
    results = []
    for item in req.items:
        res = STORE.get(item.mode)
        out = scoring.classify_student([c.model_dump() for c in item.courses], res,
                                       student_id=item.student_id)
        out.pop("chi_tiet_hoc_phan", None)
        out["che_do"] = item.mode
        results.append(out)
    return {"total": len(results), "items": results}


# --------------------------------------------------------------------------
# Dashboard tĩnh
# --------------------------------------------------------------------------
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    p = STATIC_DIR / "index.html"
    if not p.exists():
        raise HTTPException(404, "Chưa có dashboard tại web/static/index.html")
    return FileResponse(p)
