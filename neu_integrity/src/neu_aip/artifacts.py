"""Lưu / nạp mô hình đã khớp và bảng kết quả - "huấn luyện offline, phục vụ online".

Bản cũ: Web API chạy lại toàn bộ pipeline mỗi lần khởi động (~10 s cho hai chế
độ) dù docstring ghi là "nạp kết quả tính sẵn". Bản này:

* ``save`` ghi tham số mô hình (``model.json``), hiệu chuẩn Giải pháp 1, các bảng
  kết quả (parquet) và một ``manifest.json`` gồm **dấu vân tay dữ liệu** (SHA-256
  của tệp điểm) và **dấu vân tay cấu hình**.
* ``load`` chỉ trả kết quả khi cả hai dấu vân tay khớp - đổi dữ liệu hoặc đổi
  một ngưỡng trong ``config.py`` là tự động tính lại, không bao giờ phục vụ kết
  quả cũ một cách âm thầm.

Thư mục mặc định ``data/processed/artifacts`` (ghi đè bằng ``NEU_AIP_ARTIFACT_DIR``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from . import config as cfg
from .ability import AbilityFit
from .schema import G
from .solution1_anomaly import AnomalyCalibration

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
FORMAT_VERSION = 2


def data_fingerprint(raw_dir: Path | None = None) -> str:
    """SHA-256 (16 ký tự đầu) của tệp điểm gốc."""
    path = (raw_dir or cfg.RAW_DIR) / cfg.FILE_GRADES
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _fit_to_dict(fit: AbilityFit) -> dict[str, Any]:
    return {
        "mu": fit.mu, "sigma_resid": fit.sigma_resid, "n_obs": fit.n_obs,
        "n_iter": fit.n_iter, "converged": fit.converged, "explained_var": fit.explained_var,
        "lambda_student": fit.lambda_student, "lambda_class": fit.lambda_class,
        "sigma2_theta": fit.sigma2_theta, "sigma2_delta": fit.sigma2_delta,
        "sigma2_e": fit.sigma2_e, "vc_iterations": fit.vc_iterations,
        "base_year": fit.base_year, "robust_downweighted_share": fit.robust_downweighted_share,
        "year_effect": {str(int(k)): float(v) for k, v in fit.year_effect.items()},
        "semester_effect": {str(int(k)): float(v) for k, v in fit.semester_effect.items()},
        "term_effect": {str(float(k)): float(v) for k, v in fit.term_effect.items()},
    }


def _fit_from(d: dict[str, Any], theta: pd.DataFrame, delta: pd.DataFrame,
              course: pd.DataFrame) -> AbilityFit:
    ye = pd.Series({int(k): v for k, v in d["year_effect"].items()}, dtype="float64").sort_index()
    se = pd.Series({int(k): v for k, v in d["semester_effect"].items()},
                   dtype="float64").sort_index()
    te = pd.Series({float(k): v for k, v in d["term_effect"].items()},
                   dtype="float64").sort_index()
    te.index.name = "term_index"
    te.attrs["year_effect"] = ye.to_dict()
    te.attrs["semester_effect"] = se.to_dict()
    th = theta.set_index(G.student_id)
    de = delta.set_index(G.class_key)
    return AbilityFit(
        mu=d["mu"], theta=th["theta"], delta=de["delta"],
        course_effect=course.set_index(G.course_id)["course_effect"],
        term_effect=te, residual_leniency=de["resid_leniency"],
        sigma_resid=d["sigma_resid"], n_obs=d["n_obs"], n_iter=d["n_iter"],
        converged=d["converged"], explained_var=d["explained_var"],
        lambda_student=d["lambda_student"], lambda_class=d["lambda_class"],
        sigma2_theta=d["sigma2_theta"], sigma2_delta=d["sigma2_delta"],
        sigma2_e=d["sigma2_e"], vc_iterations=d["vc_iterations"],
        student_n=th["n_obs"], class_n=de["n_obs"],
        year_effect=ye, semester_effect=se, base_year=d["base_year"],
        robust_downweighted_share=d["robust_downweighted_share"],
    )


def _to_parquet(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.attrs = {}
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype("string")
    out.to_parquet(path, index=False)


def save(shared, results: dict, *, raw_dir: Path | None = None,
         out_dir: Path | None = None, config: cfg.PipelineConfig | None = None) -> Path:
    """Ghi toàn bộ artifact; trả về đường dẫn manifest."""
    config = config or cfg.DEFAULT_CONFIG
    out_dir = out_dir or cfg.ARTIFACT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fit: AbilityFit = shared.fit

    files: dict[str, str] = {}

    def put(name: str, df: pd.DataFrame) -> None:
        _to_parquet(df, out_dir / name)
        files[name] = name

    put("theta.parquet", pd.DataFrame({G.student_id: fit.theta.index.astype(str),
                                       "theta": fit.theta.to_numpy(),
                                       "n_obs": fit.student_n.reindex(fit.theta.index).to_numpy()}))
    put("delta.parquet", pd.DataFrame({
        G.class_key: fit.delta.index.astype(str), "delta": fit.delta.to_numpy(),
        "resid_leniency": fit.residual_leniency.reindex(fit.delta.index).to_numpy(),
        "n_obs": fit.class_n.reindex(fit.delta.index).to_numpy()}))
    put("course_effect.parquet", pd.DataFrame({
        G.course_id: fit.course_effect.index.astype(str),
        "course_effect": fit.course_effect.to_numpy()}))
    put("anomalies.parquet", shared.anomalies)

    for mode, res in results.items():
        put(f"plan__{mode}.parquet", res.plan)
        put(f"grades__{mode}.parquet", res.grades.drop(
            columns=[c for c in res.grades.columns if c.startswith("_")], errors="ignore"))
        put(f"students__{mode}.parquet", res.students)
        (out_dir / f"summary__{mode}.json").write_text(
            json.dumps(res.summary, ensure_ascii=False, default=_jd), encoding="utf-8")
        files[f"summary__{mode}.json"] = f"summary__{mode}.json"

    model = {
        "fit": _fit_to_dict(fit),
        "calibration": shared.calibration.to_dict(),
        "quality_report": shared.quality_report,
        "anomaly_attrs": {k: v for k, v in shared.anomalies.attrs.items()
                          if k in ("iforest_spearman", "ecod_spearman", "ml_agreement",
                                   "components")},
        "students_attrs": {m: dict(r.students.attrs) for m, r in results.items()},
        "review_quantiles": {m: list(r.grades.attrs.get("review_quantiles", (None, None)))
                             for m, r in results.items()},
    }
    (out_dir / "model.json").write_text(json.dumps(model, ensure_ascii=False, default=_jd),
                                        encoding="utf-8")
    files["model.json"] = "model.json"

    manifest = {
        "format_version": FORMAT_VERSION,
        "package_version": __version__,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_fingerprint": data_fingerprint(raw_dir),
        "config_fingerprint": config.fingerprint(),
        "modes": list(results),
        "files": files,
    }
    path = out_dir / MANIFEST
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Đã lưu artifact (%d tệp) vào %s", len(files), out_dir)
    return path


def read_manifest(out_dir: Path | None = None) -> dict[str, Any] | None:
    p = (out_dir or cfg.ARTIFACT_DIR) / MANIFEST
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load(*, raw_dir: Path | None = None, out_dir: Path | None = None,
         config: cfg.PipelineConfig | None = None, check: bool = True):
    """Nạp kết quả đã lưu. Trả ``None`` nếu thiếu hoặc không khớp dữ liệu/cấu hình."""
    from .pipeline import PipelineResult   # tránh vòng import

    config = config or cfg.DEFAULT_CONFIG
    out_dir = out_dir or cfg.ARTIFACT_DIR
    man = read_manifest(out_dir)
    if man is None or man.get("format_version") != FORMAT_VERSION:
        return None
    if check:
        if man.get("data_fingerprint") != data_fingerprint(raw_dir):
            log.info("Artifact không khớp dữ liệu hiện tại - cần tính lại.")
            return None
        if man.get("config_fingerprint") != config.fingerprint():
            log.info("Artifact không khớp cấu hình hiện tại - cần tính lại.")
            return None
    try:
        model = json.loads((out_dir / "model.json").read_text(encoding="utf-8"))
        fit = _fit_from(model["fit"], pd.read_parquet(out_dir / "theta.parquet"),
                        pd.read_parquet(out_dir / "delta.parquet"),
                        pd.read_parquet(out_dir / "course_effect.parquet"))
        calib = AnomalyCalibration.from_dict(model["calibration"])
        anomalies = pd.read_parquet(out_dir / "anomalies.parquet")
        anomalies.attrs.update(model.get("anomaly_attrs", {}))
        anomalies.attrs["calibration"] = calib
        results = {}
        for mode in man["modes"]:
            students = pd.read_parquet(out_dir / f"students__{mode}.parquet")
            students.attrs.update(model.get("students_attrs", {}).get(mode, {}))
            grades = pd.read_parquet(out_dir / f"grades__{mode}.parquet")
            rq = model.get("review_quantiles", {}).get(mode)
            if rq:
                grades.attrs["review_quantiles"] = tuple(rq)
            results[mode] = PipelineResult(
                mode=mode, grades=grades, anomalies=anomalies,
                plan=pd.read_parquet(out_dir / f"plan__{mode}.parquet"),
                students=students, fit=fit,
                summary=json.loads((out_dir / f"summary__{mode}.json").read_text(
                    encoding="utf-8")),
                calibration=calib, quality_report=model.get("quality_report"),
            )
    except (OSError, KeyError, ValueError) as exc:
        log.warning("Không nạp được artifact (%s) - sẽ tính lại.", exc)
        return None
    log.info("Đã nạp artifact tạo lúc %s (%s)", man.get("created_at"), ", ".join(results))
    return results


def _jd(o: object) -> object:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, dt.date)):
        return o.isoformat()
    return str(o)
