"""Đánh giá khách quan: cấy bất thường có đáp án + kiểm thử quy mô.

Không có nhãn "lớp gian lận" thật, nên độ chính xác của Giải pháp 1 không thể
đo trực tiếp trên dữ liệu BTC. Cách làm chuẩn trong phát hiện bất thường không
giám sát là **cấy bất thường bán tổng hợp** (semi-synthetic injection): lấy dữ
liệu thật, chọn ngẫu nhiên vài lớp đang bình thường, biến đổi điểm của chúng
theo một kịch bản đã biết, rồi đo bộ phát hiện tìm lại được bao nhiêu.

Kịch bản (mỗi kịch bản ứng với một nguyên nhân trong bối cảnh đề bài)
-------------------------------------------------------------------
=====================  ======================================================
``level_up``           đề dễ / chấm dễ: cộng ``m`` điểm cho mọi thành phần
``level_down``         chấm quá chặt: trừ ``m`` điểm
``lenient_compress``   "cho điểm đồng loạt": dịch +m và nén sigma còn 40%
``process_inflation``  GV tự nâng điểm quá trình (KTTX) thêm ``2m``, HP tính lại
``decouple``           điểm không phản ánh năng lực: xáo trộn điểm trong lớp
=====================  ======================================================

So sánh với **z-score ngây thơ** (TB lớp so với TB của môn, chia cho độ lệch
chuẩn giữa các lớp) - cách mà đề bài gợi ý và đa số giải pháp sẽ dùng.

Kiểm thử quy mô
---------------
``synthetic_raw`` sinh dữ liệu cùng schema với n tuỳ ý (đồ thị SV-lớp thưa như
dữ liệu thật) để đo thời gian chạy ở n = 10^5 .. 10^6 - tiêu chí "xử lý tốt khi
quy mô dữ liệu lớn (n > 10^5)" của thang chấm.

Chạy::

    python -m neu_aip.evaluation benchmark --reps 3
    python -m neu_aip.evaluation scale --rows 100000 1000000
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
import tracemalloc
from typing import Callable

import numpy as np
import pandas as pd

from . import ability, io_layer, preprocess
from . import config as cfg
from . import solution1_anomaly as s1
from .schema import G

log = logging.getLogger(__name__)

KINDS = ("level_up", "level_down", "lenient_compress", "process_inflation", "decouple")
DEFAULT_MAGNITUDES = {
    "level_up": (0.5, 1.0, 1.5),
    "level_down": (0.5, 1.0, 1.5),
    "lenient_compress": (0.5, 1.0, 1.5),
    "process_inflation": (0.5, 1.0, 1.5),
    "decouple": (1.0,),
}

Detector = Callable[[pd.DataFrame], pd.Series]


# --------------------------------------------------------------------------
# Cấy bất thường
# --------------------------------------------------------------------------
def _round_clip(x: pd.Series) -> pd.Series:
    return x.clip(0.0, cfg.MAX_SCORE_10).round(1)


def inject(raw: pd.DataFrame, kind: str, magnitude: float, classes: list[str],
           rng: np.random.Generator) -> pd.DataFrame:
    """Biến đổi điểm của các lớp ``classes`` theo kịch bản ``kind`` (trên dữ liệu thô)."""
    out = raw.copy()
    m = out[G.class_id].isin(classes) & out[G.score_10].gt(0)
    comps = [G.cc, G.kttx1, G.kttx, G.final_exam]
    if kind in ("level_up", "level_down"):
        d = magnitude if kind == "level_up" else -magnitude
        for c in comps + [G.score_10]:
            out.loc[m, c] = _round_clip(out.loc[m, c] + d)
    elif kind == "lenient_compress":
        for cid in classes:
            mm = m & (out[G.class_id] == cid)
            x = out.loc[mm, G.score_10]
            out.loc[mm, G.score_10] = _round_clip(x.mean() + magnitude + 0.4 * (x - x.mean()))
    elif kind == "process_inflation":
        has = m & out[G.kttx].notna() & out[G.final_exam].notna()
        new_k = _round_clip(out.loc[has, G.kttx] + 2.0 * magnitude)
        w = out.loc[has, G.weight_scheme].astype("string").str.extract(
            r"(\d+)/(\d+)/(\d+)").astype("float64") / 100.0
        wk = w[1].fillna(0.4)
        out.loc[has, G.score_10] = _round_clip(
            out.loc[has, G.score_10] + wk * (new_k - out.loc[has, G.kttx]))
        out.loc[has, G.kttx] = new_k
        out.loc[has, G.kttx1] = new_k
    elif kind == "decouple":
        for cid in classes:
            idx = out.index[m & (out[G.class_id] == cid)]
            perm = rng.permutation(idx)
            for c in comps + [G.score_10]:
                out.loc[idx, c] = out.loc[perm, c].to_numpy()
    else:
        raise ValueError(f"Kịch bản không hợp lệ: {kind}")
    return out


# --------------------------------------------------------------------------
# Bộ phát hiện
# --------------------------------------------------------------------------
def model_detector(config: cfg.PipelineConfig | None = None) -> Detector:
    """Bộ phát hiện của hệ thống (Giải pháp 1 đầy đủ, không gồm đối chiếu ML)."""
    config = config or cfg.DEFAULT_CONFIG

    def run(raw: pd.DataFrame) -> pd.Series:
        g = preprocess.build_grades(raw, config=config)
        cw = g[g["stratum"] == "COURSEWORK"].copy()
        fit = ability.fit_ability_leniency(cw, config=config.ability)
        prof = preprocess.class_profile(cw)
        an = s1.detect_anomalies(cw, prof, fit, config=config.anomaly)
        return an.set_index(G.class_key)["anomaly_score"]

    return run


def naive_detector(raw: pd.DataFrame) -> pd.Series:
    """z-score ngây thơ: |TB lớp - TB các lớp cùng môn| / SD giữa các lớp cùng môn.

    Quy về [0, 1] bằng ``|z| / 4`` để dùng chung ngưỡng 0,5 (tương ứng |z| = 2).
    """
    g = preprocess.build_grades(raw)
    sc = g[(g["stratum"] == "COURSEWORK") & g[G.is_scorable]]
    cm = sc.groupby(G.class_key).agg(m=(G.score_10, "mean"), c=(G.course_id, "first"),
                                    n=(G.score_10, "size"))
    grp = cm.groupby("c")["m"]
    sd = grp.transform("std").fillna(cm["m"].std())
    sd = sd.where(sd > 1e-6, cm["m"].std())
    z = (cm["m"] - grp.transform("mean")) / sd
    return (z.abs() / 4.0).clip(0, 1)


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def benchmark(
    *,
    raw: pd.DataFrame | None = None,
    detectors: dict[str, Detector] | None = None,
    kinds: tuple[str, ...] = KINDS,
    magnitudes: dict[str, tuple[float, ...]] | None = None,
    reps: int = 2,
    per_rep: int = 8,
    min_size: int = 25,
    seed: int = 20261216,
    flag: float = 0.5,
    top_frac: float = 0.05,
) -> pd.DataFrame:
    """Recall / AUC / tỷ lệ gắn cờ sai cho từng (kịch bản, cường độ, bộ phát hiện).

    ``recall``: tỷ lệ lớp cấy bị gắn cờ ở ngưỡng của chính bộ phát hiện.
    ``recall_top``: tỷ lệ lớp cấy lọt vào top ``top_frac`` số lớp - so sánh các bộ
    phát hiện ở CÙNG điểm vận hành (cùng độ dài danh sách rà soát).
    ``ty_le_gan_co_goc``: tỷ lệ lớp bị gắn cờ trên dữ liệu gốc (cận trên của dương
    tính giả - bộ phát hiện gắn cờ nhiều sẽ có recall cao một cách "rẻ").
    """
    raw = io_layer.load_grades() if raw is None else raw
    magnitudes = magnitudes or DEFAULT_MAGNITUDES
    if detectors is None:
        fast = dataclasses.replace(cfg.DEFAULT_CONFIG, anomaly=dataclasses.replace(
            cfg.DEFAULT_CONFIG.anomaly, mc_replicates=100))
        detectors = {"he_thong_v2": model_detector(fast), "z_score_ngay_tho": naive_detector}
    rng = np.random.default_rng(seed)

    base = {name: det(raw) for name, det in detectors.items()}
    base_rate = {name: float((sc >= flag).mean()) for name, sc in base.items()}
    sizes = raw[raw[G.score_10] > 0].groupby(G.class_id).size()
    is_proj = raw.groupby(G.class_id)[G.is_project].first()
    eligible = [c for c in sizes.index if sizes[c] >= min_size and not is_proj.get(c, False)
                and all(base[n].get(c, 0.0) < 0.3 for n in base)]
    has_comp = set(raw.loc[raw[G.kttx].notna() & raw[G.final_exam].notna()
                           & raw[G.weight_scheme].notna(), G.class_id])

    rows = []
    for kind in kinds:
        pool = [c for c in eligible if (kind != "process_inflation" or c in has_comp)]
        for mag in magnitudes.get(kind, (1.0,)):
            for rep in range(reps):
                targets = list(rng.choice(pool, size=min(per_rep, len(pool)), replace=False))
                mod = inject(raw, kind, mag, targets, rng)
                for name, det in detectors.items():
                    sc = det(mod)
                    pos = sc.reindex(targets).fillna(0.0).to_numpy()
                    others = sc.drop(index=[t for t in targets if t in sc.index])
                    clean = others[base[name].reindex(others.index).fillna(0) < flag]
                    # Hạng bi quan khi đồng điểm: số lớp có điểm >= điểm lớp cấy.
                    top_k = int(np.ceil(top_frac * len(sc)))
                    allv = np.sort(sc.to_numpy())
                    rank_pess = len(allv) - np.searchsorted(allv, pos, side="left")
                    rows.append({
                        "kich_ban": kind, "cuong_do": mag, "lan": rep, "bo_phat_hien": name,
                        "recall": float((pos >= flag).mean()),
                        "recall_top": float((rank_pess <= top_k).mean()),
                        "ty_le_gan_co_goc": base_rate[name],
                        "auc": _auc(pos, others.to_numpy()),
                        "ty_le_gan_co_sai": float((clean >= flag).mean()),
                        "diem_tb_lop_cay": float(pos.mean()),
                    })
                log.info("benchmark %s m=%.1f lần %d: %s", kind, mag, rep,
                         {r["bo_phat_hien"]: (round(r["recall"], 2), round(r["auc"], 3))
                          for r in rows[-len(detectors):]})
    res = pd.DataFrame(rows)
    return res


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("recall", "recall_top", "auc", "ty_le_gan_co_sai", "ty_le_gan_co_goc")
            if c in res.columns]
    return (res.groupby(["kich_ban", "cuong_do", "bo_phat_hien"])[cols].mean().round(3)
            .reset_index())


# --------------------------------------------------------------------------
# Kiểm thử quy mô
# --------------------------------------------------------------------------
def synthetic_raw(n_rows: int, *, seed: int = 7, class_size: int = 45,
                  courses_per_student: float = 8.0) -> pd.DataFrame:
    """Dữ liệu tổng hợp cùng schema ``io_layer.load_grades`` với ~``n_rows`` dòng."""
    rng = np.random.default_rng(seed)
    n_classes = max(n_rows // class_size, 20)
    n_students = max(int(n_rows / courses_per_student), 50)
    n_courses = max(n_classes // 9, 10)
    theta = rng.normal(0, 0.65, n_students)
    c_course = rng.integers(0, n_courses, n_classes)
    c_year = rng.integers(0, 7, n_classes)
    c_sem = rng.integers(1, 3, n_classes)
    course_eff = rng.normal(0, 0.5, n_courses)
    lenient = rng.normal(0, 0.4, n_classes)
    cls = np.repeat(np.arange(n_classes), class_size)[:n_rows]
    stu = rng.integers(0, n_students, len(cls))
    x = 7.6 + theta[stu] + course_eff[c_course[cls]] + 0.08 * c_year[cls] + lenient[cls] \
        + rng.normal(0, 0.85, len(cls))
    exam = np.clip(np.round(x - 0.5 + rng.normal(0, 0.6, len(cls)), 1), 0, 10)
    kttx = np.clip(np.round(x + 0.6 + rng.normal(0, 0.5, len(cls)), 1), 0, 10)
    ccs = np.clip(np.round(9 + rng.normal(0, 0.7, len(cls)), 1), 0, 10)
    hp = np.clip(np.round(0.1 * ccs + 0.4 * kttx + 0.5 * exam, 1), 0, 10)
    years = np.array([f"{2019 + y}-{2020 + y}" for y in range(7)])
    df = pd.DataFrame({
        G.academic_year: pd.array(years[c_year[cls]], dtype="string"),
        G.semester: c_sem[cls],
        G.course_id: pd.array([f"M{c:04d}" for c in c_course[cls]], dtype="string"),
        G.course_group: pd.array([f"N{c % 8}" for c in c_course[cls]], dtype="string"),
        G.credits: 3,
        G.is_project: False, G.is_ep: False,
        G.class_id: pd.array([f"L{c:06d}" for c in cls], dtype="string"),
        G.class_size_raw: class_size,
        G.student_id: pd.array([f"S{s:07d}" for s in stu], dtype="string"),
        G.cohort: pd.array([f"K{60 + s % 8}" for s in stu], dtype="string"),
        G.faculty: pd.array(["KH06"] * len(cls), dtype="string"),
        G.cc: ccs, G.kttx1: kttx, G.kttx2: np.nan, G.kttx: kttx,
        G.final_exam: exam, G.score_10: hp,
        G.weight_scheme: pd.array(["10/40/50"] * len(cls), dtype="string"),
    })
    return df.drop_duplicates([G.student_id, G.class_id]).reset_index(drop=True)


def scale_test(rows: list[int], *, modes: tuple[str, ...] = ("within_cohort",)) -> pd.DataFrame:
    """Thời gian và bộ nhớ đỉnh của toàn pipeline theo n."""
    from . import pipeline

    out = []
    for n in rows:
        raw = synthetic_raw(n)
        tracemalloc.start()
        t = time.perf_counter()
        shared, res = pipeline.run_all(raw=raw, modes=modes)
        el = time.perf_counter() - t
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out.append({"so_dong": len(raw), "so_lop": raw[G.class_id].nunique(),
                    "so_sv": raw[G.student_id].nunique(), "giay": round(el, 2),
                    "bo_nho_dinh_mb": round(peak / 2**20, 1),
                    **{f"giay_{k}": round(v, 2) for k, v in shared.timings.items()}})
        log.info("Quy mô n=%d: %.2fs, đỉnh %.0f MB", len(raw), el, peak / 2**20)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="neu_aip.evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="cấy bất thường bán tổng hợp")
    b.add_argument("--reps", type=int, default=2)
    b.add_argument("--per-rep", type=int, default=8)
    s = sub.add_parser("scale", help="kiểm thử quy mô trên dữ liệu tổng hợp")
    s.add_argument("--rows", type=int, nargs="+", default=[100_000, 300_000, 1_000_000])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    cfg.ensure_dirs()
    if args.cmd == "benchmark":
        res = benchmark(reps=args.reps, per_rep=args.per_rep)
        summ = summarize(res)
        res.to_csv(cfg.TABLE_DIR / "evaluation_injection_raw.csv", index=False, encoding="utf-8-sig")
        summ.to_csv(cfg.TABLE_DIR / "evaluation_injection.csv", index=False, encoding="utf-8-sig")
        print(summ.to_string(index=False))
    else:
        res = scale_test(args.rows)
        res.to_csv(cfg.TABLE_DIR / "evaluation_scale.csv", index=False, encoding="utf-8-sig")
        print(json.dumps(res.to_dict(orient="records"), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
