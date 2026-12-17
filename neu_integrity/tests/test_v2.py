"""Kiểm thử các thành phần mới của phiên bản 2.

* Công cụ thống kê: funnel có phân tán quá mức, co ngót phương sai theo nhóm,
  kết hợp Cauchy, local FDR.
* Chất lượng dữ liệu: tái dựng điểm từ thành phần, vắng thi, trùng lặp.
* Mô hình năng lực: thành phần phương sai EM, liên thông đồ thị, LOO.
* Giải pháp 2-3: hàm hiệu chỉnh dùng chung, xác suất từng mức, khoảng thứ hạng.
* Kiến trúc: lưu/nạp artifact, chấm lớp mới (online) nhất quán với batch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neu_aip import ability, artifacts, preprocess, quality, scoring
from neu_aip import config as cfg
from neu_aip import evaluation as ev
from neu_aip import pipeline
from neu_aip import solution1_anomaly as s1
from neu_aip import solution2_remediation as s2
from neu_aip import solution3_tci as s3
from neu_aip import stats_utils as su
from neu_aip.schema import G


# ==========================================================================
# Dữ liệu tổng hợp có điểm thành phần
# ==========================================================================
def make_raw(n_students: int = 500, n_courses: int = 10, classes_per_course: int = 5,
             seed: int = 11, inflate: dict[str, float] | None = None,
             process_inflate: dict[str, float] | None = None) -> pd.DataFrame:
    """Bảng điểm thô (schema ``io_layer``) có CC/KTTX/Thi và cơ cấu trọng số."""
    rng = np.random.default_rng(seed)
    inflate = inflate or {}
    process_inflate = process_inflate or {}
    theta = rng.normal(0, 0.8, n_students)
    cdiff = rng.normal(0, 0.5, n_courses)
    rows = []
    for ci in range(n_courses):
        for k in range(classes_per_course):
            cid = f"C{ci:02d}{k}"
            size = int(rng.integers(30, 55))
            mem = rng.choice(n_students, size=size, replace=False)
            year = 2019 + (k % 6)
            lat = 7.4 + cdiff[ci] + 0.8 * theta[mem] + rng.normal(0, 0.7, size)
            exam = lat - 0.5 + rng.normal(0, 0.5, size) + inflate.get(cid, 0.0)
            kttx = lat + 0.7 + rng.normal(0, 0.4, size) + inflate.get(cid, 0.0) \
                + process_inflate.get(cid, 0.0)
            ccs = 9.0 + rng.normal(0, 0.5, size)
            exam, kttx, ccs = (np.clip(np.round(v, 1), 0, 10) for v in (exam, kttx, ccs))
            hp = np.clip(np.round(0.1 * ccs + 0.4 * kttx + 0.5 * exam, 1), 0, 10)
            for j, sid in enumerate(mem):
                rows.append({
                    G.academic_year: f"{year}-{year + 1}", G.semester: 1 + (k % 2),
                    G.course_id: f"M{ci:02d}", G.course_group: f"N{ci % 3}", G.credits: 3,
                    G.is_project: False, G.is_ep: False, G.class_id: cid,
                    G.class_size_raw: size, G.student_id: f"S{sid:05d}",
                    G.cohort: f"K{60 + sid % 5}", G.faculty: "KH06",
                    G.cc: ccs[j], G.kttx1: kttx[j], G.kttx2: np.nan, G.kttx: kttx[j],
                    G.final_exam: exam[j], G.score_10: hp[j], G.weight_scheme: "10/40/50",
                })
    df = pd.DataFrame(rows)
    for c in (G.academic_year, G.course_id, G.course_group, G.class_id, G.student_id,
              G.cohort, G.faculty, G.weight_scheme):
        df[c] = df[c].astype("string")
    return df


@pytest.fixture(scope="module")
def raw_infl() -> pd.DataFrame:
    return make_raw(inflate={"C030": 1.8}, process_inflate={"C051": 2.5})


@pytest.fixture(scope="module")
def run_infl(raw_infl):
    small = cfg.PipelineConfig(anomaly=cfg.AnomalyConfig(mc_replicates=80))
    shared, results = pipeline.run_all(raw=raw_infl, config=small, modes=("within_cohort",))
    return shared, results["within_cohort"], small


# ==========================================================================
# Công cụ thống kê
# ==========================================================================
class TestStatsUtils:
    def test_funnel_uoc_luong_dung_tau(self) -> None:
        rng = np.random.default_rng(0)
        n = 4000
        v = rng.uniform(0.01, 0.2, n)
        y = rng.normal(0, np.sqrt(0.09 + v))          # tau thật = 0,3
        for method, tol in (("mad", 0.04), ("dl", 0.06)):
            f = su.fit_funnel(y, v, method=method)
            assert np.sqrt(f.tau2) == pytest.approx(0.3, abs=tol), method
        z = su.fit_funnel(y, v).z(y, v)
        assert np.var(z) == pytest.approx(1.0, abs=0.1)

    def test_funnel_ben_voi_ngoai_lai(self) -> None:
        rng = np.random.default_rng(1)
        v = np.full(800, 0.05)
        y = rng.normal(0, np.sqrt(0.04 + v))
        y[:16] += 5.0                                   # 2% đơn vị bất thường cực đoan
        f = su.fit_funnel(y, v)
        assert np.sqrt(f.tau2) < 0.3, "ngoại lai không được thổi phồng tau"

    def test_cauchy_duoi_h0_gan_deu(self) -> None:
        rng = np.random.default_rng(2)
        p = rng.uniform(size=(20000, 4))
        pc = su.cauchy_combination(p)
        assert np.mean(pc < 0.05) == pytest.approx(0.05, abs=0.01)
        assert np.mean(pc < 0.01) == pytest.approx(0.01, abs=0.004)

    def test_cauchy_mot_p_rat_nho_chi_phoi(self) -> None:
        pc = su.cauchy_combination(np.array([[1e-8, 0.6, 0.7, 0.9]]))
        assert pc[0] < 1e-6

    def test_cauchy_bo_qua_nan(self) -> None:
        a = su.cauchy_combination(np.array([[0.01, np.nan]]))
        b = su.cauchy_combination(np.array([[0.01]]))
        assert a[0] == pytest.approx(b[0])

    def test_co_ngot_phuong_sai_loo(self) -> None:
        """tau^2 riêng của môn không được dùng chính đơn vị đang xét."""
        y = np.array([0.0, 0.1, -0.1, 0.05, 5.0])
        v = np.full(5, 0.01)
        t2, table = su.moderated_group_tau2(y, v, np.array(["M"] * 5), tau2_global=0.0,
                                            prior_df=1e-9)
        assert t2[4] < 0.02, "đơn vị ngoại lai không được làm tăng tau^2 của chính nó"
        assert table["M"] > 1.0, "bảng đầy đủ (cho lớp mới) gồm mọi đơn vị"

    def test_local_fdr_don_dieu_va_trong_0_1(self) -> None:
        rng = np.random.default_rng(3)
        z = np.concatenate([rng.normal(0, 1, 950), rng.normal(5, 1, 50)])
        tg = su.fit_two_group(z)
        grid = np.linspace(-3, 10, 200)
        post = tg.posterior(grid)
        assert np.all((post >= 0) & (post <= 1))
        assert np.all(np.diff(post) >= -1e-12), "bằng chứng mạnh hơn không cho xác suất thấp hơn"
        assert tg.posterior(np.array([7.0]))[0] > 0.9
        assert tg.posterior(np.array([0.0]))[0] < 0.05

    def test_tuong_quan_theo_nhom_khop_numpy(self) -> None:
        rng = np.random.default_rng(4)
        codes = rng.integers(0, 5, 500)
        x, y = rng.normal(size=500), rng.normal(size=500)
        y = y + 0.5 * x
        r, n = su.group_corr(codes, x, y, 5)
        for k in range(5):
            m = codes == k
            assert r[k] == pytest.approx(np.corrcoef(x[m], y[m])[0, 1], abs=1e-10)


# ==========================================================================
# Chất lượng dữ liệu
# ==========================================================================
class TestQuality:
    def test_tai_dung_diem_tu_thanh_phan(self) -> None:
        raw = make_raw(n_courses=2, classes_per_course=2)
        q = quality.annotate(raw)
        assert q["qc_component_checked"].all()
        assert (q["qc_component_gap"] <= 0.051).all()

    def test_phat_hien_nhap_sai_va_vang_thi(self) -> None:
        raw = make_raw(n_courses=2, classes_per_course=2)
        raw.loc[0, G.score_10] = raw.loc[0, G.score_10] - 3.0     # nhập sai
        raw.loc[1, G.final_exam] = 0.0                             # vắng thi
        raw.loc[1, G.score_10] = 3.5
        q = quality.annotate(raw)
        assert q.loc[0, "qc_component_severe"]
        assert q.loc[1, "qc_exam_absent"]
        rep = quality.build_report(q)
        assert rep["doi_chieu_thanh_phan"]["so_dong_lech_nghiem_trong"] >= 1
        assert rep["vang_thi_nhung_co_diem_hp"] == 1

    def test_vang_thi_bi_loai_khoi_thong_ke(self) -> None:
        raw = make_raw(n_courses=2, classes_per_course=2)
        raw.loc[1, G.final_exam] = 0.0
        raw.loc[1, G.score_10] = 3.5
        g = preprocess.build_grades(raw)
        assert g.loc[1, G.is_absent_like] and not g.loc[1, G.is_scorable]

    def test_dong_trung(self) -> None:
        raw = make_raw(n_courses=1, classes_per_course=1)
        dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        assert quality.annotate(dup)["qc_duplicate"].sum() == 2


# ==========================================================================
# Mô hình năng lực
# ==========================================================================
class TestAbilityV2:
    def test_em_uoc_luong_lambda_hop_ly(self) -> None:
        raw = make_raw(n_students=800, n_courses=12, classes_per_course=6)
        g = preprocess.build_grades(raw)
        fit = ability.fit_ability_leniency(g)
        assert fit.converged
        assert 0.25 <= fit.lambda_student <= 10
        assert 0.25 <= fit.lambda_class <= 30
        assert np.isfinite(fit.sigma2_e) and fit.sigma2_e > 0

    def test_lien_thong_tach_dung_hai_cum(self) -> None:
        a = make_raw(n_students=100, n_courses=2, classes_per_course=2, seed=1)
        b = make_raw(n_students=100, n_courses=2, classes_per_course=2, seed=2)
        b[G.student_id] = "X" + b[G.student_id].astype(str)
        b[G.class_id] = "Y" + b[G.class_id].astype(str)
        g = preprocess.build_grades(pd.concat([a, b], ignore_index=True))
        comp = ability.bipartite_components(g)
        assert comp.attrs["n_components"] == 2

    def test_loo_theta_khong_dung_chinh_lop(self) -> None:
        raw = make_raw(n_courses=3, classes_per_course=3)
        g = preprocess.build_grades(raw)
        fit = ability.fit_ability_leniency(g)
        lt = ability.loo_theta(g, fit)
        g2 = g.copy()
        g2.loc[g2.index[0], G.score_10] = 0.5 if g2.loc[g2.index[0], G.score_10] > 5 else 9.9
        g2 = preprocess.mark_quality_flags(g2)
        lt2 = ability.loo_theta(g2, fit)
        assert lt2.loc[g.index[0], "theta_loo"] == pytest.approx(lt.loc[g.index[0], "theta_loo"])

    def test_baseline_nam_moi_mang_tiep_nam_cuoi(self) -> None:
        raw = make_raw(n_courses=3, classes_per_course=6)
        g = preprocess.build_grades(raw)
        fit = ability.fit_ability_leniency(g)
        last = int(max(fit.year_effect.index))
        assert fit.year_effect_for(np.array([last + 3]))[0] == pytest.approx(
            fit.year_effect.loc[last])


# ==========================================================================
# Giải pháp 1 (v2)
# ==========================================================================
class TestSolution1V2:
    def test_tim_lop_lam_phat_va_lop_lech_qua_trinh(self, run_infl) -> None:
        shared, res, _ = run_infl
        an = shared.anomalies.set_index(G.class_key)
        assert an.loc["C030", "anomaly_score"] >= 0.5
        assert an.loc["C030", "anomaly_label"] == s1.LABEL_INFLATION
        assert an.loc["C051", "z_component"] > 3, "điểm quá trình bị nâng phải lộ ở tiêu chí thành phần"
        assert an["anomaly_score"].between(0, 1).all()

    def test_it_duong_tinh_gia(self, run_infl) -> None:
        shared, _, _ = run_infl
        an = shared.anomalies
        others = an[~an[G.class_key].isin(["C030", "C051"])]
        assert (others["anomaly_score"] >= 0.5).mean() <= 0.06

    def test_hieu_chuan_luu_va_nap_lai(self, run_infl) -> None:
        shared, _, _ = run_infl
        c = shared.calibration
        c2 = s1.AnomalyCalibration.from_dict(c.to_dict())
        assert c2.tau_level == pytest.approx(c.tau_level)
        z = np.linspace(-2, 8, 30)
        assert np.allclose(c2.two_group.posterior(z), c.two_group.posterior(z))

    def test_cham_lop_moi_online(self, raw_infl) -> None:
        """Hiệu chuẩn trên dữ liệu KHÔNG có lớp lạm phát, rồi chấm lớp đó như lớp mới
        (đúng tình huống giảng viên nộp điểm) -> phải bị gắn cờ; lớp bình thường thì không."""
        small = cfg.PipelineConfig(anomaly=cfg.AnomalyConfig(mc_replicates=80))
        hist = raw_infl[raw_infl[G.class_id] != "C030"]
        _, results = pipeline.run_all(raw=hist, config=small, modes=("within_cohort",))
        res = results["within_cohort"]

        def payload(cid: str, course: str) -> dict:
            cls = raw_infl[raw_infl[G.class_id] == cid]
            return {
                "class_id": "LMOI", "academic_year": str(cls[G.academic_year].iloc[0]),
                "semester": int(cls[G.semester].iloc[0]), "course_id": course,
                "credits": 3, "weight_scheme": "10/40/50",
                "records": [{"student_id": r[G.student_id], "score_10": r[G.score_10],
                             "cc": r[G.cc], "kttx": r[G.kttx], "final_exam": r[G.final_exam]}
                            for _, r in cls.iterrows()],
            }

        out = scoring.score_new_class(payload("C030", "M03"), res, config=small)
        assert out["lop"]["anomaly_score"] >= 0.5, out["lop"]["evidence"]
        assert out["ke_hoach_hieu_chinh"]["level_shift"] > 0
        assert len(out["diem"]) > 20
        normal = scoring.score_new_class(payload("C032", "M03"), res, config=small)
        assert normal["lop"]["anomaly_score"] < 0.5


# ==========================================================================
# Giải pháp 2-3 (v2)
# ==========================================================================
class TestRemediationTCIV2:
    def test_ham_hieu_chinh_don_dieu_va_bi_chan(self) -> None:
        x = np.linspace(0, 10, 101)
        raw, cap = s2.adjust_scores(x, 1.2, 2.0, 9.0, max_total_shift=2.5)
        assert np.all(np.diff(cap) >= -1e-12)
        assert cap.min() >= 0 and cap.max() <= 10
        assert np.all(np.abs(cap - x) <= 2.5 + 1e-9)

    def test_xac_suat_tung_muc_cong_bang_1(self) -> None:
        p = s3.band_probabilities(np.array([3.4, 2.0, 3.9]), np.array([0.3, 0.1, 0.5]))
        tot = sum(p[b] for b in cfg.TCI_BAND_ORDER)
        assert np.allclose(tot, 1.0)
        assert p["Proficient"][0] == max(p[b][0] for b in cfg.TCI_BAND_ORDER)

    def test_khoang_thu_hang_bao_quanh_thu_hang(self, run_infl) -> None:
        _, res, _ = run_infl
        r = res.students[res.students["is_rated"]]
        inside = (r["rank_tci"] >= r["rank_ci_lo"] - 1) & (r["rank_tci"] <= r["rank_ci_hi"] + 1)
        assert inside.mean() > 0.9

    def test_classify_online_khop_batch(self, run_infl) -> None:
        """Phân loại online một SV bằng chính các lớp của SV đó ~ TCI batch (cùng trọng số)."""
        _, res, small = run_infl
        g = res.grades[res.grades[G.is_scorable]]
        sid = g[G.student_id].value_counts().index[0]
        rows = g[g[G.student_id] == sid]
        courses = [{"class_id": r[G.class_key], "course_id": r[G.course_id],
                    "score_10": r[G.score_10], "credits": r[G.credits],
                    "term_index": r[G.term_index]} for _, r in rows.iterrows()]
        out = scoring.classify_student(courses, res, config=small)
        batch = res.students.set_index(G.student_id).loc[sid, "tci"]
        assert out["tci"] == pytest.approx(batch, abs=0.02)


# ==========================================================================
# Kiến trúc: artifact và đánh giá
# ==========================================================================
class TestArtifactsEvaluation:
    def test_luu_nap_artifact(self, run_infl, tmp_path) -> None:
        shared, res, small = run_infl
        artifacts.save(shared, {"within_cohort": res}, out_dir=tmp_path, config=small)
        loaded = artifacts.load(out_dir=tmp_path, config=small, check=False)
        assert loaded is not None
        r2 = loaded["within_cohort"]
        assert len(r2.students) == len(res.students)
        assert r2.fit.lambda_student == pytest.approx(res.fit.lambda_student)
        assert r2.calibration is not None

    def test_artifact_khong_khop_cau_hinh_thi_bo_qua(self, run_infl, tmp_path) -> None:
        shared, res, small = run_infl
        artifacts.save(shared, {"within_cohort": res}, out_dir=tmp_path, config=small)
        other = cfg.PipelineConfig(anomaly=cfg.AnomalyConfig(score_flag=0.7))
        assert artifacts.load(out_dir=tmp_path, config=other) is None

    def test_cay_bat_thuong_dung_kich_ban(self) -> None:
        raw = make_raw(n_courses=2, classes_per_course=2)
        rng = np.random.default_rng(0)
        cid = "C000"
        up = ev.inject(raw, "level_up", 1.0, [cid], rng)
        m = raw[G.class_id] == cid
        assert up.loc[m, G.score_10].mean() > raw.loc[m, G.score_10].mean() + 0.5
        sh = ev.inject(raw, "decouple", 1.0, [cid], rng)
        assert sorted(sh.loc[m, G.score_10]) == sorted(raw.loc[m, G.score_10])

    def test_du_lieu_tong_hop_quy_mo(self) -> None:
        raw = ev.synthetic_raw(5000)
        assert len(raw) > 4500
        assert set(raw.columns) >= {G.student_id, G.class_id, G.score_10}


# ==========================================================================
# Tín hiệu đối xứng: tỷ lệ A thấp bất thường (lớp chấm chặt)
# ==========================================================================
class TestARateDeficit:
    def test_ty_le_a_sut_duoc_tinh_lop_nang_diem_khong_doi(self) -> None:
        # C070 thuộc môn điểm cao nhất (kỳ vọng tỷ lệ A cao) - hạ điểm làm tỷ lệ A sụt.
        raw = make_raw(inflate={"C070": -1.2, "C041": 1.5})
        small = cfg.PipelineConfig(anomaly=cfg.AnomalyConfig(mc_replicates=60))
        g = preprocess.build_grades(raw, config=small)
        cw = g[g["stratum"] == "COURSEWORK"].copy()
        fit = ability.fit_ability_leniency(cw, config=small.ability)
        prof = preprocess.class_profile(cw)
        res = {}
        for flag in (False, True):
            conf = cfg.AnomalyConfig(mc_replicates=60, a_rate_deficit_signal=flag)
            res[flag] = s1.detect_anomalies(cw, prof, fit, config=conf).set_index(G.class_key)
        off, on = res[False], res[True]
        assert off.loc["C070", "s_a_rate_deficit"] == 0.0
        assert on.loc["C070", "s_a_rate_deficit"] > 0.0
        assert on.loc["C070", "anomaly_score"] >= off.loc["C070", "anomaly_score"]
        assert on.loc["C070", "anomaly_label"] == s1.LABEL_STEEP
        # Lớp bị nâng điểm: tỷ lệ A cao hơn kỳ vọng nên tín hiệu mới không chạm tới.
        assert on.loc["C041", "s_a_rate_deficit"] == 0.0
        assert on.loc["C041", "anomaly_score"] == pytest.approx(off.loc["C041", "anomaly_score"])
        assert cfg.AnomalyConfig().a_rate_deficit_signal          # bật mặc định
