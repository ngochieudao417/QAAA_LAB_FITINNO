"""Cấu hình tập trung: đường dẫn, ngưỡng, siêu tham số.

Mọi hằng số ảnh hưởng tới kết quả đều nằm ở đây để báo cáo kỹ thuật và code
không bao giờ lệch nhau. Các module thuật toán **không** được tự khai báo hằng
số nghiệp vụ; chúng nhận ``PipelineConfig`` (hoặc một nhánh của nó) qua tham số.

Ghi đè bằng biến môi trường:

* ``NEU_AIP_RAW_DIR``       - thư mục dữ liệu thô của BTC.
* ``NEU_AIP_ARTIFACT_DIR``  - nơi lưu mô hình đã khớp và bảng kết quả cho API.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Đường dẫn
# --------------------------------------------------------------------------
PKG_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_ROOT.parents[1]          # neu_integrity/
REPO_ROOT = PROJECT_ROOT.parent             # thư mục chứa data_raw/

_env_raw = os.environ.get("NEU_AIP_RAW_DIR")
RAW_DIR = (
    Path(_env_raw)
    if _env_raw
    else REPO_ROOT / "data_raw" / "Du_lieu_Ban_Ket_FIT_Innovation"
)

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
_env_art = os.environ.get("NEU_AIP_ARTIFACT_DIR")
ARTIFACT_DIR = Path(_env_art) if _env_art else PROCESSED_DIR / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

FILE_GRADES = "Du_lieu.csv"
FILE_SCHEDULE = "Thoi_khoa_bieu.csv"
FILE_DICT = "Tu_dien_du_lieu.csv"
FILE_XLSX = "Diem_thanh_phan_2019_2026.xlsx"


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, ARTIFACT_DIR, TABLE_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Quy đổi thang 10 -> thang 4 (quy chế đào tạo NEU)
# --------------------------------------------------------------------------
# (ngưỡng dưới trên thang 10, điểm chữ, điểm thang 4)
GRADE_SCALE_4: tuple[tuple[float, str, float], ...] = (
    (8.5, "A", 4.0),
    (8.0, "B+", 3.5),
    (7.0, "B", 3.0),
    (6.5, "C+", 2.5),
    (5.5, "C", 2.0),
    (5.0, "D+", 1.5),
    (4.5, "D", 1.0),
    (0.0, "F", 0.0),
)

PASS_THRESHOLD_10 = 4.5   # đạt học phần
A_THRESHOLD_10 = 8.5      # ngưỡng điểm A theo đề bài [8,5 - 10,0]
MAX_SCORE_10 = 10.0
#: Điểm HP được làm tròn tới 0,1 nên "X >= 8,5" tương đương "điểm tiềm ẩn >= 8,45".
#: Dùng khi tính xác suất kỳ vọng từ mô hình liên tục.
ROUNDING_HALF_STEP = 0.05

#: Ngưỡng đo "khối điểm dồn sát trần" và ảnh phản chiếu "dồn sát sàn".
#: 9,5 là nửa trên của dải điểm A; 5,0 là mép trên của dải D+ - vùng điểm chỉ
#: vừa đủ qua, nơi điểm sẽ dồn lại nếu một lớp bị ép xuống.
CEILING_SCORE = 9.5
FLOOR_SCORE = 5.0

# --------------------------------------------------------------------------
# Ngưỡng phân loại TCI (đề bài vòng Bán kết, mục Giải pháp 3)
# --------------------------------------------------------------------------
TCI_BANDS: tuple[tuple[str, float, float], ...] = (
    ("Advanced", 3.60, 4.01),
    ("Proficient", 3.20, 3.60),
    ("Intermediate", 2.50, 3.20),
    ("At-Risk", -0.01, 2.50),
)
TCI_BAND_ORDER = ("Advanced", "Proficient", "Intermediate", "At-Risk")


@dataclass(frozen=True)
class QualityConfig:
    """Kiểm tra chất lượng dữ liệu (module ``quality``).

    Bối cảnh đề bài nêu rõ "lỗi dữ liệu" là một nguyên nhân gây bất thường điểm,
    nên mọi dòng điểm được đối chiếu với chính các điểm thành phần của nó trước
    khi vào thuật toán.
    """

    #: Sai lệch tối đa (thang 10) giữa Điểm HP và điểm tái dựng từ CC/KTTX/Thi
    #: theo cơ cấu trọng số suy ra. Điểm HP làm tròn 0,1 nên lệch <= 0,1 là bình thường.
    component_tolerance: float = 0.15
    #: Lệch từ mức này trở lên coi là *nghiêm trọng* (nghi nhập sai điểm).
    component_severe: float = 1.0
    #: Coi "Thi = 0 nhưng Điểm HP > 0" là vắng thi (từ điển dữ liệu BTC: "điểm 0
    #: gồm cả vắng thi"). Các dòng này chỉ có điểm quá trình, không phản ánh độ
    #: khó của đề hay năng lực làm bài nên bị loại khỏi thống kê phân phối.
    exam_absent_as_absent: bool = True


@dataclass(frozen=True)
class AbilityModelConfig:
    """Mô hình cộng tính hai chiều: score = mu + theta_student + delta_class."""

    # Số vòng backfitting (alternating least squares).
    max_iter: int = 200
    tol: float = 1e-6
    # Co ngót empirical-Bayes: hệ số = n / (n + lambda), lambda = sigma_e^2 / sigma_hiệu_ứng^2.
    # Đây là giá trị KHỞI ĐẦU; khi ``estimate_variance_components`` bật, lambda
    # được ước lượng lại từ dữ liệu bằng EM (xem ``ability.estimate_variance_components``).
    lambda_student: float = 3.0
    lambda_class: float = 8.0
    estimate_variance_components: bool = True
    vc_max_outer: int = 30
    vc_tol: float = 1e-3
    #: Chặn lambda để EM không suy biến khi một thành phần phương sai rất nhỏ.
    lambda_min: float = 0.25
    lambda_max: float = 60.0
    #: Backfitting bền (Huber/IRLS): giảm ảnh hưởng của lượt điểm ngoại lai
    #: (bỏ thi giữa chừng, nhập sai) lên theta và delta.
    robust: bool = True
    huber_k: float = 1.5
    # Chỉ dùng lượt điểm "chấm được" (xem preprocess.mark_quality_flags) để fit.
    min_class_size: int = 5
    # --- Phân rã delta_c = beta_year + beta_sem + beta_course + r_c ----------
    # Co ngót theo **số lớp** trong nhóm. Một học kỳ chỉ có 1-2 lớp (học kỳ hè)
    # không được phép "hút" toàn bộ độ lệch của chính nó vào hiệu ứng thời gian.
    lambda_year_classes: float = 8.0
    lambda_semester_classes: float = 8.0
    lambda_course_classes: float = 2.0
    decomp_max_iter: int = 60
    decomp_tol: float = 1e-8


@dataclass(frozen=True)
class AnomalyConfig:
    """Giải pháp 1 - phát hiện bất thường."""

    # Lớp nhỏ hơn mức này không đủ lực thống kê -> chiết khấu điểm (vẫn báo cáo).
    min_class_size: int = 15
    #: Lớp nhỏ hơn mức này gán nhãn INSUFFICIENT_DATA.
    tiny_class_size: int = 8
    #: Số SV tối thiểu có "neo" (học phần khác trong dữ liệu) để đo tương quan
    #: với năng lực nền tảng.
    min_anchor_students: int = 8
    # Ngưỡng kiểm soát tỷ lệ điểm A (đề bài gợi ý 60%) - quy tắc nghiệp vụ tuyệt đối.
    a_rate_control: float = 0.60
    fail_rate_control: float = 0.30
    #: Tín hiệu đối xứng của tỷ lệ A: tỷ lệ A THẤP hơn kỳ vọng có ý nghĩa (z_a âm) được
    #: tính vào phía 'chấm chặt' (cùng với tỷ lệ trượt). Lớp bị chấm chặt thường không
    #: tạo ra trượt hàng loạt (điểm TB 7,6 còn xa ngưỡng 4,5) mà làm tỷ lệ A sụt mạnh.
    a_rate_deficit_signal: bool = True
    # Sigma coi là "quá nhỏ" (phân phối bị nén) - cờ cứng theo đúng ngôn ngữ đề bài.
    sigma_critical: float = 0.50
    sigma_critical_evidence: float = 0.85
    # Khối điểm sát trần / sát sàn: quy tắc tuyệt đối bổ sung cho kiểm định.
    ceiling_mass_control: float = 0.25
    floor_mass_control: float = 0.25
    ceiling_score: float = CEILING_SCORE
    floor_score: float = FLOOR_SCORE
    # Mức rời rạc: dưới tỷ lệ (số giá trị điểm khác nhau / sĩ số) này thì coi là
    # điểm bị làm tròn hàng loạt.
    discreteness_control: float = 0.30

    # --- Phân phối null Monte Carlo có điều chỉnh rủi ro ----------------------
    #: Số lớp mô phỏng cho mỗi lớp thật. 200 vòng cho sai số Monte Carlo của
    #: trung bình null ~7% độ lệch chuẩn null - nhỏ so với ngưỡng z = 2.
    mc_replicates: int = 200
    mc_seed: int = 20260911
    #: Bậc tự do tiên nghiệm khi co ngót phương sai "nguyên nhân chung" riêng từng
    #: môn về mức chung (kiểu limma): môn có ít lớp gần như dùng mức chung.
    tau_prior_df: float = 4.0
    #: Cộng thêm phương sai nguyên nhân chung riêng từng môn cho MỌI tiêu chí (ngoài
    #: phần đã đưa vào null Monte Carlo cho mức điểm và độ phân tán).
    criterion_course_variance: bool = False
    #: Cách hợp nhất các tiêu chí thành Anomaly Score:
    #: * "weighted" (mặc định) - trung bình có trọng số các điểm thành phần (đã hiệu
    #:   chuẩn trên thang z), cộng hưởng và sàn "một tiêu chí vượt giới hạn kiểm soát".
    #: * "posterior" - xác suất hậu nghiệm (1 - local FDR) trên bằng chứng kết hợp Cauchy.
    #: Đánh giá bán tổng hợp (``neu_aip.evaluation``) chọn "weighted": AUC 0,774 so với
    #: 0,696 của "posterior" - xác suất hậu nghiệm dồn đa số lớp về đúng 0 nên mất
    #: thông tin xếp hạng. Xác suất hậu nghiệm vẫn được báo cáo ở cột
    #: ``anomaly_probability`` để diễn giải.
    score_method: str = "weighted"

    # --- Funnel plot có hiệu chỉnh phân tán quá mức (Spiegelhalter 2005) ------
    #: Tỷ lệ winsor hai đầu khi ước lượng tau^2 (phân tán "nguyên nhân chung"
    #: giữa các lớp) - để chính các lớp bất thường không thổi phồng tau^2.
    funnel_winsor: float = 0.10
    #: Hàm dốc trên thang z đã hiệu chỉnh: |z| <= knee -> 0 bằng chứng; >= sat -> 1.
    #: knee = 2 ~ giới hạn cảnh báo 95%; sat = 4 vượt xa giới hạn kiểm soát 99,8% (3,09).
    z_knee: float = 2.0
    z_sat: float = 4.0

    # Hợp nhất tín hiệu: trọng số của từng thành phần trong Anomaly Score.
    # Tín hiệu không đo được ở một lớp (thiếu điểm thành phần, thiếu SV có neo)
    # bị loại khỏi mẫu số thay vì ngầm tính bằng 0.
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "level": 0.27,        # S1 - lệch mức so với mặt bằng (z, p-value)
            "dispersion": 0.17,   # S2 - nén / giãn bất thường của sigma
            "a_rate": 0.16,       # S2 - tỷ lệ A / tỷ lệ trượt vượt giới hạn kiểm soát
            "decoupling": 0.14,   # S3 - bất tương quan với năng lực nền tảng
            "shape": 0.12,        # bổ sung - biến dạng phân phối
            "component": 0.14,    # bổ sung - lệch giữa điểm quá trình và điểm thi
        }
    )
    # Hàm dốc trong đơn vị nghiệp vụ cho các quy tắc tuyệt đối.
    ramps: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            # Tỷ lệ A vượt ngưỡng kiểm soát 60% của đề bài: 85% A -> bằng chứng tối đa.
            "a_rate_absolute": (0.0, 0.25),
            "fail_rate_absolute": (0.0, 0.25),
            # Khối điểm >= 9,5 / <= 5,0 vượt ngưỡng tuyệt đối.
            "ceiling": (0.0, 0.35),
            "floor": (0.0, 0.35),
            # 0,30 - (số giá trị điểm khác nhau / sĩ số).
            "discreteness": (0.0, 0.20),
            # |độ lệch| của phân phối điểm trong lớp.
            "skewness": (1.0, 2.5),
        }
    )
    #: Trộn các thành phần của tín hiệu hình dạng: đuôi phân phối, rời rạc, độ lệch.
    shape_mix: tuple[float, float, float] = (0.45, 0.30, 0.25)
    shape_tail_alone: float = 0.90
    # Thưởng cộng hưởng khi nhiều tín hiệu độc lập cùng bật.
    resonance_bonus_per_signal: float = 0.05
    subscore_active_threshold: float = 0.50
    #: "Một tiêu chí đủ mạnh tự nó đã là căn cứ rà soát" - đúng tinh thần biểu đồ
    #: kiểm soát Shewhart: một điểm vượt giới hạn kiểm soát 99,8% (|z| > 3,09) là
    #: nguyên nhân đặc biệt cần điều tra. Áp cho các tín hiệu trong
    #: ``single_criterion_signals`` khi bằng chứng >= ``single_criterion_min_evidence``
    #: (z >= 3,2 với knee=2, sat=4) và q-value BH trong cùng tiêu chí <
    #: ``single_criterion_max_q`` (mặc định 1,0 = theo quy ước SPC, không thêm FDR;
    #: đặt 0,05 nếu muốn kiểm soát tỷ lệ phát hiện sai). Điểm được nâng sàn lên e * weight.
    single_criterion_signals: tuple[str, ...] = (
        "level", "dispersion", "a_rate", "decoupling", "component")
    single_criterion_weight: float = 0.55
    single_criterion_min_evidence: float = 0.60
    single_criterion_max_q: float = 1.0
    # Chiết khấu điểm cho lớp không đủ lực thống kê (n < min_class_size).
    low_power_discount: float = 0.50
    # Ngưỡng gán nhãn / báo cáo.
    score_flag: float = 0.50       # >= : đưa vào danh sách nghi vấn
    score_critical: float = 0.70   # >= : ưu tiên rà soát
    # Lớp bị gắn cờ được gán nhãn theo HƯỚNG (HIGH_INFLATION / UNUSUALLY_STEEP) khi
    # lệch mức có ý nghĩa (p hai phía <= level_label_max_p) và đủ lớn về nghiệp vụ
    # (>= level_label_min_dev điểm), hoặc tỷ lệ A / tỷ lệ trượt vượt kỳ vọng với
    # z >= direction_rate_z cùng chiều với mức điểm. Còn lại: SUSPICIOUS_DISTRIBUTION.
    level_label_max_p: float = 0.05
    level_label_min_dev: float = 0.50
    direction_rate_z: float = 2.0
    level_label_min_subscore: float = 0.45
    #: Ngưỡng điểm thành phần để một tín hiệu được nhắc trong chuỗi bằng chứng.
    evidence_min_subscore: float = 0.45
    # Cross-check ML không giám sát.
    iforest_contamination: float = 0.10
    iforest_random_state: int = 20260911
    iforest_n_estimators: int = 300


#: Hai chế độ hiệu chỉnh theo trục thời gian. Đây là quyết định thiết kế quan
#: trọng nhất của Giải pháp 2, vì nó định nghĩa "công bằng" theo hai nghĩa khác
#: nhau - và đề bài cần cả hai:
#:
#: * ``within_cohort`` - chỉ triệt tiêu bất thường *của riêng lớp*, coi mặt bằng
#:   điểm của mỗi năm học là chính đáng. Đúng khi so sánh sinh viên **cùng khoá**.
#: * ``cross_cohort`` - triệt tiêu thêm **xu thế lạm phát theo năm học**
#:   (``beta_year + beta_sem``), đưa mọi học kỳ về mặt bằng trung bình 7 năm.
#:   Cần khi xét học bổng/khen thưởng **giữa các khoá**.
TEMPORAL_MODES = ("within_cohort", "cross_cohort")


@dataclass(frozen=True)
class RemediationConfig:
    """Giải pháp 2 - hiệu chỉnh điểm."""

    # Xem TEMPORAL_MODES ở trên.
    temporal_mode: str = "within_cohort"
    # Cổng tin cậy: chỉ hiệu chỉnh khi Anomaly Score vượt ngưỡng này.
    gate_start: float = 0.40
    gate_full: float = 0.80      # tại đây áp dụng 100% mức hiệu chỉnh
    # Giới hạn an toàn: không dịch *mức của lớp* quá nhiều điểm thang 10.
    max_level_shift: float = 1.50
    # Chặn tổng biên độ dịch của **một sinh viên** (bảo toàn thứ hạng vì clip đơn điệu).
    max_total_shift: float = 2.50
    # Hiệu chỉnh độ phân tán: sigma mục tiêu khi lớp bị nén.
    max_sigma_gain: float = 2.50          # không giãn quá 2.5x
    min_sigma_for_rescale: float = 0.80
    # alpha_c: chiết khấu tín chỉ theo Anomaly Score (0 < alpha <= 1).
    alpha_floor: float = 0.55
    # REVIEW_REQUIRED: khoảng dự báo 95%.
    review_ci: float = 1.96
    review_level: float = 0.95
    #: Khoảng dự báo kiểu conformal/jackknife+: lấy phân vị thực nghiệm của phần
    #: dư leave-one-out chuẩn hoá thay vì giả định chuẩn. Phần dư điểm học phần
    #: lệch trái rõ (đuôi trượt môn) nên khoảng đối xứng ±1,96σ gắn cờ quá nhiều
    #: lượt "thấp hơn dự báo" và quá ít lượt "cao hơn dự báo".
    review_conformal: bool = True
    review_min_other_courses: int = 3


@dataclass(frozen=True)
class TCIConfig:
    """Giải pháp 3 - chỉ số năng lực thực chất."""

    # Phân tầng độ tin cậy theo số tín chỉ đã có trong dữ liệu.
    credits_high: float = 24.0
    credits_medium: float = 9.0
    # Nửa đời suy giảm theo thời gian (học kỳ) - môn mới phản ánh năng lực hiện tại tốt hơn.
    recency_half_life_semesters: float = 8.0
    recency_min_weight: float = 0.60
    # Bootstrap khoảng tin cậy cho TCI.
    bootstrap_iters: int = 400
    bootstrap_random_state: int = 20260911
    ci_level: float = 0.95
    # Sàn sai số chuẩn sigma_trong_SV / sqrt(n_eff) - xem solution3_tci.
    apply_se_floor: bool = True
    # Số môn tối thiểu để công bố phân loại (dưới mức này -> UNRATED).
    min_courses_for_rating: int = 2
    #: Học phần có Anomaly Score từ mức này được đếm là "bị gắn cờ" trong hồ sơ SV.
    flagged_course_score: float = 0.50
    #: Số học phần đóng góp lớn nhất được liệt kê trong báo cáo chẩn đoán.
    report_top_k: int = 5
    report_min_contribution: float = 0.005
    #: Khoảng tin cậy cho thứ hạng (Goldstein & Spiegelhalter 1996): tính từ
    #: chính các vòng bootstrap của TCI.
    rank_intervals: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    quality: QualityConfig = field(default_factory=QualityConfig)
    ability: AbilityModelConfig = field(default_factory=AbilityModelConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    remediation: RemediationConfig = field(default_factory=RemediationConfig)
    tci: TCIConfig = field(default_factory=TCIConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Băm cấu hình - dùng để biết kết quả đã lưu có khớp cấu hình hiện tại không."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]


DEFAULT_CONFIG = PipelineConfig()
