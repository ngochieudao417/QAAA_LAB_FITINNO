# Nghiên cứu & cải tiến — phiên bản 2.0

> Tài liệu tổng hợp đợt tối ưu hoá sau vòng Bán kết: **chẩn đoán** những điểm chưa ổn của bản 1.0
> (có số liệu chứng minh), **tổng hợp kỹ thuật, bài báo và dự án** liên quan, **thiết kế lại kiến trúc**,
> và **đánh giá định lượng** trước/sau. Mọi con số trong tài liệu đều tái lập được bằng mã nguồn
> (`neu-aip run`, `neu-aip evaluate benchmark`, `pytest`).

---

## 0. Tóm tắt một trang

| Vấn đề của bản 1.0 | Bằng chứng trên dữ liệu BTC | Cách xử lý ở bản 2.0 | Nguồn |
|---|---|---|---|
| p-value của tiêu chí lệch mức **quá tự tin** | Phương sai của thống kê t = **10,4** (đáng lẽ ≈ 1); **337/773 lớp (44%)** có q_BH < 0,05 | Null có điều chỉnh rủi ro + biến thiên "nguyên nhân chung" τ riêng từng môn + empirical null | Spiegelhalter 2005; Efron 2004; Smyth 2004 |
| Hệ số co ngót **đặt tay** (λ_SV = 3, λ_lớp = 8) | EM ước lượng λ_SV = **1,63**, λ_lớp = **1,30** — hiệu ứng lớp bị co ngót quá mạnh gấp ~6 lần | Thành phần phương sai bằng EM + backfitting bền (Huber) | Ghosh, Hastie & Owen 2022 |
| Không kiểm tra **định danh** (đồ thị SV–lớp) | **19 thành phần liên thông**; lớp "anh hùng" L0170 chỉ **2%** SV có điểm môn khác | Báo cáo cơ sở so sánh từng lớp: *neo năng lực* hay *nhóm tương đương* | Kline, Saggio & Sølvsten 2020; AKM |
| Bỏ qua **điểm thành phần** (gợi ý của BTC) | Điểm quá trình cao hơn điểm thi TB **+1,09**; có lớp chênh **4,4** điểm | Tiêu chí thứ 6 `component` + xác định *nguồn lệch* (quá trình / thi / cả hai) | HKEAA moderation; Williamson 2016 |
| SV **vắng thi** nhưng có HP > 0 lẫn vào phân phối | **222** lượt (Thi = 0, HP > 0); **178/1.515** cờ REVIEW_REQUIRED cũ là SV vắng thi | Module `quality`: đối chiếu thành phần, cờ vắng thi, trùng lặp | Từ điển dữ liệu BTC |
| Khoảng dự báo **±1,96σ đối xứng** trên phần dư lệch trái | REVIEW cũ: 355 "cao hơn" vs **1.160** "thấp hơn" dự báo | Khoảng dự báo **conformal / jackknife+** → 723 vs 724 | Lei et al. 2018; Barber et al. 2021 |
| REVIEW_REQUIRED **thiếu điểm đề xuất** (đề bài yêu cầu) | — | `review_suggested_score` + mức ưu tiên rà soát | Đề bài, Giải pháp 2 |
| TCI chỉ có nhãn cứng | 70% SV có khoảng tin cậy phủ ≥ 3 mức | Thêm **xác suất từng mức** và **khoảng tin cậy thứ hạng** | Goldstein & Spiegelhalter 1996 |
| API **tính lại toàn bộ pipeline** mỗi lần khởi động (docstring ghi ngược lại) | ~10 s/khởi động; `/classify` cài đặt lại công thức | Artifact có dấu vân tay dữ liệu + cấu hình; nạp **0,07 s** | — |
| Không có **đánh giá định lượng** độ chính xác | Chỉ có unit test tổng hợp | Benchmark **cấy bất thường bán tổng hợp** + kiểm thử quy mô | Thực hành chuẩn của anomaly detection |

---

## 1. Chẩn đoán chi tiết bản 1.0

### 1.1. Phương pháp

**(P1) Kiểm định lệch mức quá tự tin.** Bản 1.0 tính `t = dev_c / (σ_resid/√n_c)`. Mẫu số chỉ chứa
nhiễu lấy mẫu, bỏ qua (i) khác biệt "bình thường" giữa các lớp — giảng viên, đề thi khác nhau
trong phạm vi chấp nhận được — và (ii) sai số ước lượng năng lực θ của SV. Trên dữ liệu BTC,
phương sai của t là **10,4** (MAD-sd = 2,9), nên một nửa số lớp "có ý nghĩa thống kê" — bước FDR
trở nên vô nghĩa và các cổng `level_alone`, nhãn hướng dựa trên q-value đều bị kích hoạt tràn lan.
Đây đúng là vấn đề *over-dispersion* mà văn liệu so sánh bệnh viện đã xử lý từ 2005
([Spiegelhalter 2005, BMJ Qual Saf](https://consensus.app/papers/details/w:bf32adcf-0672-40cb-883d-b24605b8eb11/?utm_source=claude_desktop)):
bỏ qua nó dẫn tới *"a large number of institutions being inappropriately classified as abnormal"*.

**(P2) Co ngót đặt tay.** `λ = σ_e²/σ_hiệu_ứng²` là đại lượng ước lượng được, không phải siêu tham
số tuỳ chọn. EM cho λ_lớp = 1,30 thay vì 8: độ dễ của lớp bị kéo về 0 quá mạnh.

**(P3) Định danh.** Hiệu ứng SV và lớp chỉ so sánh được trong cùng thành phần liên thông của đồ thị
hai phía (bài toán "limited mobility" của mô hình AKM). Đồ thị có 19 thành phần; 91,6% lớp thuộc
thành phần chính. 21 lớp gần như không có SV "neo" (học lớp khác trong dữ liệu) — với các lớp này,
mô hình **không thể** tách "SV giỏi" khỏi "chấm dễ"; kết luận dựa trên giả định *nhóm tương đương*.
L0170 — ví dụ trung tâm của báo cáo và video — nằm trong nhóm này.

**(P4) Bỏ qua điểm thành phần.** Từ điển dữ liệu nói rõ: *"điểm quá trình (KTTX) phần lớn do giảng
viên tự chấm, điểm thi cuối kỳ do hai giảng viên chấm, nên hai thành phần này không cùng tiêu
chuẩn"*. Đây là **dữ liệu neo tự nhiên** để phát hiện lạm phát ở thành phần do một người chấm —
chính ý tưởng *điều tiết thống kê* (statistical moderation) mà Hong Kong (HKEAA), NSW (NESA) và
Anh (GCSE) dùng để hiệu chỉnh điểm đánh giá tại trường theo điểm thi.

**(P5–P7)** Xem bảng tóm tắt: dòng vắng thi, khoảng dự báo đối xứng, thiếu điểm đề xuất.

### 1.2. Kiến trúc và kỹ thuật phần mềm

| # | Vấn đề | Hậu quả |
|---|---|---|
| A1 | `web/api.py` gọi `run_pipeline()` cho cả hai chế độ mỗi lần khởi động; parquet đã ghi nhưng **không bao giờ được đọc** | Khởi động ~10 s; docstring mô tả sai hành vi |
| A2 | `/classify` **cài đặt lại** phép hiệu chỉnh và công thức TCI | Nguy cơ lệch với báo cáo khi sửa một chỗ |
| A3 | Hai chế độ chạy lại **toàn bộ** pipeline (nạp, mô hình, Giải pháp 1) dù chỉ Giải pháp 2–3 khác nhau | Gấp đôi chi phí |
| A4 | Hằng số nằm rải rác ngoài `config.py` (`LAMBDA_*`, `CEILING_SCORE`, ngưỡng 0,45/0,5, trộn 0,45/0,30/0,25, n<8…) dù README khẳng định ngược lại | Báo cáo và mã có thể lệch |
| A5 | Cấu hình **không được truyền xuống**: `flag_review_required` dùng `DEFAULT_CONFIG.ability.lambda_student`; `build_diagnostic_report` gọi `recency_weight` không truyền config; `compute_tci` cứng ngưỡng 0,5 | Đổi cấu hình không có tác dụng ở một số chỗ |
| A6 | `groupby.apply(lambda)` ở `class_profile`, tương quan trong lớp, kiểm chứng thứ hạng; `iterrows` cho 4.990 SV | Báo cáo chẩn đoán chiếm ~2/4,5 s; không mở rộng tới 10⁶ |
| A7 | Không có cách **chấm một lớp mới** — mọi thứ là batch hồi tố | Không tích hợp được vào quy trình nộp điểm |
| A8 | Không đóng gói (dựa vào `PYTHONPATH=src`, `sys.path` hack); `__pycache__/*.pyc` bị commit vào git | Khó cài đặt, diff bẩn |
| A9 | **Dữ liệu thô của BTC và tệp zip được commit vào repo** | Có thể vi phạm điều kiện *"không chia sẻ ra ngoài phạm vi cuộc thi"* nếu repo công khai — **cần đội quyết định** |

---

## 2. Tổng hợp kỹ thuật, bài báo và dự án

### 2.1. Năng lực SV vs độ khó / độ dễ của lớp

Mô hình cộng tính hai chiều của dự án thuộc một dòng văn liệu dài về **GPA điều chỉnh theo độ khó**:

- [Adjusting GPA to Reflect Course Difficulty](https://consensus.app/papers/details/w:48ed6924-1d86-423e-a52f-ed621363f633/?utm_source=claude_desktop) (Caulkins, Larkey & Wei 1996) — GPA điều chỉnh tương quan với điểm đầu vào tốt hơn GPA thô và tốt hơn IRT.
- Johnson (1997), *An Alternative to Traditional GPA for Evaluating Student Performance*, Statistical Science 12(4):251–278 — "Achievement Index" Bayes với ngưỡng điểm riêng từng lớp ([Project Euclid](https://projecteuclid.org/journals/statistical-science/volume-12/issue-4/An-alternative-to-traditional-GPA-for-evaluating-student-performance/10.1214/ss/1030037959.full)); đề xuất thay GPA tại Duke.
- [Alternatives to the GPA as a Measure of Academic Achievement in College](https://consensus.app/papers/details/w:d564ce37-fc58-45ea-b81a-437cf1508cae/?utm_source=claude_desktop) (Lei et al. 2001, ACT) — so sánh 4 mô hình IRT đa phân và 3 mô hình tuyến tính có kiểm định chéo.
- [Grades and incentives: assessing competing GPA measures](https://consensus.app/papers/details/w:213960fc-8601-4b41-abee-91c91976c671/?utm_source=claude_desktop) (Bailey et al. 2014) — GPA ròng của độ khó dự báo LSAT tốt hơn.
- [What Does A Grade Mean? Informativeness and Strategic Manipulation of Grading Systems](https://consensus.app/papers/details/w:7fa41918-d904-4a9f-b113-effcfef48896/?utm_source=claude_desktop) (Gans et al. 2026) — chứng minh điều chỉnh bằng hiệu ứng cố định cần **độ chồng lấn ghi danh** (enrollment overlap) để định danh → cơ sở cho kiểm tra liên thông ở bản 2.0.
- Polyzou & Karypis (2016), *Grade prediction with models specific to students and courses* ([Springer](https://link.springer.com/article/10.1007/s41060-016-0024-z)) — dự báo điểm bằng phân rã ma trận; nhấn mạnh **bias terms** (chính là θ và δ) là phần quan trọng nhất.
- [Nominal GPA and Real GPA](https://consensus.app/papers/details/w:ac5331e3-8efe-4d2f-a228-c0916b53c94a/?utm_source=claude_desktop) (Felton & Koper 2005) — chỉ số đơn giản: GPA chia GPA trung bình của lớp.

**Áp dụng:** giữ mô hình cộng tính (giải thích được, O(n)), nâng cấp cách ước lượng (2.2) và kiểm tra định danh (2.3).

### 2.2. Ước lượng ở quy mô lớn

- Ghosh, Hastie & Owen (2022), *Backfitting for large scale crossed random effects regressions*, Annals of Statistics 50(1):560–583 ([arXiv 2007.10612](https://arxiv.org/abs/2007.10612)) — **chính thuật toán ALS của dự án** là backfitting cho GLS của mô hình hiệu ứng ngẫu nhiên chéo; chứng minh chi phí O(N) và điều kiện hội tụ.
- Buja, Hastie & Tibshirani (1989), *Linear smoothers and additive models* — gốc của backfitting.

**Áp dụng (`ability.py`):** thêm cập nhật hệ số chặn trong vòng lặp, **EM cho thành phần phương sai**
(σ_θ², σ_δ², σ_e² → λ tự động), **Huber/IRLS** chống ngoại lai; kết quả λ_SV = 1,63, λ_lớp = 1,30,
σ_θ = 0,63, σ_δ = 0,71, σ_e = 0,81.

### 2.3. Định danh trên đồ thị hai phía (AKM)

- Kline, Saggio & Sølvsten (2020), *Leave-out Estimation of Variance Components*, Econometrica 88(5):1859–1898 ([NBER w26244](https://www.nber.org/papers/w26244)) — thiên lệch "limited mobility", tập liên thông leave-one-out.
- Dự án mã nguồn mở **[PyTwoWay](https://github.com/tlamadon/pytwoway)** + **BipartitePandas** (Lamadon et al.) — AKM với hiệu chỉnh thiên lệch, làm sạch đồ thị hai phía (connected set, leave-out set).

**Áp dụng:** `ability.bipartite_components` (scipy `connected_components`): `component_id`,
`in_main_component`, `anchor_share`, `identification ∈ {NEO_NANG_LUC, NHOM_TUONG_DUONG}`, ghi vào bằng chứng.

### 2.4. Hiệu ứng người chấm (rater effects)

- [Detecting and measuring rater effects using many-facet Rasch measurement](https://consensus.app/papers/details/w:7717df31-69ee-4808-ab8f-5361eb29bc0e/?utm_source=claude_desktop) (Myford & Wolfe 2003) — danh mục 5 hiệu ứng: **dễ/khó tính, xu hướng trung tâm, ngẫu nhiên, hào quang, dễ/khó tính phân biệt**.
- [Examining Rater Errors in the Assessment of Written Composition With a Many-Faceted Rasch Model](https://consensus.app/papers/details/w:7002c947-dbd3-405f-a1f5-03d8f0ed77a2/?utm_source=claude_desktop) (Engelhard 1994) — *central tendency* và *restriction of range* ↔ tiêu chí "σ → 0" của đề bài.
- [A New Facets Model for Rater's Centrality/Extremity Response Style](https://consensus.app/papers/details/w:3e0a26f9-233b-4222-971e-f856715f7fdf/?utm_source=claude_desktop) (Jin & Wang 2018); [Bayesian MFRM with Markov modeling for rater severity drift](https://consensus.app/papers/details/w:bafece6a-e1da-4f9b-af7f-b3846cfeae49/?utm_source=claude_desktop) (Uto 2022) — mô hình hoá trôi độ nghiêm khắc theo thời gian (liên quan trực tiếp tới môn M057, xem 4.3).
- [When Cut Scores Impact Human Ratings](https://consensus.app/papers/details/w:ed4a644c-e5c7-4287-b799-98b8eed2fee1/?utm_source=claude_desktop) (Jin et al. 2026) — độ nghiêm khắc thay đổi cục bộ **quanh ngưỡng đạt**.

**Áp dụng:** δ_c là "độ dễ tính của người chấm" ở cấp lớp; tiêu chí `dispersion` và `shape` hiện thực
*central tendency / restriction of range*; `decoupling` hiện thực hiệu ứng *randomness*.

### 2.5. So sánh nhiều đơn vị: funnel plot, phân tán quá mức, bảng xếp hạng

- [Funnel plots for comparing institutional performance](https://consensus.app/papers/details/w:835b63e3-f3d6-47d2-a57c-ad15775cd6e6/?utm_source=claude_desktop) (Spiegelhalter 2005, Stat Med) — giới hạn kiểm soát dạng phễu theo cỡ mẫu, tương tự biểu đồ Shewhart; tránh xếp hạng giả tạo.
- [Handling over-dispersion of performance indicators](https://consensus.app/papers/details/w:bf32adcf-0672-40cb-883d-b24605b8eb11/?utm_source=claude_desktop) (Spiegelhalter 2005, BMJ Qual Saf) — mô hình hiệu ứng ngẫu nhiên cộng tính; được UK Healthcare Commission áp dụng.
- [Guidelines on constructing funnel plots for quality indicators](https://consensus.app/papers/details/w:c3715fb7-9af7-45ea-bacf-4cf9066bfd9d/?utm_source=claude_desktop) (Verburg et al. 2017) — quy trình 6 bước, có kiểm định phân tán quá mức.
- Goldstein & Spiegelhalter (1996), *League Tables and Their Limitations*, JRSS A 159(3):385–409 ([IDEAS](https://ideas.repec.org/a/bla/jorssa/v159y1996i3p385-409.html)) — **khoảng tin cậy cho thứ hạng**.
- Dự án: **FunnelPlotR** (R/CRAN), **funnelinst** / **funnelcompar** (Stata).

**Áp dụng:** null Monte Carlo có **điều chỉnh rủi ro** (thành phần năng lực của chính lớp, trần 10
điểm, làm tròn 0,1) + biến thiên nguyên nhân chung τ; hình `fig08_funnel_plot`; khoảng tin cậy thứ
hạng TCI (`rank_ci_lo/hi`).

### 2.6. Kiểm định đồng thời quy mô lớn

- [Large-Scale Simultaneous Hypothesis Testing: The Choice of a Null Hypothesis](https://consensus.app/papers/details/w:4a6a6983-cbc9-444c-8ce5-6704f698b644/?utm_source=claude_desktop) (Efron 2004) — **empirical null**: null thực nghiệm có thể rộng hơn nhiều so với null lý thuyết; local FDR.
- [Size, power and false discovery rates](https://consensus.app/papers/details/w:cb2840f3-4e2f-4b09-9789-761c3dfb2886/?utm_source=claude_desktop) (Efron 2007); [False discovery rates: a new deal](https://consensus.app/papers/details/w:52f6b5d6-8130-479e-9f32-0212a1d7d596/?utm_source=claude_desktop) (Stephens 2016, gói `ashr`); [fdrtool](https://consensus.app/papers/details/w:9b13e9ad-0807-43aa-b8b9-90a798cab3d2/?utm_source=claude_desktop) (Strimmer 2008).
- Liu & Xie (2020), *Cauchy combination test*, JASA 115(529):393–402 ([arXiv 1808.09011](https://arxiv.org/abs/1808.09011)) — kết hợp p-value hợp lệ dưới **mọi cấu trúc phụ thuộc** (các tiêu chí của đề bài tương quan mạnh với nhau).
- Smyth (2004), *Linear models and empirical Bayes methods for assessing differential expression* (limma) — **phương sai điều hoà** (moderated variance): co ngót phương sai từng nhóm về mức chung theo bậc tự do.

**Áp dụng (`stats_utils.py`):** `fit_funnel` (MAD + phân vị 90%, bền với phân phối lệch);
`moderated_group_tau2` (τ riêng từng môn, leave-one-out); `cauchy_combination`; `fit_two_group`
(local FDR phi tham số) → cột `anomaly_probability`.

### 2.7. Điều tiết thống kê điểm đánh giá tại lớp theo điểm thi

- [HKEAA — Statistical moderation of SBA](https://www.hkeaa.edu.hk/doclibrary/sba/hkdse/eng_dvd/doc/HKEAA_statistical_moderation.pdf) — điểm SBA sau điều tiết = điểm nền theo kết quả thi của trường + điểm tương đối co giãn theo độ lệch chuẩn; ~90% trường được điều chỉnh (HKDSE Vật lý 2020).
- [NESA (NSW) — Assessment moderation](https://www.nsw.gov.au/education-and-training/nesa/hsc/exams-and-marking/assessment-moderation).
- [Statistical moderation of school-based assessment in GCSEs](https://consensus.app/papers/details/w:30a1af0e-a892-4b69-bacc-883fa9e4235a/?utm_source=claude_desktop) (Williamson 2016, Cambridge).
- [Policy and practice in relation to external moderation of SBA in 13 examination systems](https://consensus.app/papers/details/w:135c4b0c-95a8-4749-9b0e-6e7546162759/?utm_source=claude_desktop) (Murchan et al. 2025).
- [Teacher-assigned grades and external exams: sources of discrepancy](https://consensus.app/papers/details/w:b8649020-f6f8-4a5d-98b4-321083923185/?utm_source=claude_desktop) (Arencibia Alemán et al. 2024, n = 511.858).
- [A Least Squares Hyperbolic Transformation to Moderate School Assessments](https://consensus.app/papers/details/w:9595004d-8788-426d-8499-9591d08243ad/?utm_source=claude_desktop) (MacCann 2026) — điều tiết phi tuyến đơn điệu xử lý khác biệt độ lệch.

**Áp dụng:** tiêu chí `component` (chênh KTTX − Thi đã khử phần giải thích bởi năng lực, so với mức
thường thấy của chính môn) và `component_driver` cho biết lạm phát nằm ở **quá trình**, **thi**, hay
**cả hai** — thông tin hành động được cho Khoa (rà soát giảng viên chấm quá trình vs rà soát đề/coi thi).

### 2.8. Thao túng điểm quanh ngưỡng

- Dee, Dobbie, Jacob & Rockoff (2019), *The Causes and Consequences of Test Score Manipulation: Evidence from the New York Regents Examinations*, AEJ: Applied 11(3):382–423 ([NBER w22165](https://www.nber.org/papers/w22165)) — điểm dồn ngay trên ngưỡng đạt khi giáo viên tự chấm cho học sinh của mình; ~6% bài thi bị ảnh hưởng.

**Kiểm tra trên dữ liệu BTC:** tỷ lệ "5 bậc trên / 5 bậc dưới" ngưỡng 4,5 là 1,66, ngưỡng 8,5 là
1,07 — **không thấy dồn điểm tổng thể** quanh ngưỡng đạt/điểm A (các đỉnh ở 8,1/8,6/9,0 là hệ quả số
học của trọng số 10/40/50). Kỹ thuật bunching được ghi vào lộ trình ở cấp lớp.

### 2.9. Lạm phát điểm vĩ mô

- Hernández-Julián & Looney (2016), *Measuring inflation in grades: An application of price indexing to undergraduate grades*, Economics of Education Review 55:220–232 ([RePEc](https://ideas.repec.org/a/eee/ecoedu/v55y2016icp220-232.html)) — tách phần tăng điểm do thành phần SV/lựa chọn môn khỏi phần "lạm phát" thuần — đúng logic của β_year sau khi khử θ (chế độ `cross_cohort`).

### 2.10. Khoảng dự báo không giả định phân phối

- Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018), *Distribution-free predictive inference for regression*, JASA 113:1094–1111.
- Barber, Candès, Ramdas & Tibshirani (2021), *Predictive inference with the jackknife+*, Annals of Statistics 49(1):486–507.

**Áp dụng:** phần dư leave-one-out đã có sẵn → lấy phân vị thực nghiệm (có hiệu chỉnh hữu hạn mẫu)
thay cho ±1,96. Phân vị thu được **[−2,72; 2,02]** — bất đối xứng đúng như phân phối thật.

### 2.11. Phát hiện ngoại lai bằng học máy

- Isolation Forest (Liu, Ting & Zhou 2008) — đã có ở bản 1.0.
- Li et al. (2022), *ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions*, IEEE TKDE 35(12):12181–12193 ([arXiv 2201.00382](https://arxiv.org/abs/2201.00382)) — không tham số, giải thích được theo từng chiều.
- Dự án: **[PyOD](https://pyod.readthedocs.io/)** (Zhao, Nasrullah & Li 2019, JMLR) — 40+ bộ phát hiện.

**Áp dụng:** `cross_check_isolation_forest` = Isolation Forest + ECOD (cài bằng numpy, không thêm
phụ thuộc) + điểm đồng thuận `ml_consensus`.

### 2.12. Tích hợp hệ thống quản lý đào tạo

- **1EdTech OneRoster 1.2 — Gradebook Service** ([đặc tả](https://standards.1edtech.org/oneroster/specifications/standards/v1p2/services/gradebook/im)): trao đổi `results`/`lineItems` qua REST (OAuth 2.0) hoặc CSV — chuẩn phổ biến để SIS/LMS trao đổi bảng điểm.

**Áp dụng:** `POST /api/v1/classes/score` nhận bảng điểm một lớp (cấu trúc tương thích ánh xạ từ
OneRoster `results`) và trả cảnh báo **trước khi** điểm được công bố; `POST /api/v1/classify/batch`.

---

## 3. Kiến trúc bản 2.0

```mermaid
flowchart LR
    subgraph offline["Offline — neu-aip run (≈7 s cho 38k lượt)"]
        RAW[(Du_lieu.csv)] --> Q[quality<br/>đối chiếu thành phần,<br/>vắng thi, trùng]
        Q --> P[preprocess<br/>phân tầng, trục thời gian]
        P --> M[ability<br/>backfitting + EM + Huber<br/>liên thông đồ thị]
        M --> S1[solution1<br/>null Monte Carlo có điều chỉnh rủi ro<br/>τ theo môn · funnel · Cauchy · local FDR]
        S1 --> W{{run_mode × 2}}
        W --> S2[solution2<br/>hiệu chỉnh 2 tầng · conformal REVIEW]
        S2 --> S3[solution3<br/>TCI · xác suất mức · KTC thứ hạng]
        S3 --> ART[(artifacts<br/>model.json + parquet<br/>dấu vân tay dữ liệu/cấu hình)]
    end
    subgraph online["Online — neu-aip serve"]
        ART --> API[FastAPI<br/>nạp 0,07 s]
        API --> D[Dashboard]
        API --> C1["POST /classes/score<br/>chấm lớp mới"]
        API --> C2["POST /classify(/batch)<br/>phân loại SV"]
    end
    C1 -. dùng chung .- SC[scoring.py<br/>gọi đúng hàm batch]
    C2 -. dùng chung .- SC
```

| Module | Trách nhiệm | Mới / thay đổi |
|---|---|---|
| `config.py` | **Mọi** hằng số; `PipelineConfig.fingerprint()` | +QualityConfig, các hằng số trước nằm rải rác |
| `quality.py` | Kiểm tra chất lượng, báo cáo `/data-quality` | **Mới** |
| `stats_utils.py` | Funnel, co ngót phương sai, Cauchy, local FDR, thống kê nhóm O(n) | **Mới** |
| `ability.py` | Backfitting + EM + Huber; `loo_theta` dùng chung; `bipartite_components`; `baseline()` cho dữ liệu mới | Viết lại |
| `solution1_anomaly.py` | `row_predictions → class_statistics → calibrate → score`; hiệu chuẩn lưu được | Viết lại |
| `solution2_remediation.py` | `adjust_scores` (hàm thuần dùng chung); conformal; điểm đề xuất | Cập nhật |
| `solution3_tci.py` | Xác suất mức, KTC thứ hạng, báo cáo vector hoá | Cập nhật |
| `pipeline.py` | `run_shared` (1 lần) + `run_mode` (mỗi chế độ) | Viết lại |
| `artifacts.py` | Lưu/nạp mô hình + bảng, kiểm tra dấu vân tay | **Mới** |
| `scoring.py` | Chấm online (lớp mới, SV) | **Mới** |
| `evaluation.py` | Benchmark cấy bất thường + kiểm thử quy mô | **Mới** |
| `cli.py`, `pyproject.toml` | `neu-aip run/serve/evaluate/figures/quality`, `pip install -e .` | **Mới** |

---

## 4. Kết quả trên dữ liệu BTC (chế độ `within_cohort`)

### 4.1. Số liệu chính

| Chỉ số | Bản 1.0 | Bản 2.0 |
|---|---|---|
| Lượt chấm được / vắng thi loại khỏi thống kê | 36.492 / 831 | 36.270 / **1.053** (+222 Thi = 0, HP > 0) |
| Dòng lệch điểm thành phần (nghi nhập sai) | — | 73 (31 nghiêm trọng) trên 23.575 dòng đối chiếu được |
| λ_SV / λ_lớp | 3 / 8 (đặt tay) | **1,63 / 1,30** (EM) |
| Biến thiên nguyên nhân chung τ (mức điểm) | không mô hình hoá | **0,43** điểm (theo môn: 0,24–1,31) |
| Lớp bị gắn cờ / CRITICAL | 28 / 7 | **7 / 1** (danh sách ngắn hơn, xếp hạng tốt hơn — mục 5) |
| Lớp hiệu chỉnh / lượt điểm đổi | 54 / 1.764 | 13 / 396 |
| REVIEW_REQUIRED (cao / thấp hơn dự báo) | 1.515 (355 / 1.160) | 1.447 (**723 / 724**), 6 ưu tiên CAO |
| SV đổi xếp loại | 141 | 82 (`cross_cohort`: 762) |
| Khởi động API | ~10 s (tính lại) | **0,07 s** (nạp artifact) |
| Toàn bộ pipeline, cả hai chế độ | ~10 s (chạy 2 lần) | ~7 s (giai đoạn chung chạy 1 lần) |

### 4.2. Ca điển hình

- **L0822** (M037, 2025-2026, n = 35): TB 3,49 — lệch **−4,22** điểm so với kỳ vọng (z = −8,9), 94% không đạt (kỳ vọng 2%) → `UNUSUALLY_STEEP`, xác suất hậu nghiệm 100%.
- **L0170** (M057, 2025-2026, n = 50): σ = 0,21 (kỳ vọng 0,92), 100% điểm A (kỳ vọng 47,6%), 96% ≥ 9,5 → `HIGH_INFLATION`; nguồn lệch **cả quá trình (+1,70) và thi (+1,84)**; cơ sở so sánh: *nhóm tương đương*. Kế hoạch: γ = 0,54, hạ mức 0,80, giãn σ ×1,81 → TB 9,79 → 8,99, tỷ lệ A 100% → 84%.
- **Môn M057 trôi điểm theo năm** (6,7 năm 2020 → 9,8 năm 2025): τ riêng của môn = 0,86, gấp đôi mức chung. Bằng chứng *lệch mức* của L0170 vì vậy chỉ ở z = 2,3 — đây là lạm phát **cấp môn** chứ không riêng một lớp; đề xuất đưa chỉ báo "trôi theo môn" vào lộ trình (mục 6).

### 4.3. Một kết luận cần nói rõ về thứ hạng

SV S00847: GPA danh nghĩa 3,625 (hạng 1.031) → TCI 3,612 (hạng 1.072). **Khoảng tin cậy 95% của
thứ hạng: 181–2.681.** Độ rộng trung vị của khoảng thứ hạng là ~2.160 bậc trên 3.725 SV xếp loại
được. "Tụt 41 bậc" không mang thông tin — thứ hạng chi tiết từ điểm học phần không đủ phân giải;
quyết định học bổng nên dựa trên **xác suất thuộc mức** (`band_probability`) và KTC, đúng tinh thần
Goldstein & Spiegelhalter (1996).

---

## 5. Đánh giá định lượng: cấy bất thường bán tổng hợp

**Thiết kế** (`neu_aip.evaluation`): chọn ngẫu nhiên 8 lớp bình thường (n ≥ 25, mọi bộ phát hiện
đều cho điểm < 0,3), biến đổi điểm theo 5 kịch bản × 3 cường độ, chạy lại toàn bộ bộ phát hiện, đo
**AUC** (xếp hạng lớp cấy so với mọi lớp khác), **recall** ở ngưỡng gắn cờ của chính bộ phát hiện,
**recall@top-5%** (cùng độ dài danh sách rà soát), và **tỷ lệ gắn cờ trên dữ liệu gốc**. Bộ phát
hiện so sánh: bản 2.0, **bản 1.0 gốc** (trích từ git), và z-score ngây thơ (TB lớp so với các lớp
cùng môn — cách đề bài gợi ý).

| Bộ phát hiện | AUC TB | Tìm lại trong top 5% | Recall ở ngưỡng riêng | Gắn cờ sai (lớp sạch) | Gắn cờ trên dữ liệu gốc |
|---|---|---|---|---|---|
| **Bản 2.0** | **0,768** | **32,4%** | 18,9% | **0,0%** | **0,9%** |
| Bản 1.0 | 0,749 | 29,2% | 27,9% | 0,1% | 3,6% |
| Z-score ngây thơ | 0,668 | 22,4% | 17,0% | 0,0% | 2,3% |

AUC theo kịch bản (bản 2.0 / bản 1.0): cho điểm đồng loạt 0,95/0,85 (m = 0,5), 0,94/0,93, 0,98/0,97 ·
xáo trộn điểm 0,79/0,68 · nâng điểm quá trình 0,53/0,53, 0,69/0,60, 0,79/0,60 · dịch mức tăng
0,55/0,48, 0,82/0,82, 0,91/0,94 · **dịch mức giảm 0,48/0,57, 0,67/0,83, 0,89/0,94**.

**Đọc kết quả trung thực:** bản 2.0 xếp hạng tốt hơn tổng thể với danh sách gắn cờ ngắn hơn 4 lần,
vượt trội ở biến dạng phân phối và lạm phát điểm quá trình, nhưng **kém bản 1.0 ở dịch mức thuần chiều
giảm**. Nguyên nhân: τ riêng từng môn làm giảm độ nhạy ở những môn vốn dao động mạnh (xem M057), còn bản
1.0 nhạy hơn nhờ chính p-value quá tự tin (đánh đổi bằng 3,6% lớp bị gắn cờ trên dữ liệu gốc). Recall
"ở ngưỡng riêng" của bản 1.0 cao hơn chủ yếu vì nó gắn cờ nhiều hơn; ở **cùng độ dài danh sách** (top 5%)
bản 2.0 tìm lại nhiều hơn. Đã thử ba mức co ngót τ (`tau_prior_df` = 4 / 20 / ∞): AUC 0,759 / 0,752 /
0,763 — khác biệt trong biên nhiễu; giữ 4 vì recall tốt nhất. Toàn bộ số liệu: `outputs/tables/evaluation_injection*.csv`, hình `fig10_evaluation`.

**Thu hẹp điểm yếu chiều giảm (tín hiệu "tỷ lệ A thấp bất thường").** Điểm của khoa nằm sát trần (TB 7,6; 36% lượt điểm đạt A), nên lớp bị nâng điểm để lại nhiều dấu vết cùng lúc (tỷ lệ A vọt, dồn trần, σ bị nén), còn lớp bị hạ điểm chỉ dịch mức: hạ 1 điểm làm tỷ lệ A rơi 36% → 6% nhưng tỷ lệ trượt chỉ 4,8% → 8,8%, xa ngưỡng 30%. Bản đầu của 2.0 chỉ tính "tỷ lệ A quá cao" và "tỷ lệ trượt cao", nên lớp chấm chặt gần như chỉ còn tiêu chí lệch mức lên tiếng. Thêm tín hiệu đối xứng — tỷ lệ A thấp hơn kỳ vọng có ý nghĩa (z_a âm), tính vào phía chấm chặt (`a_rate_deficit_signal=True`). So sánh ghép cặp trên cùng các lớp cấy: dịch mức giảm 1 điểm AUC 0,63 → 0,67 (một lần rút mẫu khác: 0,66 → 0,73), các kịch bản khác thay đổi ≤ 0,002, top 5% / gắn cờ sai / gắn cờ trên dữ liệu gốc không đổi; trên dữ liệu thật vẫn đúng 7 lớp bị gắn cờ, cùng nhãn. Biến thể mạnh hơn (cho tín hiệu này nâng sàn điểm một mình) không cải thiện thêm mà tăng gắn cờ sai — đã gỡ. Khoảng cách còn lại với bản 1.0 (0,67 vs 0,83) là đánh đổi có chủ đích: muốn đuổi kịp phải tăng sức nặng tiêu chí lệch mức hoặc nới τ, tức quay lại p-value quá tự tin.

**Quá trình chọn cấu hình bằng dữ liệu (minh bạch).** Benchmark đã bác bỏ hai lựa chọn "có vẻ
đúng về lý thuyết" của chính đợt cải tiến này:

1. *Anomaly Score = xác suất hậu nghiệm (local FDR)* — AUC 0,696, thấp hơn bản 1.0, vì dồn đa số lớp
   về đúng 0 và mất thông tin xếp hạng. Giữ lại thành cột diễn giải `anomaly_probability`.
2. *Cộng thêm phương sai nguyên nhân chung theo môn cho mọi tiêu chí* — đếm phân tán quá mức hai lần,
   giảm độ nhạy. Tắt mặc định (`criterion_course_variance=False`).

Cấu hình chọn: thống kê v2 (null có điều chỉnh rủi ro, τ theo môn cho mức điểm và độ phân tán,
so với các lớp khác cùng môn) + hợp nhất có trọng số trên thang z đã hiệu chuẩn.

**Kiểm thử quy mô** (`neu-aip evaluate scale`, dữ liệu tổng hợp cùng schema):

| Lượt điểm | Lớp | SV | Thời gian (1 chế độ) | trong đó Giải pháp 1 | Bộ nhớ đỉnh |
|---|---|---|---|---|---|
| 99.799 | 2.222 | 12.494 | 32 s | 20 s | 393 MB |
| 299.803 | 6.666 | 37.488 | 88 s | 54 s | 670 MB |
| 999.831 | 22.222 | 124.957 | 285 s | 173 s | 2,0 GB |

Thời gian tăng **tuyến tính** theo n (×10 dữ liệu → ×8,9 thời gian). Số đo chạy kèm `tracemalloc` (đo bộ nhớ) nên chậm hơn thực tế; phần lớn thời gian là null Monte Carlo của Giải pháp 1 — có thể giảm `mc_replicates` hoặc chạy song song theo khoa/năm khi cần.

---

## 6. Hạn chế và lộ trình

| Ưu tiên | Hạng mục | Ghi chú |
|---|---|---|
| Cao | **Chỉ báo trôi điểm theo môn** (course × year) | M057 cho thấy lạm phát cấp môn; mô hình hoá xu hướng riêng từng môn (co ngót về 0) và báo cáo tách khỏi bất thường cấp lớp — tham khảo Uto (2022) về trôi độ nghiêm khắc |
| Cao | Cập nhật dashboard cho các trường mới | `anomaly_probability`, `component_driver`, `identification`, KTC thứ hạng, xác suất mức, trang chất lượng dữ liệu |
| Trung bình | Bunching quanh ngưỡng ở cấp lớp | Dee et al. 2019; kiểm định khối điểm 4,5–4,9 vs 4,0–4,4 theo môn |
| Trung bình | Mô hình thứ bậc (ordinal/IRT) cho điểm chữ | Johnson 1997; Young 1990 — bất biến với thang điểm riêng từng lớp |
| Trung bình | Bayes đầy đủ (Stan/PyMC) cho mô hình chéo | Hậu nghiệm đầy đủ thay cho xấp xỉ chéo của EM; dùng để kiểm chứng |
| Trung bình | Năng lực đa chiều theo nhóm môn | Young (1990) phân tích nhân tố trước khi chạy IRT |
| Thấp | Backend DuckDB/Polars cho n > 10⁷ | Pipeline hiện O(n), giới hạn bởi bộ nhớ pandas |
| Thấp | Bộ chuyển đổi OneRoster `results` → `/classes/score` | Tích hợp SIS thực tế |

---

## 7. Việc đội cần làm

1. **Số liệu thay đổi** so với báo cáo, video, slide bán kết (28 → 7 lớp gắn cờ, L0170: hạ 1,32 → 0,80, S00847 không còn đổi nhãn…). Cập nhật báo cáo, và **quay lại video demo** nếu dùng cho vòng sau.
2. **Dữ liệu BTC đang được commit trong git** (`data_raw/`, tệp zip). Điều kiện sử dụng ghi *"không chia sẻ ra ngoài phạm vi cuộc thi"* — nếu repo công khai, cân nhắc gỡ khỏi lịch sử git (thao tác phá huỷ — đội tự quyết định).
3. Xoá `__pycache__` đang được theo dõi: `git rm -r --cached '**/__pycache__'` (đã thêm `.gitignore`).
4. `data/processed/*.parquet` cũ không còn được dùng (thay bằng `data/processed/artifacts/`); có thể gỡ.
5. Cập nhật **Phụ lục kê khai AI** (`docs/PHU_LUC_AI.md`) cho đợt cải tiến này.
