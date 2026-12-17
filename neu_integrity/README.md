# NEU Academic Integrity &amp; True Competency Analytics Platform

Nền tảng phân tích **liêm chính học thuật** và **phân loại trình độ thực chất** cho hệ sinh thái Smart Campus NEU.

> **FIT Innovation 2026 — phiên bản 2.0** (sau vòng Bán kết). Hiện thực đủ ba giải pháp công nghệ bắt buộc của đề bài trên bộ dữ liệu thật do Ban tổ chức cung cấp (38.342 lượt điểm · 5.067 sinh viên · 877 lớp học phần · 93 môn · 7 năm học).
>
> Những gì đã thay đổi so với bản 1.0, vì sao, và bằng chứng định lượng: **[`docs/NGHIEN_CUU_VA_CAI_TIEN.md`](docs/NGHIEN_CUU_VA_CAI_TIEN.md)**.

---

## 1. Chạy thử

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                # hoặc: pip install -r requirements.txt

# Giải nén bộ dữ liệu BTC vào <thư mục cha>/data_raw/Du_lieu_Ban_Ket_FIT_Innovation/
# hoặc trỏ bằng biến môi trường:  export NEU_AIP_RAW_DIR=/duong/dan/toi/du_lieu

neu-aip run                  # 3 giải pháp × 2 chế độ, ~7 giây; lưu bảng + artifact mô hình
neu-aip serve                # dashboard + Web API, nạp artifact trong < 0,1 giây
neu-aip figures --both       # 10 biểu đồ cho báo cáo
neu-aip evaluate benchmark   # đánh giá bằng cấy bất thường bán tổng hợp
neu-aip evaluate scale       # kiểm thử quy mô 10⁵ – 10⁶ lượt điểm
neu-aip quality              # báo cáo chất lượng dữ liệu
python -m pytest             # 100 kiểm thử
```

Không cài gói vẫn chạy được: `PYTHONPATH=src python -m neu_aip.pipeline`, `PYTHONPATH=src uvicorn web.api:app --port 8000`.

Mở **<http://localhost:8000>** để xem dashboard, **<http://localhost:8000/docs>** để xem tài liệu OpenAPI.

---

## 2. Bài toán và cách tiếp cận

### 2.1. Vấn đề cốt lõi mà một phép thống kê mô tả không giải được

Một lớp học phần có điểm trung bình 9,2 có thể vì **hai lý do hoàn toàn khác nhau**:

| | Nguyên nhân | Có phải bất thường? |
|---|---|---|
| (a) | Lớp quy tụ sinh viên giỏi | **Không** — chính đáng |
| (b) | Lớp chấm dễ / đề dễ | **Có** — lạm phát điểm |

Z-score của điểm trung bình lớp **không phân biệt được hai trường hợp này**. Đề bài cũng chỉ thẳng vào điểm đó khi yêu cầu phát hiện *"sự bất tương quan giữa điểm học phần với điểm năng lực nền tảng của sinh viên trong lớp"*.

### 2.2. Lõi dùng chung — mô hình hiệu ứng chéo Năng lực–Độ dễ

```
X(i,c) = μ + θ(i) + δ(c) + ε          δ(c) = β_năm + β_kỳ + β_môn + r(c)
```

| Ký hiệu | Ý nghĩa |
|---|---|
| `θ(i)` | năng lực tiềm ẩn của sinh viên *i* (điểm thang 10) |
| `δ(c)` | độ dễ của lớp *c* sau khi khử thành phần sinh viên |
| `r(c)` | **độ dễ bất thường** còn lại sau khi trừ xu thế năm, học kỳ và độ khó chính đáng của môn — đúng khuyến nghị của BTC *"so sánh giữa các môn nên dựa vào độ lệch so với chính môn đó qua các năm"* |

Đây là mô hình hiệu ứng ngẫu nhiên chéo cùng họ với "achievement index" của Johnson (1997), "adjusted GPA" của Caulkins et al. (1996) và mô hình độ nghiêm khắc người chấm Many-Facet Rasch. Ước lượng:

- **Backfitting O(n) mỗi vòng** — chính là thuật toán mà Ghosh, Hastie & Owen (2022, *Annals of Statistics*) chứng minh hội tụ cho mô hình chéo quy mô lớn.
- **Thành phần phương sai bằng EM**: hệ số co ngót `λ = σ_e²/σ_hiệu_ứng²` được ước lượng từ dữ liệu (bản 1.0 đặt tay 3 và 8). Kết quả: **λ_SV = 1,63, λ_lớp = 1,30**, σ_θ = 0,63, σ_δ = 0,71, σ_e = 0,81.
- **Bền với ngoại lai (Huber/IRLS)**: một lượt điểm bất thường không kéo lệch năng lực của cả một sinh viên.
- **Kiểm tra định danh**: hiệu ứng SV và lớp chỉ so sánh được trong cùng thành phần liên thông của đồ thị SV–lớp (bài toán AKM, Kline et al. 2020). Dữ liệu có **19 thành phần**; 91,6% lớp thuộc thành phần chính; **21 lớp** gần như không có SV học lớp khác → hệ thống ghi rõ cơ sở so sánh là *nhóm tương đương* thay vì *neo năng lực*.

---

## 3. Ba giải pháp

### Giải pháp 1 — Phát hiện học phần có điểm bất thường

**Kiến trúc: hiệu chuẩn một lần, chấm nhiều lần.** `row_predictions → class_statistics → calibrate → score`. Hiệu chuẩn được lưu lại để **chấm một lớp mới ngay khi giảng viên nộp điểm** (`POST /api/v1/classes/score`).

**Null có điều chỉnh rủi ro.** Với mỗi lớp, hệ thống mô phỏng (Monte Carlo, 200 lần) phân phối điểm lớp đó *sẽ có nếu được chấm như mặt bằng bình thường của chính môn đó, cho đúng những sinh viên đó* — tính tới cỡ lớp, năng lực từng SV (leave-one-out), trần 10 điểm, làm tròn 0,1, đuôi trượt môn thực nghiệm, và **biến thiên "nguyên nhân chung"** giữa các lớp (τ = 0,43 điểm; ước lượng riêng từng môn, co ngót về mức chung kiểu limma). Mỗi tiêu chí là một kiểm định so với null đó, **so với các lớp khác cùng môn**, rồi hiệu chuẩn empirical null (Efron 2004).

| Mã | Tiêu chí (đề bài) | Hiện thực | Trọng số |
|---|---|---|---|
| `level` | Lệch điểm TB lớp so với mặt bằng (Z-score, p-value) | z funnel có phân tán quá mức (Spiegelhalter 2005) | 0,27 |
| `dispersion` | σ → 0 | log σ quan sát vs kỳ vọng; kèm cờ cứng σ < 0,5 | 0,17 |
| `a_rate` | Tỷ lệ A vượt giới hạn kiểm soát (> 60%) | Tỷ lệ A / trượt vượt kỳ vọng có điều chỉnh; kèm quy tắc 60% của đề bài | 0,16 |
| `decoupling` | Bất tương quan với năng lực nền tảng | Tương quan điểm–năng lực LOO thấp hơn kỳ vọng | 0,14 |
| `shape` | *(bổ sung)* Biến dạng phân phối | Khối sát trần/sàn, mức rời rạc, độ lệch | 0,12 |
| `component` | *(bổ sung — gợi ý của BTC)* | Chênh **điểm quá trình (GV tự chấm) – điểm thi (2 GV chấm)** vượt mức thường thấy của môn — ý tưởng *điều tiết thống kê* của HKEAA/NESA | 0,14 |

**Anomaly Score** = trung bình có trọng số các điểm thành phần (thang z đã hiệu chuẩn), cộng hưởng khi nhiều tín hiệu cùng bật, và sàn *"một tiêu chí vượt giới hạn kiểm soát 99,8% là đủ để rà soát"*. Kèm theo:

- **`anomaly_probability`** — xác suất hậu nghiệm lớp là bất thường (1 − local FDR, Efron) trên bằng chứng kết hợp Cauchy (Liu & Xie 2020, hợp lệ dưới mọi cấu trúc phụ thuộc giữa các tiêu chí).
- **`component_driver`** — lạm phát nằm ở **quá trình**, **thi**, hay **cả hai**: thông tin hành động được cho Khoa.
- **`identification`** — cơ sở so sánh (*neo năng lực* / *nhóm tương đương*).
- Đối chiếu chéo bằng **Isolation Forest + ECOD** (Li et al. 2022): Spearman 0,59 / 0,50; **7/7** lớp gắn cờ nằm trong top 10% đồng thuận ML.

**Kết quả:** 773 lớp được chấm · **7 lớp gắn cờ (0,9%)** · nhãn: 3 `HIGH_INFLATION`, 3 `UNUSUALLY_STEEP`, 1 `SUSPICIOUS_DISTRIBUTION`, 10 `INSUFFICIENT_DATA`.

> **L0170** (M057, 2025-2026, n = 50) — `HIGH_INFLATION`, xác suất hậu nghiệm 64%
> *lệch mức +1,51 điểm so với kỳ vọng (môn, năm học, năng lực SV, các lớp khác cùng môn); σ = 0,21 so với kỳ vọng 0,92 (z = −4,75); tỷ lệ điểm A 100% (kỳ vọng 47,6%); 96% điểm ≥ 9,5 (kỳ vọng 17,5%); chỉ 8 giá trị điểm khác nhau trên 50 SV; **nguồn lệch: cả quá trình (+1,70) và thi (+1,84)**; so sánh dựa trên mặt bằng của chính môn qua các năm (giả định nhóm tương đương).*

> **Vì sao chỉ 7 lớp (bản 1.0: 28)?** p-value của bản 1.0 quá tự tin — phương sai thống kê t là 10,4 thay vì 1, nên 44% số lớp "có ý nghĩa". Đánh giá bán tổng hợp (mục 9) cho thấy bản 2.0 **xếp hạng lớp bất thường tốt hơn** (AUC 0,768 so với 0,749) trong khi gắn cờ trên dữ liệu gốc **ít hơn 4 lần** (0,9% so với 3,6%).

### Giải pháp 2 — Khắc phục và điều chỉnh điểm

**Vì sao không dùng chuẩn hoá Z-score thuần** (dù đề bài có gợi ý): ép mọi lớp về cùng điểm trung bình (trừng phạt lớp giỏi thật); nổ phương sai khi σ → 0; can thiệp cả 99% lớp bình thường.

**Hiệu chỉnh hai tầng, có cổng tin cậy** — một hàm thuần duy nhất `adjust_scores` dùng chung cho batch và Web API:

```
Adjusted(i,c) = clip( X − γ(c)·r̂(c) + γ(c)·(k(c) − 1)·(X − μ(c)),  0, 10 )
                      └── tầng 1: mức ──┘ └──── tầng 2: độ phân tán ────┘
```

- **Tầng 1** trừ `r̂(c)` — độ dễ *bất thường* so với kỳ vọng và so với các lớp khác cùng môn.
- **Tầng 2** giãn lại lớp bị nén σ về độ phân tán kỳ vọng (`k` ≤ 2,5).
- **Cổng `γ(c)`** nội suy từ Anomaly Score (0 tại 0,40 → 1 tại 0,80): lớp bình thường không bị chạm tới.

| Tính chất bảo đảm (kiểm chứng trên dữ liệu thật mỗi lần chạy) | Kết quả |
|---|---|
| Điểm luôn trong [0; 10] | ✅ |
| **Bảo toàn thứ hạng trong mọi lớp** | ✅ **0 cặp bị đảo** trên 774 lớp |
| Lớp sạch không đổi điểm | ✅ 34.784 lượt giữ nguyên tuyệt đối |

Kết quả `within_cohort`: 13 lớp được hiệu chỉnh (6 hạ mức, 7 nâng mức), 396 lượt điểm thay đổi (1,15%). Ví dụ **L0170**: γ = 0,54, hạ mức 0,80, giãn σ ×1,81 → TB 9,79 → 8,99, σ 0,21 → 0,38, tỷ lệ A 100% → 84%.

> **Nguyên tắc nghiệp vụ.** Điều chỉnh điểm là **công cụ phân tích vĩ mô để Khoa tham khảo**, không phải lệnh hạ/nâng điểm cá nhân. Module **không bao giờ ghi đè** `score_10` — luôn xuất cột song song (*shadow grade*).

**`REVIEW_REQUIRED`** — đúng yêu cầu đề bài, gồm cả **điểm hiệu chỉnh đề xuất**:

- Dự báo `X̂ = μ + θ⁻ᶜ(i) + δ(c)` với năng lực **leave-one-out** (dùng θ thường thì mô hình tự bao che ngoại lai).
- **Khoảng dự báo conformal / jackknife+** (Lei et al. 2018; Barber et al. 2021) thay cho ±1,96σ: phần dư điểm học phần lệch trái rõ, phân vị thực nghiệm là **[−2,72; 2,02]**. Bản 1.0 gắn cờ 355 "cao hơn" vs 1.160 "thấp hơn"; bản 2.0: **723 vs 724**.
- `review_suggested_score` = cận gần nhất của khoảng dự báo (thay đổi nhỏ nhất để nhất quán với năng lực đã thể hiện) — **chỉ để rà soát**, không đưa vào TCI.
- `review_priority = CAO` khi lớp đã bị gắn cờ và lượt điểm lệch cùng chiều.
- Loại SV vắng thi (Thi = 0, HP > 0): bản 1.0 có 178/1.515 cờ thuộc nhóm này.

→ **1.447 lượt** (4,99% lượt đủ điều kiện), 6 lượt ưu tiên CAO.

### Giải pháp 3 — Chỉ số Năng lực Thực chất (TCI)

```
TCI(i) = Σ w(i,c)·GP4(Adjusted(i,c)) / Σ w(i,c)          w(i,c) = credits(c) × α(c) × recency(i,c)
```

- `α(c)` — trọng số tin cậy theo Anomaly Score (1,0 → 0,55): học phần bất thường vẫn tính nhưng đóng góp ít hơn (không hiệu chỉnh kép).
- `recency` — nửa đời 8 học kỳ, chặn dưới 0,60.
- **Không co ngót TCI về trung bình khoá**: trung vị độ phủ chỉ 3 học phần/SV; co ngót sẽ đẩy SV At-Risk học 2 môn đều trượt lên Intermediate — hỏng đúng mục đích cảnh báo học vụ sớm.

Đi kèm mỗi TCI:

- **Khoảng tin cậy** cluster bootstrap (400 vòng, vector hoá) có **sàn sai số** `σ_trong-SV/√n_eff`.
- **Xác suất thuộc từng mức** (`p_advanced`, `p_proficient`, …, `band_probability`) — "Advanced với xác suất 72%" hữu ích cho học bổng hơn một nhãn cứng.
- **Khoảng tin cậy của thứ hạng** (Goldstein & Spiegelhalter 1996).
- Tầng tin cậy HIGH/MEDIUM/LOW, nhãn **`UNRATED`** khi dưới 2 học phần, và **báo cáo chẩn đoán** (Explainable AI): học phần nào đóng góp nhiều nhất vào chênh lệch TCI − GPA.

---

## 4. Hai định nghĩa "công bằng" — `temporal_mode`

Điểm trung bình toàn khoa tăng từ **6,99** (2019-2020) lên **8,14** (2025-2026). Sau khi khử thành phần năng lực sinh viên, hiệu ứng *độ dễ chấm điểm* theo năm vẫn biến thiên **0,70 điểm** (−0,41 → +0,28) — phần lớn mức tăng là **lạm phát điểm thuần**.

| | `within_cohort` *(mặc định)* | `cross_cohort` |
|---|---|---|
| Triệt tiêu | chỉ bất thường của riêng lớp | thêm `β_năm + β_kỳ` |
| Dùng khi | so sánh SV **cùng khoá** | xét học bổng / khen thưởng **giữa các khoá** |
| Lớp bị tác động | 13 / 773 | 773 / 773 |
| Lượt điểm thay đổi | 396 (1,15%) | 29.848 (86,6%) |
| SV đổi xếp loại | 82 (2,2%) | **762 (20,5%)** |

Chế độ `cross_cohort` trả lời mục tiêu *"duy trì công bằng giữa các khoá"*: GPA danh nghĩa tăng gần đơn điệu K58 → K65; sau hiệu chỉnh liên khoá, chênh lệch giữa khoá cao nhất và thấp nhất (khoá ≥ 20 SV) thu hẹp **0,92 → 0,69**.

| Khoá | n | GPA danh nghĩa | TCI (`cross_cohort`) |
|---|---|---|---|
| K58 | 70 | 2,652 | 2,826 |
| K60 | 330 | 3,073 | 3,135 |
| K62 | 480 | 3,086 | 3,043 |
| K64 | 498 | 3,385 | 3,298 |
| K65 | 518 | **3,480** | 3,360 |
| K66 | 466 | 3,385 | **3,192** |
| K67 | 314 | 3,100 | **2,845** |

**Phân phối học lực (`cross_cohort`, 3.725 SV xếp loại được):**

| Nhãn | Danh nghĩa | Thực chất | Chênh |
|---|---|---|---|
| Advanced | 29,61% | 23,14% | **−6,47 đ.p.** |
| Proficient | 29,69% | 29,26% | −0,43 |
| Intermediate | 28,30% | 32,78% | +4,48 |
| At-Risk | 12,40% | 14,82% | **+2,42 đ.p.** |

---

## 5. Một phát hiện cần nói rõ

Với σ **trong từng sinh viên** = 0,77 trên thang 4, ngay cả SV có độ phủ tốt nhất vẫn có khoảng tin cậy 95% của TCI rộng ±0,35 — gần bằng một dải phân loại (0,40). Trung vị xác suất thuộc đúng mức được gán chỉ **55%**; độ rộng trung vị của **khoảng tin cậy thứ hạng là ~2.160 bậc** trên 3.725 SV.

Ví dụ S00847: GPA 3,625 (hạng 1.031) → TCI 3,612 (hạng 1.072), nhưng **KTC 95% của thứ hạng là 181–2.681** — "tụt 41 bậc" không mang thông tin.

**Khuyến nghị:** dùng TCI như **điểm liên tục kèm khoảng tin cậy và xác suất thuộc mức** cho các quyết định xếp hạng; 4 nhãn là chỉ báo định hướng, không phải cổng cứng. Đây là kết luận rút ra *từ dữ liệu*.

---

## 6. Web API

Khởi động **nạp artifact** (mô hình + bảng kết quả, có dấu vân tay dữ liệu và cấu hình) trong < 0,1 giây; chỉ tính lại khi dữ liệu hoặc cấu hình thay đổi (`NEU_AIP_FORCE_RECOMPUTE=1` để buộc). Tài liệu OpenAPI tự sinh tại `/docs`.

| Endpoint | Chức năng |
|---|---|
| `GET /api/v1/summary` · `/distribution` · `/gpa-histogram` | Số liệu tổng quan, phân phối trước/sau |
| `GET /api/v1/anomalies` · `/anomalies/{class_id}` | Xếp hạng lớp nghi vấn; chi tiết mọi tiêu chí, kế hoạch hiệu chỉnh, điểm thành phần |
| **`POST /api/v1/classes/score`** | **Chấm bất thường cho một lớp mới** (lúc giảng viên nộp điểm) bằng mô hình đã hiệu chuẩn |
| `GET /api/v1/adjustment-plan` | Kế hoạch hiệu chỉnh cấp lớp để Khoa phê duyệt |
| `GET /api/v1/review-required` | Lượt điểm ngoài khoảng dự báo, kèm điểm đề xuất và mức ưu tiên |
| `GET /api/v1/students` · `/students/{id}` | Phân loại SV; báo cáo chẩn đoán Explainable AI |
| **`POST /api/v1/classify`** · `/classify/batch` | **Nhận dữ liệu điểm → trả kết quả phân loại** *(yêu cầu của đề bài)*, một hoặc nhiều SV |
| `GET /api/v1/model` · `/data-quality` · `/health` | Thẻ mô hình, báo cáo chất lượng dữ liệu, trạng thái dịch vụ |

```bash
curl -X POST http://localhost:8000/api/v1/classify -H 'Content-Type: application/json' \
  -d '{"student_id":"SV_THU","courses":[
        {"class_id":"L0170","course_id":"M057","score_10":9.8,"credits":3},
        {"class_id":"L0822","course_id":"M037","score_10":4.0,"credits":3},
        {"class_id":"L0168","course_id":"M002","score_10":8.5,"credits":3}]}'
```

Trả về TCI, khoảng tin cậy, **xác suất từng mức**, nhãn, mức rõ ràng, chi tiết hiệu chỉnh từng học phần và `ghi_chu`.

---

## 7. Dashboard

Trang đơn tại `/`, **không phụ thuộc CDN** — mọi biểu đồ vẽ bằng SVG tự sinh. 5 tab: **Tổng quan** · **Lớp bất thường** (lọc, xác suất bất thường, nguồn lệch, bằng chứng) · **Hiệu chỉnh điểm** · **Năng lực thực chất** (báo cáo chẩn đoán, xác suất mức, KTC thứ hạng) · **API phân loại**.

---

## 8. Cấu trúc mã nguồn

```
neu_integrity/
├── pyproject.toml                # đóng gói, lệnh `neu-aip`
├── src/neu_aip/
│   ├── config.py                 # MỌI hằng số, ngưỡng, trọng số; dấu vân tay cấu hình
│   ├── schema.py · io_layer.py   # tên cột chuẩn hoá; nạp CSV, báo lỗi rõ nếu schema đổi
│   ├── quality.py                # ★ đối chiếu điểm thành phần, vắng thi, trùng lặp
│   ├── preprocess.py             # quy đổi thang điểm, trục thời gian, hồ sơ lớp (vector hoá)
│   ├── stats_utils.py            # ★ funnel, co ngót phương sai, Cauchy, local FDR, thống kê nhóm O(n)
│   ├── ability.py                # lõi: backfitting + EM + Huber, LOO, liên thông đồ thị
│   ├── solution1_anomaly.py      # Giải pháp 1: hiệu chuẩn → chấm (lưu được)
│   ├── solution2_remediation.py  # Giải pháp 2: hiệu chỉnh 2 tầng, conformal REVIEW
│   ├── solution3_tci.py          # Giải pháp 3: TCI, xác suất mức, KTC thứ hạng
│   ├── pipeline.py               # run_shared (1 lần) + run_mode (mỗi chế độ)
│   ├── artifacts.py              # ★ lưu/nạp mô hình + bảng, kiểm tra dấu vân tay
│   ├── scoring.py                # ★ chấm online: lớp mới, phân loại SV
│   ├── evaluation.py             # ★ cấy bất thường bán tổng hợp, kiểm thử quy mô
│   ├── figures.py                # 10 biểu đồ báo cáo
│   └── cli.py                    # neu-aip run | serve | evaluate | figures | quality
├── web/api.py · web/static/index.html
├── tests/test_core.py · tests/test_v2.py     # 100 kiểm thử
├── outputs/{tables,figures}/     # CSV, JSON, PNG + SVG
├── data/processed/artifacts/     # mô hình đã khớp cho API (tự sinh, không commit)
└── docs/NGHIEN_CUU_VA_CAI_TIEN.md · docs/PHU_LUC_AI.md
```

Nguyên tắc: **mọi hằng số ảnh hưởng tới kết quả nằm trong `config.py`** và được truyền xuống qua tham số; mọi phép tính trực tuyến gọi đúng hàm của pipeline (một nguồn sự thật).

---

## 9. Kiểm thử và đánh giá

**100 kiểm thử** (`python -m pytest`): dữ liệu tổng hợp có đáp án biết trước (lớp lạm phát, lớp ép điểm, lớp bị nâng điểm quá trình), hồi quy cho các lỗi đã sửa ở bản 1.0, tính chất toán học (đơn điệu, bị chặn, LOO), lưu/nạp artifact, chấm lớp mới online nhất quán với batch; nhóm `-m real_data` chạy trên dữ liệu BTC.

**Đánh giá bán tổng hợp** (`neu-aip evaluate benchmark`): cấy 5 kịch bản bất thường × 3 cường độ vào các lớp thật đang bình thường, đo khả năng tìm lại (3 lần lặp × 8 lớp):

| Bộ phát hiện | AUC TB | Tìm lại trong top 5% | Gắn cờ sai (lớp sạch) | Gắn cờ trên dữ liệu gốc |
|---|---|---|---|---|
| **Bản 2.0** | **0,768** | **32,4%** | **0,0%** | **0,9%** |
| Bản 1.0 | 0,749 | 29,2% | 0,1% | 3,6% |
| Z-score ngây thơ (đề bài gợi ý) | 0,668 | 22,4% | 0,0% | 2,3% |

Bản 2.0 vượt trội ở *cho điểm đồng loạt* (AUC 0,95 so với 0,85 ở cường độ 0,5), *điểm không phản ánh năng lực* (0,79 vs 0,68) và *nâng điểm quá trình* (0,79 vs 0,60); **kém bản 1.0 ở dịch mức thuần chiều giảm** (0,67 vs 0,83 ở −1 điểm; trước khi thêm tín hiệu "tỷ lệ A thấp bất thường" là 0,63) — chi tiết và hướng xử lý ở tài liệu nghiên cứu, mục 5–6.

---

## 10. Khả năng mở rộng (n > 10⁵)

| Thiết kế | Lý do |
|---|---|
| Vector hoá hoàn toàn, **không** `groupby.apply` / `iterrows` trong đường tính | Mọi phép gộp dùng `np.bincount` |
| Backfitting O(n) mỗi vòng | Không nghịch đảo ma trận O(n³) |
| Null Monte Carlo theo khối thích ứng (≤ 4 triệu giá trị/khối) | Bộ nhớ không tăng theo n |
| Giai đoạn dùng chung chạy **một lần** cho hai chế độ | Bản 1.0 chạy lại toàn bộ |
| API **nạp artifact**, không tính lại | Khởi động < 0,1 s; truy vấn đọc < 10 ms |

| Lượt điểm | Lớp | SV | Thời gian (1 chế độ) | trong đó Giải pháp 1 | Bộ nhớ đỉnh |
|---|---|---|---|---|---|
| 99.799 | 2.222 | 12.494 | 32 s | 20 s | 393 MB |
| 299.803 | 6.666 | 37.488 | 88 s | 54 s | 670 MB |
| 999.831 | 22.222 | 124.957 | 285 s | 173 s | 2,0 GB |

Thời gian tăng **tuyến tính** theo n (×10 dữ liệu → ×8,9 thời gian). Số đo chạy kèm `tracemalloc` (đo bộ nhớ) nên chậm hơn thực tế; phần lớn thời gian là null Monte Carlo của Giải pháp 1 — có thể giảm `mc_replicates` hoặc chạy song song theo khoa/năm khi cần.

---

## 11. Hạn chế đã biết

1. **Độ phủ dữ liệu rất lệch.** Chỉ SV khoa KH06 học nhiều môn; 1.260/4.985 SV không đủ dữ liệu để xếp loại (`UNRATED`); 21 lớp chỉ so sánh được theo giả định nhóm tương đương.
2. **Trôi điểm theo môn** (ví dụ M057: 6,7 → 9,8 trong 6 năm) làm tăng biến thiên "bình thường" của môn đó và giảm độ nhạy với lớp lạm phát trong chính môn — đưa vào lộ trình.
3. **Điểm 0 và Thi = 0 lẫn cả vắng thi và bỏ học**; hệ thống loại khỏi thống kê phân phối và đếm riêng.
4. **Chỉ có điểm lần 1**; **thời khoá biểu không join được** với bảng điểm (mã riêng, theo cảnh báo của BTC).
5. **Không có thông tin giảng viên, hình thức thi, ngành, điểm đầu vào** — kết luận dừng ở mức *lớp học phần*.
6. Ngưỡng phân loại mịn hơn mức dữ liệu phân giải — xem Mục 5.

---

## 12. Tuân thủ điều kiện sử dụng dữ liệu

Bộ dữ liệu của BTC chỉ dùng để **phân tích tổng hợp**. Hệ thống không xác định danh tính sinh viên hay giảng viên; mọi mã định danh giữ nguyên dạng đã mã hoá; không có dữ liệu nào được gửi ra dịch vụ bên ngoài (dashboard và API chạy cục bộ, không gọi CDN).

---

## 13. Phụ lục kê khai ứng dụng AI

Xem **[`docs/PHU_LUC_AI.md`](docs/PHU_LUC_AI.md)** — kê khai theo Mục 3.4 của thể lệ (đã bổ sung mục 7 cho đợt cải tiến 2.0, đội cần rà soát).
