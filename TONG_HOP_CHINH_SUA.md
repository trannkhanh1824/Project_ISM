# Tổng hợp chỉnh sửa và tính năng bổ sung: EPL Wage & Transfer DSS

**Repo:** https://github.com/trannkhanh1824/Project_ISM
**Nhánh làm việc:** `feature/dss-improvements` (tách từ `main`, commit `b88036a "Fix 1"`)
**Topic môn học:** Topic 1, Build a decision support system (Laudon & Laudon, Chương 12)

Tài liệu này liệt kê những gì đã **sửa** (lỗi có sẵn trong project) và những gì đã **bổ sung** (tính năng mới), kèm cách đã kiểm chứng.

---

## 1. Các lỗi đã sửa

| # | Lỗi | Mức độ | Hậu quả trước khi sửa | Cách sửa |
|---|---|---|---|---|
| 1 | App báo lỗi ngay khi clone về | Nghiêm trọng | Commit "Fix 1" xóa `epl_players_scored.csv` nhưng `app.py` vẫn đọc file này → `FileNotFoundError` | `app.py` tự chạy preprocess và train khi file thiếu, cũ, hoặc thiếu cột |
| 2 | `model_weights.json` không khớp code và dữ liệu | Cao | File trên GitHub ghi R² = 0.8821; chạy lại đúng code thì ra 0.9111 → số liệu không tái tạo được | Sinh lại file từ pipeline |
| 3 | Mua/bán cầu thủ trùng tên bị tính đôi | Cao | Có 4 cặp trùng `short_name` (A. Onana, B. Johnson, B. Traoré, C. Chukwuemeka); mua 1 người thì thêm cả 2 | Mọi lựa chọn dùng `player_id`; hiển thị kèm tên CLB |
| 4 | Đổi bộ lọc làm mất danh sách đã chọn | Trung bình | Đổi "Filter Squad to Sell" hoặc "Filter Transfer Market" thì các cầu thủ đã chọn bị xóa | Gắn khóa cố định cho ô chọn; giữ lựa chọn khi đổi bộ lọc, tự xóa khi đổi CLB |
| 5 | Không tái tạo được bộ dữ liệu | Trung bình | File Kaggle gốc và notebook đã bị xóa; lọc theo tên giải "Premier League" ra 679 dòng (lẫn giải Ukraine) | Thêm `extract_epl.py` (lọc `fifa_version == 24`, `league_id == 13`), cho ra file giống hệt từng byte |
| 6 | Vị trí lạ bị âm thầm xếp vào FWD | Thấp | Mã vị trí không xác định vẫn được coi là tiền đạo | `preprocess.py` báo lỗi `ValueError` |
| 7 | Cảnh báo `use_container_width` sắp bị Streamlit loại bỏ | Thấp | Cảnh báo liên tục; có thể lỗi ở bản Streamlit mới | Đổi sang `width="stretch"`, yêu cầu `streamlit>=1.50.0` |
| 8 | Lỗi hiển thị | Thấp | Số âm hiện "€-9.0m"; bảng đội hình hiện 10/11 dòng; số tiền không có dấu phân cách | Sửa định dạng `−€9.0m`, bảng đủ 11 dòng, số có dấu phẩy hàng nghìn |
| 9 | Tài liệu sơ sài | Thấp | README 2 dòng; file trùng `README.md.txt`; giả định ngân sách không được nêu | Viết lại README; xóa file trùng; ghi rõ giả định trong sidebar và README |

## 2. Tính năng đã bổ sung

### 2.1. Tải báo cáo quyết định
- Nút tải báo cáo quyết định (CSV) ở tab 2, gồm phí chuyển nhượng, khấu hao, đá chính hay không và kết luận của hệ thống (ứng với giai đoạn Implementation trong mô hình ra quyết định của Simon).
- Các giả định (ngân sách lương mặc định, cách tính phí và khấu hao) được ghi chú ngay trong sidebar và tab 2.

### 2.2. Tab mới "3. Sensitivity & Goal Seeking"
**Sensitivity analysis:**
- Tỷ lệ dùng ngân sách lương khi điều chỉnh toàn bộ lương từ −20% đến +20%.
- Số cầu thủ "Overpaid" khi đổi ngưỡng từ 1.05 đến 1.60.
- Điểm đội hình xuất phát theo từng sơ đồ.
- Lương hợp lý của một cầu thủ khi OVR thay đổi ±5 (cho biết từ OVR nào thì mức lương hiện tại là hợp lý).

**Goal seeking:** chọn mức % ngân sách mục tiêu, app tính ngược:
- Option 1: phải giảm lương toàn đội bao nhiêu %.
- Option 2: thanh lý những cầu thủ overpaid nào, kèm tiền bán thu về và ảnh hưởng tới đội hình chính.
- Danh sách cầu thủ **sẽ vào đội hình chính** và vừa cả ngân sách lương lẫn ngân sách chuyển nhượng, xếp theo mức tăng điểm đội hình trên mỗi €1m chi phí năm.

### 2.3. Đo chất lượng đội hình bằng đội hình xuất phát
- Thay "điểm trung bình cả đội" bằng **điểm 11 cầu thủ tốt nhất** theo sơ đồ (4-3-3, 4-4-2, 4-5-1, 3-5-2, 3-4-3, 5-3-2).
- Tuyến thiếu người: lấy cầu thủ khác đá trái vị trí và trừ 5 OVR; thiếu thủ môn thì đội hình chỉ có 10 người.
- Sơ đồ mặc định theo đội hình chính thức của từng CLB trong FC 24.
- Tab 1 và tab 2 hiện bảng đội hình và danh sách cầu thủ vào/ra đội hình chính.
- **Kiểm chứng:** tương quan 0.987 với đội hình chính thức của 20 CLB (cách cũ: 0.836).

### 2.4. Phí chuyển nhượng và khấu hao hợp đồng
| Mục | Cách tính (chỉnh được ở sidebar) |
|---|---|
| Phí mua | Giá trị thị trường × (1 + % trả thêm), mặc định 0% |
| Phí bán | Giá trị thị trường × % bán (mặc định 100%), giảm thêm 30% nếu hợp đồng còn ≤ 1 mùa |
| Khấu hao | Đường thẳng: phí / số năm hợp đồng (mặc định 5 năm) |
| Net transfer spend | Phí mua − phí bán, so với ngân sách chuyển nhượng (mặc định €100m) |
| Thay đổi chi phí năm | Thay đổi lương × 52 + khấu hao cầu thủ mới |

- Tab 1 thêm: tổng giá trị đội hình, số hợp đồng hết hạn 2024 và giá trị có nguy cơ mất, ngân sách chuyển nhượng.
- Tab 2 thêm: Net Transfer Spend, khấu hao/năm, thay đổi chi phí năm, bảng Transfer Ledger.

### 2.5. Luật quyết định mới
Thứ tự kiểm tra: **OVER BUDGET** (vượt quỹ lương) → **OVER TRANSFER BUDGET** (vượt ngân sách chuyển nhượng) → **WEAKER XI** (đội hình chính yếu đi) → **RECOMMENDED** (đạt mọi điều kiện) → **NEAR CAP** / **HEALTHY**.

### 2.6. Đánh giá mô hình
- 5-fold cross-validation, so với baseline (luôn đoán lương trung bình) và Gradient Boosting.
- Kết quả hiện ở tab 4. Ridge (CV R² 0.911) gần bằng Gradient Boosting (0.923) và giải thích được cho nhà quản lý, nên được giữ lại.

### 2.7. Tái tạo dữ liệu, test và chạy trên Windows
- `extract_epl.py`: tạo lại `epl_players_fc24.csv` từ file Kaggle gốc.
- `tests/test_pipeline.py`: 18 test tự động (pytest).
- `run_app.bat`: double-click để cài thư viện và mở app; lỗi được ghi vào `run_log.txt`.

## 3. Thay đổi theo file

| File | Trạng thái | Nội dung |
|---|---|---|
| `app.py` | Sửa | Tự build dữ liệu; sửa lỗi trùng tên và mất lựa chọn; tab 3 mới; đội hình xuất phát; phí và khấu hao; luật quyết định mới; nút tải báo cáo; ghi chú giả định trong sidebar; định dạng hiển thị |
| `dss_logic.py` | **Mới** | Mô hình chọn đội hình xuất phát và mô hình tài chính chuyển nhượng (tách khỏi giao diện để test riêng) |
| `preprocess.py` | Sửa | Báo lỗi khi gặp vị trí lạ; xuất thêm giá trị, năm hết hợp đồng, vị trí đội hình |
| `train.py` | Sửa | Thêm 5-fold CV và so sánh mô hình |
| `model_weights.json` | Sinh lại | Khớp với code và dữ liệu hiện tại |
| `extract_epl.py` | **Mới** | Lọc dữ liệu EPL từ file Kaggle gốc |
| `tests/test_pipeline.py` | **Mới** | 18 test tự động |
| `run_app.bat` | **Mới** | Chạy app một chạm trên Windows |
| `README.md` | Viết lại | Bài toán, đối chiếu Laudon Ch. 12, pipeline, kết quả, hướng dẫn, hạn chế |
| `.gitignore` | **Mới** | Bỏ qua file sinh ra, file Kaggle gốc, log |
| `requirements.txt` | Sửa | `streamlit>=1.50.0` |
| `README.md.txt` | Xóa | File trùng |
| `DE_XUAT_CHINH_SUA.md` | **Mới** | Bản đề xuất chi tiết, kèm bằng chứng cho từng lỗi |
| `epl_players_fc24.csv` | Giữ nguyên | |

## 4. Kết quả mô hình (dùng trong báo cáo)

| Chỉ số | Giá trị |
|---|---|
| R² log-wage (test 20%, 125 cầu thủ) | 0.9111 |
| R² theo EUR | 0.8653 |
| MAE | €11,198 / tuần |
| 5-fold CV R²: Ridge / Baseline / Gradient Boosting | 0.911 / −0.003 / 0.923 |
| Phân loại (ngưỡng mặc định) | Fair 346 · Overpaid 153 · Underpaid 124 |

## 5. Kiểm thử

| Loại test | Kết quả |
|---|---|
| 18 test tự động (preprocess, mô hình, đội hình, tài chính, app) | 18/18 đạt |
| Test toàn app: 20 CLB × 6 sơ đồ, mua/bán, lương ±20%, bán hết thủ môn, goal seeking, mọi thanh trượt ở min/max | 599 lượt, 0 lỗi |
| Trình duyệt thật: 4 tab × 3 CLB, chọn cầu thủ bằng chuột/bàn phím, tải CSV | 0 lỗi trên trang |
| Công thức tính nhanh mức tăng đội hình so với cách tính đầy đủ | 3.000 phép thử, 0 sai lệch |
| `extract_epl.py` so với file trong repo | Giống hệt từng byte |

## 6. Hạn chế còn lại (nên ghi trong báo cáo)
- Lương, giá trị và chỉ số lấy từ game EA Sports FC 24, không phải hợp đồng thật.
- Không có phí đã trả cho cầu thủ hiện tại → chỉ khấu hao cầu thủ mới mua và không tính được lãi/lỗ khi bán.
- Ngân sách lương và ngân sách chuyển nhượng là giả định (CLB không công bố), người dùng chỉnh được.
- Đội hình chọn theo 4 nhóm vị trí lớn, chưa xét chân thuận, vai trò cụ thể hay thể lực.

## 7. Cách chạy

```bash
cd C:\Users\DELL\Documents\Project_ISM
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Hoặc double-click `run_app.bat`. Để chạy test: `py -m pip install pytest`, sau đó `py -m pytest -q`.
