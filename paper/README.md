# FJCAI 2027 — Kế hoạch sửa code và chạy Kaggle theo review

## 0. Phạm vi và nguyên tắc

Nguồn: `Tôi đánh giá bản thảo FJCAI2027.docx` (review 3 trang) và `exp123.ipynb` (notebook hiện có). Chưa có bản mã nguồn repository mới nhất để kiểm tra trực tiếp. README là đặc tả triển khai, không phải bản patch đã chạy thử. Không sửa paper ở giai đoạn này.

Mục tiêu: phân biệt lợi ích của toàn bộ LLR với lợi ích riêng của nguồn ảnh raw tại H/2. Không tối ưu theo test; khóa thiết kế, seed, metric và quy tắc chọn checkpoint trước khi đánh giá test. Test WeedsGalore đã được truy cập nên vẫn là kết quả thăm dò.

## 1. P0 — Audit trước khi sửa hoặc train

- [ ] Ghi git commit, phiên bản thư viện, GPU, seed, cấu hình và đường dẫn dataset/checkpoint.
- [ ] Xác nhận danh sách ID split 104/26/26 trùng benchmark gốc; lưu manifest và hash. Không tạo split mới để so sánh với kết quả cũ.
- [ ] Kiểm tra đủ 5 checkpoint MiT-B2 raw LLR và 5 checkpoint B2 không LLR; xác nhận backbone B2, 5 kênh, cùng protocol và loại checkpoint (best validation/EMA). Không trộn best_val với final_ema nếu chưa xác nhận tương đương.
- [ ] Kiểm tra checkpoint F1 LLR seed 0–4. Notebook cell index 191–193 (E4.0–E4.2, index bắt đầu từ 0) có lệnh cho DF1 seed 0–2, nhưng không chứng minh đã train xong hoặc dùng B2. Chỉ tái sử dụng khi có config, log, checkpoint và giao thức khớp.
- [ ] Xác nhận pretrained checkpoint, normalization từng band và nguồn thống kê (train only nếu thống kê được tính từ dataset), input train/eval, augmentation, loss, LR schedule, EMA, tiêu chí chọn checkpoint.
- [ ] Kiểm tra `llr_source=none` khác gì `use_low_level_refine=False`; không coi hai cấu hình là đồng nhất nếu code chưa xác nhận.
- [ ] Ghi lịch sử truy cập test và các quyết định thay đổi sau đó; giải thích validation 84.5401 và 84.94007 bằng log/config thực tế.

Lệnh audit chạy trong repository Kaggle (chưa train):

```bash
git rev-parse HEAD
git status --short
python src/train.py --helpshort
python src/evaluate.py --helpshort
python src/evaluate_ccmc.py --helpshort
python src/scripts/profile_model.py --helpshort
grep -nE 'llr_source|low_level_refine|interpolate|stride|concat' src/nets/segformer.py
find /kaggle/input /kaggle/working -type f \( -name 'best_val.pth' -o -name 'final_ema.pth' -o -name 'run_summary.json' \) 2>/dev/null
```

## 2. P1 — Sửa code trước khi chạy GPU

| File | Công việc | Trạng thái |
|---|---|---|
| `src/nets/segformer.py` | Thêm đối chứng encoder-only H/2; giữ raw/F1/baseline cũ | Bắt buộc |
| `src/train.py` | Truyền lựa chọn nguồn LLR, lưu config và checkpoint metadata | Kiểm tra/sửa |
| `src/evaluate.py` | Khởi tạo đúng biến thể, load checkpoint strict, no TTA/D4 | Kiểm tra/sửa |
| `src/evaluate_ccmc.py` | Hỗ trợ biến thể mới, Boundary F1, per-image metrics | Kiểm tra/sửa |
| `src/scripts/profile_model.py` | Params, MACs/FLOPs, latency đồng nhất | Kiểm tra/sửa |
| `src/scripts/make_instance_bins.py` | Kiểm tra instance mask, ngưỡng nhóm và ignore | Tận dụng |
| `src/scripts/compare_runs.py` | Ghép cặp theo seed và image ID, CI | Tận dụng/kiểm tra |
| `src/datasets/weedsgalore/weedsgalore.py` | Audit split, band order, normalization | Không đổi protocol tùy tiện |
| Script visualization mới (tên đề xuất `src/scripts/visualize_llr.py`) | Xuất Fig. 2 và error map | Bổ sung |
| Notebook Kaggle | Thêm cell audit, smoke test, train, evaluate, profile, export | Bổ sung |

Các đường dẫn trên xuất hiện trong notebook, ngoại trừ script visualization mới. Tìm thêm model factory/flag registry dùng chung (ví dụ `src/ccmc_common.py`) nếu thực tế có xử lý `llr_source` tại đó.

### 2.1. Đối chứng quan trọng nhất: encoder-only H/2

- [ ] Thêm giá trị đề xuất `llr_source=encoder_h2` (chưa phải flag có sẵn).
- [ ] Encoder MiT-B2 vẫn nhận RGB + NIR + RE như raw LLR.
- [ ] Nhánh mới chỉ lấy đặc trưng encoder, ví dụ F1, chiếu kênh và nội suy lên H/2; không lấy ảnh raw hoặc skip từ ảnh raw.
- [ ] Giữ decoder chính, vị trí concatenation/fusion, kích thước output, head và loss như raw LLR. Với input 600×600, H/2 = 300×300; dùng kích thước tensor thực tế thay vì giả định mọi tầng chia hết.
- [ ] Chọn projection/refinement có số tham số và MACs gần raw LLR. Đo trước khi train; ghi sai lệch thực tế. Mục tiêu kỹ thuật đề xuất: chênh lệch chi phí tăng thêm khoảng <=5–10% nếu khả thi, không phải ngưỡng do thầy quy định. Không thêm tham số chết để làm đẹp số liệu.
- [ ] Kiểm tra F1 LLR hiện có: nếu nó đã đáp ứng đầy đủ cùng H/2, cùng vị trí fusion và chi phí tương đương, có thể dùng chính nó làm đối chứng sau khi xác nhận với thầy; không chạy hai cấu hình trùng nhau.

Pseudo-code (không copy trực tiếp vào repo khi chưa xem class thực tế):

```python
if llr_source == 'encoder_h2':
    low = encoder_features[0]
    low = encoder_projection(low)
    low = resize_to_actual_raw_llr_grid(low)
    low = matched_refinement(low)
    # dùng cùng fusion/head như raw LLR
```

Không thay đổi hành vi raw, f1, none cũ. Đối chứng này kiểm tra nguồn đặc trưng trong thiết kế đã kiểm soát; không tự động chứng minh mọi lợi ích do NIR/RE hoặc độ phân giải gốc.

### 2.2. Smoke test — phải PASS mới train

- [ ] Forward input `[1,5,600,600]` cho baseline/raw/F1/encoder_h2; log shape từng tầng, fusion, logits; kiểm tra output đúng kích thước và 3 lớp.
- [ ] Backward một batch: loss hữu hạn, gradient nhánh mới khác 0; không có NaN.
- [ ] Lưu/load checkpoint strict; đánh giá một batch no TTA và D4, kiểm tra đảo phép biến đổi đúng.
- [ ] Regression test checkpoint cũ với code mới; kết quả raw/baseline không thay đổi ngoài sai số số học.
- [ ] Profile params/MACs trước khi khóa cấu hình; kiểm tra peak memory và batch size. Không đổi batch riêng cho đối chứng nếu có thể tránh.

## 3. P2 — Train theo thứ tự

| Thứ tự | Cấu hình | Seed | Điều kiện |
|---|---|---|---|
| 1 | B2 encoder-only H/2 | 0–4 | Ưu tiên cao nhất của thầy |
| 2 | B2 F1 LLR | Các seed còn thiếu trong 0–4 | Tái sử dụng checkpoint hợp lệ |
| 3 | DeepLabV3+ MSI | Các seed còn thiếu | Thầy đề nghị nhiều seed, mục tiêu 5 |
| 4 | B2 raw RGB LLR | 0–4 | Chỉ nếu giữ claim riêng NIR/RE |
| 5 | MaskFormer MSI | Theo nguồn lực, ưu tiên 5 | Tùy chọn |
| 6 | WeedMap fine-tune B2 không LLR | Khớp seed đối chứng cũ | Chỉ nếu giữ kết quả chuyển miền |

Kế hoạch chính: 5 lượt encoder-only + 0–5 lượt F1 tùy audit (9 nếu chỉ seed 0 hợp lệ; 7 nếu seed 0–2 đều hợp lệ). Nếu F1 đã là đối chứng H/2 đạt yêu cầu thì không tính trùng. DeepLabV3+ thêm tối đa 4 lượt nếu seed 0 hợp lệ và mục tiêu 5 seeds. Không cần train lại raw/baseline nếu checkpoint và protocol đúng.

### 3.1. Cách chạy an toàn

Notebook cell 191 có COMMON: 104 ảnh train, 5 kênh, 3 lớp, batch 8, LR 0.0003, class weights 0.9/1.0/1.3, Dice weight 0.3, 100 epochs, pretrained, multiscale fusion. Đây là cấu hình tham khảo từ notebook, **không mặc định là protocol B2 của paper**. Lấy đầy đủ flags từ run B2 đã audit, gồm backbone, warmup, EMA, augmentation, checkpoint rule; không tự suy ra flag chọn B2.

Mẫu cell Python sau chỉ chạy khi đã khai báo `PROJECT`, `COMMON_B2` (list flags đã audit, không chứa seed/out_dir/llr_source), và flag mới đã được triển khai. Không chạy nguyên mẫu trước P1.

```python
from pathlib import Path
import subprocess, sys

OUT = Path('/kaggle/working/fjcai_review')
OUT.mkdir(parents=True, exist_ok=True)
for seed in range(5):
    run = f'B2_encoder_h2_s{seed}'
    run_dir = OUT / run
    run_dir.mkdir(exist_ok=True)
    cmd = [sys.executable, 'src/train.py', *COMMON_B2,
           '--use_low_level_refine=True', '--llr_source=encoder_h2',
           f'--seed={seed}', f'--run_name={run}', f'--out_dir={run_dir}']
    # Chỉ skip nếu manifest xác nhận run hoàn tất và config khớp.
    with (run_dir / 'train.log').open('w') as log:
        subprocess.run(cmd, cwd=PROJECT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    # Kiểm tra checkpoint/summary thực tế trước khi chạy seed tiếp.
```

F1: thay `encoder_h2` bằng `f1`, đổi tên run và danh sách seed thiếu. Không dùng resume từ mô hình khác; chỉ resume đúng run và config. Lưu output từng seed ra Kaggle Dataset/Notebook output để tránh mất khi hết phiên. Không ghi đè checkpoint cũ.

Raw RGB nếu cần: giữ encoder 5 kênh, chỉ cắt RGB đúng band order ở nhánh raw và đổi input channels của convolution nhánh đó. Không dùng thí nghiệm RGB-only toàn mô hình (cell 226) làm đối chứng này.

## 4. P3 — Đánh giá không cần train lại

- [ ] Dùng checkpoint đã khóa, chạy no TTA và D4 (8 phép biến đổi mỗi ảnh) cho baseline/raw/F1/encoder-only; lưu mIoU, BG/Crop/Weed IoU, confusion matrix và per-image metrics cho từng seed.
- [ ] Boundary F1 trực tiếp có/không LLR; cố định tolerance (notebook E4.2 dùng `--boundary_px=3`, cần xác nhận phù hợp), ignore, cách tính theo lớp và tổng hợp. Ưu tiên cả Crop/Weed boundary.
- [ ] Small/medium/large weed recall hoặc IoU từ instance mask. Notebook E4.0 có ngưỡng 45 và 147; kiểm tra đơn vị, nguồn và cách tạo bins; cố định trước test. Nếu không có instance mask hợp lệ, không gọi connected components là instance ground truth.
- [ ] Paired bootstrap: ghép đúng image ID và seed, lưu số lần resample (notebook có 10000), seed bootstrap, CI method, cách tính mIoU từ confusion matrices; phân biệt observed difference và bootstrap estimate. Kiểm tra +1.68/+1.69 từ số chưa làm tròn. Nếu metadata cho phép, xét cluster theo đợt bay/khu vực; nếu không, ghi hạn chế.
- [ ] Profile B2 baseline/raw/F1/encoder-only cùng T4, input 1×5×600×600, batch 1, precision, warmup, số lượt đo, CUDA synchronize; báo median latency no TTA/D4, params, MACs hoặc FLOPs và quy ước. Kiểm tra attention/unsupported ops của profiler; không báo FLOPs thiếu như số đầy đủ.
- [ ] Fig. 2: RGB | Ground truth | B2 | B2+LLR | Error map; vùng zoom cỏ nhỏ/lá mảnh, ít nhất một failure case. Quy tắc chọn ảnh và màu lỗi phải rõ; không chỉ chọn ảnh thắng.
- [ ] Maize2024: kiểm tra quyền truy cập, band order, normalization, mapping/ignore, không trùng dữ liệu phát triển; đánh giá checkpoint đã khóa nếu tương thích. Không tuning trên tập này. Nếu không chạy được, ghi rõ tính thăm dò của WeedsGalore trong abstract.

Notebook tham khảo: E4.2 (index 193) gọi `evaluate_ccmc.py` với `--split=val --bins_json=... --boundary_px=3`; E4.4 (195) gọi `profile_model.py`. Cần xác minh flag test/TTA/backbone từ help và source hiện tại trước khi đổi lệnh. Không mặc định script đã hỗ trợ tất cả metric hoặc cấu hình mới.

## 5. Output cần lưu

```text
fjcai_review/
  audit/           # commit, config, split IDs, checkpoint manifest, history
  runs/            # checkpoint, config, log, summary từng seed
  metrics/         # per-seed, per-image, confusion matrices, boundary, size
  statistics/      # paired bootstrap JSON + bảng tổng hợp
  profiles/        # params, MACs/FLOPs, latency, GPU/precision
  figures/         # prediction, error map, zoom, failure case
  external/        # Maize2024 nếu thực hiện
```

- [ ] Bảng chính: baseline/raw/F1/encoder-only × no TTA/D4 × mean ± SD, 5 seeds nếu đủ.
- [ ] Bảng chi phí: params tổng và tăng thêm, MACs/FLOPs, latency, điều kiện đo.
- [ ] Bảng biên/kích thước: cùng checkpoint, cùng protocol.
- [ ] Bảng baseline DeepLabV3+/U-Net: config, seed, checkpoint rule; tách kết quả nội bộ và số trích dẫn.
- [ ] Ghi kết quả âm trung thực. Nếu encoder-only ngang hoặc hơn raw, giới hạn claim ở hiệu quả module LLR; không thay đổi thiết kế dựa vào test để cố đạt kết quả mong muốn.

## 6. Chưa cần làm ở giai đoạn này

Không train thêm ASG gating, CSBRL, calibration hoặc PhenoBench. WeedMap chỉ giữ nếu xác minh mapping/ignore, lý do bỏ scene 004, và có đối chứng fine-tune không LLR; test một scene là hạn chế. Nếu bỏ claim riêng NIR/RE thì không bắt buộc raw RGB. MaskFormer tùy tài nguyên.

## 7. Definition of done

- [ ] P0 audit hoàn tất; P1 smoke/regression PASS; thiết kế đối chứng đã khóa.
- [ ] Encoder-only H/2 và F1 đủ seed hợp lệ (hoặc giải thích vì sao là cùng đối chứng).
- [ ] Boundary F1, profiling và hình trực tiếp baseline/raw đã xuất.
- [ ] Kết quả, log, manifest, checkpoint được lưu và có thể tái lập.
- [ ] Các thí nghiệm chưa làm có lý do và giới hạn claim tương ứng.

Chỉ sau đó mới cập nhật paper: abstract nhấn mạnh Weed IoU, sửa Fig. 1 theo tensor thực tế, thay Fig. 2, chuẩn hóa bảng/refs và rút gọn kết quả phụ. Không cam kết kết quả đối chứng sẽ tốt hơn hoặc bài sẽ được accept.
