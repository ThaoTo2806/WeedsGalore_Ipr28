# WeedsGalore — tổng kết Cell 1–21 và kế hoạch thực nghiệm mở rộng Cell 22–34

**Mục đích:** tài liệu bàn giao cho coding agent và hướng dẫn chạy Kaggle, phục vụ sửa bài FJCAI 2027. Đây là kế hoạch triển khai, chưa phải bản patch đã chạy. Không thay thế README gốc của repo.

## 1. Trạng thái đã khóa

- Repo: `https://github.com/ThaoTo2806/WeedsGalore_Ipr28.git`.
- Kaggle root: `/kaggle/working/WeedsGalore_Ipr28`.
- Commit đã dùng cho 20 checkpoint: `5d0c96bdc7c3a99dc37109e071220566229de41a`.
- Dataset: `/kaggle/input/datasets/thothanh28/weedsgalore-dataset/weedsgalore-dataset`.
- Split hash: `675667edf3f35f16`; train/val/test = 104/26/26; ảnh 600×600; R,G,B,NIR,RE; BG=0, Crop=1, Weed=2.
- Kết quả cũ: `results/llr_revision/` (chỉ đọc). Kết quả mới: `results/llr_extension/` (tạo mới).
- 20 final EMA, 40 lượt test, 1.040 bản ghi ảnh, 68.480 bản ghi instance, 1.040 mask, 8 hình PNG/PDF. SHA256 checkpoint khớp test 20/20 theo log Cell 21.
- Backup: `LLR_PAPER_EVIDENCE.zip` (20.23 MiB theo log), `LLR_FINAL_CHECKPOINTS_20.zip` (1.704 GiB), `LLR_FINAL_BACKUP_REPORT.json`. Lưu checkpoint ZIP lên Kaggle Dataset trước khi đổi session. Không xóa bản gốc.
- Đã mở evidence ZIP, kiểm tra CRC và đọc bảng/mã nguồn lưu trong ZIP. Checkpoint ZIP không được cung cấp trực tiếp ở đây; trạng thái checkpoint dựa trên log người dùng.

## 2. Nhật ký Cell 1–21 (tất cả đã hoàn thành)

| Cell | Nội dung | Kết quả |
|---|---|---|
| 1–5 | Audit repo, GPU, checkpoint, config, split, lịch sử Git, protocol D4 | Không tìm được raw checkpoint tương thích; commit cũ 66b5470 không truy xuất được |
| 6 | Encoder H/2 seed 0 | PASS |
| 7 | Raw LLR seed 0 | PASS |
| 8 | Encoder H/2 seed 1–4 | 5/5 |
| 9 | Raw LLR seed 1–4 | 5/5 |
| 10–11 | F1 LLR seed 1–4 rồi seed 0 | 5/5 cùng source mới |
| 12 | Audit baseline cũ | Flags khớp nhưng không xác minh source cũ; quyết định retrain |
| 13–14 | Freeze manifest, test 15 checkpoint LLR | 30 lượt, 780 bản ghi ảnh |
| 15 | Paired bootstrap và date cluster | 28+28 so sánh |
| 16, 16A–D | Train baseline; xử lý disk full, backup, retrain seed 1, hoàn tất seed 2–4 | 20/20 checkpoint; không dùng checkpoint lỗi |
| 17 | Test baseline và hợp nhất | 40 lượt, 1.040 bản ghi; GT khớp |
| 18 | Bootstrap toàn bộ | 42+42; 56/56 kết quả Cell 15 tái lập |
| 19A | Audit instance annotation, tạo size bins từ train | 156/156 official; coverage 100% |
| 19B và các bước size analysis | Instance recall, mask, bootstrap | 68.480 bản ghi, 36 so sánh |
| 20 | Hình định tính và zoom | 8 file; prediction audit PASS |
| 21A, 21 | Sửa audit CSV 84 dòng, đóng gói | ZIP và SHA256 PASS |

## 3. Protocol chung phải giữ nguyên

Nguồn chuẩn: `run_config.json` và `planned_flags.json` của Raw LLR seed 0 trong evidence, không tự suy từ defaults CLI. `source/FROZEN_PROTOCOL_EXP31.json` là protocol lịch sử; manifest all20 là trạng thái thực tế mới hơn.

- 100 epochs; seed 0–4; Adam; LR 0.0003; cosine; warmup 5 epochs; min LR ratio 0.01; batch 8; accumulation 4; AMP; workers 2; EMA 0.99; weighted CE (0.9/1.0/1.3) + Dice weight 0.3; final EMA, không chọn theo test.
- MiT-B2 pretrained `nvidia/mit-b2`; 5-channel encoder; decoder 128, low-level 48, concat 176; H/2 = 300×300. Tắt CCMC, attention, spectral gating, các auxiliary loss/gate/point refinement; lấy flags đầy đủ từ config.
- Dataset loader hiện tại đọc PNG bằng `plt.imread`, stack R,G,B,NIR,RE; không có bước chuẩn hóa mean/std riêng trong loader này. Audit thêm augmentation và các bước downstream trước khi mô tả preprocessing; không tự thêm ImageNet normalization.
- Test FP32 batch 1, scale 1.0, no augmentation; No TTA và D4 (8 phép biến đổi, inverse về hệ tọa độ gốc, **mean logits** rồi argmax). Không dùng probability averaging của evaluator khác.
- Pooled confusion matrix toàn ảnh; mIoU trung bình 3 lớp; Boundary F1 crop/weed tolerance 3 px, inner boundary 3×3, loại vùng ignore lân cận, Euclidean matching, pooled counts; foreground BF1 trung bình crop/weed.
- Bootstrap 10.000 lần, seed 2027, paired seed-image; date-cluster sensitivity 4 ngày (8,8,8,2 ảnh); tái sử dụng indices Cell 18 nếu cùng test. CI percentile 95%, không hiệu chỉnh đa so sánh. Không coi seed×ảnh là các quan sát độc lập.
- Test WeedsGalore đã được xem trong phát triển: `exploratory_previously_exposed`. Không tuyên bố test độc lập mới.

## 4. Kết quả chính thức đến Cell 21

Mean ± sample SD, 5 seed. Đơn vị %; params triệu.

| Method | Params | Val final EMA mIoU | Test No TTA mIoU | Test D4 mIoU | Weed No TTA | Weed D4 |
|---|---:|---:|---:|---:|---:|---:|
| No LLR | 24.4012 | 82.3343 ± 0.1855 | 84.31 ± 0.15 | 84.64 ± 0.15 | 77.54 ± 0.24 | 77.99 ± 0.14 |
| Encoder H/2 | 24.6093 | 83.3656 ± 0.1836 | 84.95 ± 0.12 | 85.43 ± 0.19 | 78.71 ± 0.27 | 79.40 ± 0.25 |
| F1 LLR | 24.6087 | 83.5570 ± 0.2177 | 85.10 ± 0.19 | 85.53 ± 0.15 | 78.82 ± 0.22 | 79.39 ± 0.17 |
| Raw LLR | 24.6078 | 84.1180 ± 0.3903 | 86.07 ± 0.23 | 86.39 ± 0.23 | 80.61 ± 0.33 | 81.00 ± 0.30 |

| Raw vs control | Δ mIoU No TTA (pp), 95% CI | Δ mIoU D4 (pp), 95% CI |
|---|---|---|
| No LLR | +1.7612 [1.2937,2.5650] | +1.7560 [1.3059,2.5288] |
| Encoder H/2 | +1.1234 [0.7508,1.5543] | +0.9608 [0.6383,1.3491] |
| F1 LLR | +0.9664 [0.5585,1.4815] | +0.8614 [0.5085,1.3135] |

Tất cả sáu so sánh mIoU thắng 5/5 seed và CI date-cluster dương. Primary CI dương 40/42; cluster 38/42. Raw vs baseline Weed IoU +3.0677 pp No TTA, +3.0070 D4; Weed BF1 +2.0890 và +2.0340 pp. Crop BF1 No TTA CI chứa 0, không khẳng định mọi metric đều cải thiện chắc chắn.

| Method | BF1 Crop No TTA | BF1 Weed No TTA | BF1 FG No TTA | BF1 FG D4 |
|---|---:|---:|---:|---:|
| No LLR | 92.68 | 89.85 | 91.27 | 91.56 |
| Encoder H/2 | 92.73 | 90.77 | 91.75 | 92.09 |
| F1 LLR | 92.84 | 90.85 | 91.85 | 92.22 |
| Raw LLR | 93.39 | 91.94 | 92.67 | 93.08 |

Size bins: small ≤45 px; medium 46–147 px; large >147 px, diện tích mask gốc; ngưỡng quantile train. Train 6509, val 1808, test 1712 instances; test 622/501/589. Metric là macro-average per-instance pixel recall, không phải detection recall hay instance IoU.

| Method | Small No TTA | Medium No TTA | Large No TTA | Small D4 | Medium D4 | Large D4 |
|---|---:|---:|---:|---:|---:|---:|
| No LLR | 46.57 | 70.94 | 89.56 | 47.37 | 71.17 | 89.71 |
| Encoder H/2 | 55.18 | 76.58 | 90.81 | 55.88 | 77.19 | 91.08 |
| F1 LLR | 57.03 | 77.92 | 91.35 | 57.94 | 78.27 | 91.73 |
| Raw LLR | 54.41 | 74.98 | 90.18 | 55.39 | 75.15 | 90.31 |

F1 tốt hơn Raw về macro-instance recall. Size bootstrap 18 primary +18 cluster; 12 so sánh cluster có draw không hợp lệ (small 45/10000, large 37/10000 mỗi so sánh liên quan); loại và báo cáo, không điền 0. Không tuyên bố Raw vượt trội mọi tiêu chí.

Efficiency smoke trước đây (T4 FP32 batch 1): baseline 24,401,155 params / 24.919 G MACs / 40.31 ms; raw 24,607,827 / 43.600 G / 49.67 ms; F1 24,608,739 / 43.682 G / 50.09 ms; H/2 24,609,267 / 43.518 G / 50.33 ms. THOP chỉ đếm các phép được hỗ trợ, không phải FLOPs đầy đủ. Raw tăng 0.85% params nhưng ~75% MACs đếm được so với baseline; không gọi là chi phí tính toán không đáng kể. D4 8 forward, không phải ensemble 8 model.

Fig. 2: representative 2023-05-25_0170 (+4.58 pp Weed IoU), strong 2023-05-25_0681 (+11.09), least-improved 2023-06-15_0169 (+1.28). Không có negative full-image case trong phạm vi seed0 No TTA đã xét. Chỉnh legend error map, thêm strong case, ghi IoU toàn ảnh dưới zoom; không cần inference lại. Dùng hình gốc, không ảnh log.

## 5. File evidence cần dùng

Trong `LLR_PAPER_EVIDENCE.zip`, prefix `llr_revision/`:

- `test_eval_manifest_all20.json`, `four_arm_validation_comparison.json`, từng arm/seed `run_config.json`, `run_summary.json`, `planned_flags.json`.
- `test_evaluation_all20/{paper_table_mean_sd.csv,aggregate_numeric.csv,all_seed_test_results.csv,all_per_image_stats.csv,paired_test_comparison.csv,frozen_test_protocol.json}`.
- `bootstrap_analysis_all20/{bootstrap_all_metrics.csv,date_cluster_sensitivity.csv,paper_bootstrap_table.csv,bootstrap_resampling_indices.npz,bootstrap_protocol.json}`. CSV tổng có **84**, không phải 42 dòng.
- `size_analysis/{instance_bins.json,official_instance_coverage.csv,all_instance_results.csv,paper_size_recall_table.csv,size_recall_bootstrap.csv,predictions/}`.
- `qualitative_figures/` chứa Fig2_main_comparison, Fig2_zoom_details, Supplementary_all_controls, Supplementary_all_controls_zoom (PNG/PDF), selection protocol và review.
- `source/` chứa source/config/split snapshot; `ARCHIVE_MANIFEST.json` chứa SHA256 và limitations.

## 6. Ba thực nghiệm mở rộng — phạm vi và file cần sửa

### A. DeepLabV3+ deterministic ResNet-50, 5 seed

Mục tiêu: đối chứng tự huấn luyện cùng split/protocol; không đồng nhất với probabilistic DeepLabV3+ công bố trong paper gốc. Không dùng kết quả một seed cũ thay seed mới khi provenance không đủ.

**Không cần sửa kiến trúc theo mặc định.** Source trong ZIP xác nhận `src/train.py` khoảng dòng 421 gọi `deeplabv3plus_resnet50`, dòng 425 thay conv1 bằng Conv2d 5 kênh. Đây là conv1 khởi tạo mới, không phải copy RGB pretrained; cần ghi rõ trong paper. Giữ hành vi cũ để nhất quán với baseline lịch sử; nếu muốn đổi initialization phải khai báo protocol mới trước train, không đổi sau khi xem test.

| File | Hành động |
|---|---|
| `src/train.py` | Audit nhánh deterministic và flags, không sửa nếu chạy đúng |
| `src/nets/deeplabv3plus/modeling.py` | Audit ResNet50, output stride mặc định 8, không sửa |
| `src/nets/deeplabv3plus/backbones/resnet.py` | Audit local pretrained path hoặc download, không sửa nếu tương thích |
| `src/evaluate.py` | Audit strict loading; không dùng trực tiếp nếu metric/D4 không khớp |
| `configs/llr_extension/deeplabv3plus.json` | Tạo mới: frozen flags |
| `src/scripts/llr_extension_eval.py` | Tạo mới: evaluator dùng chung với RGB-only, tái lập Cell 17 |

Flags override từ Raw seed0: `segformer=False, unet=False, backbone=b0, dlv3p_do=False, spectral_guided=False, use_attention=False, ccmc=False, use_low_level_refine=False, llr_source=none, pretrained_backbone=True, in_channels=5`. `backbone=b0` là flag không điều khiển ResNet50 ở nhánh này. Audit `ckpt_resnet` và hash pretrained, shape input/output, finite loss/backward, EMA strict load. Nếu batch 8 OOM, dừng; đề xuất microbatch nhỏ hơn + accumulation tương ứng, ghi rõ BN khác biệt và không gọi là hoàn toàn cùng protocol. Không tự thay đổi flags.

### B. Independent test (ứng viên Maize2024)

Mục tiêu: đánh giá zero-shot ngoài miền, không fine-tune, không chọn checkpoint/hyperparameter dựa trên test mới. Dùng 20 checkpoint hiện tại; có thể thêm 5 DeepLabV3+ đã hoàn tất nếu freeze trước inference. Không bắt buộc chạy lại tập này sau khi RGB-only hoàn tất; nếu muốn so sánh cả RGB-only thì phải định trước và chạy sau khi train RGB-only, không dùng kết quả external để điều chỉnh model.

**Blocker:** chưa xác minh dataset thực tế, quyền tải, đủ 5 band, registration, label mapping, ignore mask, GSD, annotation regions và lịch sử truy cập của người dùng. Không giả định có sẵn hoặc tự tạo NIR/RE. Nếu thiếu band/nhãn tương thích hoặc đã dùng để tune, dừng và báo cáo; không gọi là independent test.

| File | Hành động |
|---|---|
| `src/datasets/weedsgalore/weedsgalore.py` | Chỉ đọc tham chiếu preprocessing, không sửa |
| `src/datasets/maize2024.py` | Tạo mới sau audit format thực tế; loader 5 band, valid mask, scene/region ID |
| `src/datasets/__init__.py` | Chỉ thêm export nếu cần, không đổi loader cũ |
| `configs/llr_extension/maize2024_protocol.json` | Tạo mới: mapping, hashes, vùng valid, tiling, model manifest, metrics |
| `src/scripts/evaluate_maize2024.py` | Tạo mới: strict load, zero-shot, pooled metrics, per-region records |

Audit nguồn/license, band order, scale/range, kích thước, label IDs và vùng không gán nhãn. Nếu ảnh lớn, freeze tiling 600×600, overlap/padding/stitch logits và xử lý biên trước test; chỉ tính vùng gán nhãn, tránh đếm trùng overlap. Không map unlabeled thành background. BF1 3 px chỉ so sánh khi ý nghĩa độ phân giải phù hợp; báo GSD và giới hạn. Báo số scene/region độc lập; không coi tile là độc lập, CI theo scene/region chỉ khi đủ đơn vị. Nếu chỉ vài region, ưu tiên mô tả, không overclaim. Lưu manifest checkpoint SHA, dataset hashes, mapping, metrics, masks và audit. Không sửa train.py cho external test.

### C. RGB-only refinement — 5 seed

Mục tiêu: tách lợi ích của việc đưa NIR/RE **trực tiếp vào nhánh LLR**, không loại chúng khỏi encoder. Không thể suy ra đóng góp riêng từng band nếu chỉ ablate cả hai cùng lúc.

**Thiết kế ưu tiên:** thêm `llr_source='raw_rgb'`. Giữ nguyên encoder 5 kênh và nhánh Conv 5→48, chỉ mask hai kênh cuối thành 0 ngay trước low-level branch. Không thay input x dùng bởi encoder, không sửa in-place, không đổi normalization hoặc augmentation. Ví dụ ý tưởng (agent phải tích hợp đúng source):

```python
# __init__: raw_rgb dùng cùng LowLevelRefine như raw
if llr_source in ('raw', 'raw_rgb'):
    self.low_level = LowLevelRefine(in_channels=in_channels,
                                    out_channels=low_level_channels)
# forward: giữ nguyên đường encoder
if self.llr_source == 'raw_rgb':
    x_llr = torch.cat((x[:, :3], torch.zeros_like(x[:, 3:])), dim=1)
    parts = [coarse_up, self.low_level(x_llr)]
```

Validate `in_channels == 5` cho raw_rgb. Giữ nguyên nominal params 24,607,827 và convolution MACs; effective input information/gradient của 2 band bị loại, chi phí mask nhỏ có thể khác. Không thêm parameter/buffer vào state dict cũ. Không dùng conv 3→48 nếu mục tiêu giữ đúng nominal cost (sẽ giảm 864 params). Không gọi mô hình là RGB-only toàn mạng.

| File (đường dẫn thực tế trong ZIP) | Sửa gì |
|---|---|
| `src/nets/segformer.py` (~235–302) | Thêm enum validation, init raw_rgb, forward mask; giữ nguyên raw/f1/encoder_h2/none |
| `src/train.py` (~101, 408–412) | Thêm raw_rgb vào enum, truyền qua builder, guard 5ch + LLR enabled + segformer + ccmc false |
| `src/evaluate.py` (~40, 71–78) | Thêm enum, strict load đúng source |
| `src/ccmc_common.py` (~21, 100) | Thêm enum và builder support; không nới các guard đặc biệt yêu cầu raw |
| `src/scripts/llr_control_smoke.py` | Thêm raw_rgb; kiểm tra shape, finite gradients, strict load, params/MACs, mask |
| `src/scripts/llr_extension_eval.py` | Dùng evaluator mới ở A, thêm raw_rgb manifest support |
| `configs/llr_extension/raw_rgb.json` | Tạo mới frozen config; chỉ đổi source, seed, output path từ raw |

Không sửa `src/evaluate_ccmc.py` nếu không cần; nếu dùng phải giữ guard registered arm và không đổi mean-logits protocol. Không sửa evaluator lịch sử có hardcode raw để tránh phá tái lập; dùng script mới.

**Acceptance tests bắt buộc trước train:**

1. Compile các file sửa, diff chỉ phạm vi cho phép, commit mới và lưu patch.
2. Strict load checkpoint cũ cả 4 arm; chạy input cố định trước/sau patch ở eval FP32; logits khớp (ưu tiên exact, nếu không ghi tolerance và nguyên nhân). Có thể dùng một seed mỗi arm để smoke, xác minh strict load cả 20 nếu khả thi.
3. Encoder nhận đủ 5 band (hook); branch nhận RGB nguyên vẹn và NIR/RE zero; x không bị mutate. Thay NIR/RE chỉ ở input branch không làm đổi branch output; không đòi output toàn mạng bất biến vì encoder vẫn dùng 5 band.
4. Kiểm tra gradient hai input-channel weight bị mask bằng 0 tại conv đầu nhánh (gradient data loss; weight decay nếu có phải tách); RGB gradient finite, encoder gradient finite.
5. Params đúng 24,607,827; MACs cùng convolution budget với raw; đo latency cùng điều kiện. Test forward/backward AMP, checkpoint round-trip strict, seed0 smoke không dùng test để chỉnh.
6. Nếu patch làm đổi hành vi model cũ, dừng, sửa patch; không tự retrain 20 model cũ.

## 7. Lịch Cell 22–34 (chạy từng cell, đợi output PASS)

| Cell | Nội dung | Ước tính |
|---|---|---|
| 22 | Restore/audit 20 EMA, disk, GPU, pretrained ResNet, DeepLab smoke; freeze flags | 5–10 phút |
| 23 | Train DeepLab seed 0–4 trong một cell, audit từng seed, prune intermediate sau verify | 2–3 giờ (chưa benchmark) |
| 24 | Test 5 DeepLab, No TTA/D4, BF1, paired bootstrap với Raw | 5–10 phút |
| 25 | Audit availability/format Maize2024 và xác nhận chưa dùng tune | 5–10 phút nếu đã có data |
| 26 | Loader + mapping + freeze external protocol | 10–20 phút hoặc hơn |
| 27 | Zero-shot inference 20 checkpoint (thêm DeepLab nếu đăng ký trước) | 10–20 phút có điều kiện |
| 28 | External metrics, per-region, audit | 5–10 phút |
| 29 | Patch raw_rgb, diff/compile, commit mới | 5–15 phút |
| 30 | Smoke và regression checks | 5–10 phút |
| 31 | Train RGB-only seed0 | ~27 phút |
| 32 | Train RGB-only seed1–4 trong một cell | ~1 giờ 50 phút |
| 33 | Test RGB-only 5 seed, paired bootstrap Raw vs RGB-only; size recall nếu cùng protocol | 5–15 phút |
| 34 | Tổng hợp, archive, SHA256, paper tables | 5–10 phút |

Tổng dự kiến 13 cell, 10 checkpoint mới, 30 checkpoint cuối. Khoảng 5–7.5 giờ GPU/workflow tuần tự nếu data sẵn và smoke PASS; không gồm thời gian tải/chuẩn bị dataset ngoài, sửa lỗi hoặc OOM. Hai T4 có thể chạy seed độc lập song song sau audit RAM/disk/I/O; 3–4.5 giờ chỉ là ước tính lạc quan, không cam kết. Có thể đổi thứ tự B/C nếu muốn external test bao gồm cả 30 model, phải freeze trước khi xem external result.

## 8. Quy tắc an toàn và bàn giao coding agent

- Tạo branch/commit mới từ source snapshot đã xác minh; không reset hoặc overwrite kết quả cũ. Nếu repo hiện tại khác commit, kiểm tra diff trước. Ghi old/new commit, source hashes, environment, split hash, pretrained hash, command, flags, seed, params, final EMA hash, summary mỗi run.
- Không chạy training trong bước sửa code. Agent chỉ sửa/tạo file theo bảng, chạy compile/unit/smoke nếu môi trường cho phép, báo file diff và test chưa chạy. Kaggle chạy từng cell theo người dùng; không gửi cả 13 cell một lúc.
- Khôi phục checkpoint từ backup nếu session mới; verify manifest SHA trước dùng. Không dùng failed_diskfull folder. Audit dung lượng trước train; giữ final EMA + config + log; chỉ prune intermediate sau verify và backup. Không xóa checkpoint gốc.
- Evaluator mới phải tái lập metric Cell 17 trên dữ liệu cũ (pooled CM/BF1), dùng cùng D4 mean logits, strict load, matched GT và bootstrap indices. Không gộp external với WeedsGalore trong cùng pooled CM.
- Tách output `results/llr_extension/{DEEPLABV3PLUS, B2_RAW_RGB, external_maize2024, test_evaluation, bootstrap_analysis}`. Không sửa CSV cũ. Tạo `LLR_EXTENSION_PAPER_EVIDENCE.zip`, `LLR_EXTENSION_CHECKPOINTS_10.zip`, report SHA; archive đủ protocol và code mới.
- Không thay đổi kiến trúc/threshold/seed sau khi xem test mới. Nếu kết quả RGB-only bằng hoặc tốt hơn Raw, báo trung thực; nếu external giảm mạnh, báo domain shift. Không thêm thử nghiệm tùy tiện để tìm kết quả dương.

## 9. Sau thực nghiệm: sửa bài báo

Cập nhật `FJCAI2027_WeedsGalore.docx` trên bản sao: Abstract, contribution, Related Work, method, Fig1, protocol, tables, BF1, size analysis, Fig2, efficiency, conclusion và references. Tách published benchmark khỏi own retrained baseline. Giữ giới hạn exploratory của test cũ dù external thành công; external chỉ chứng minh trên dataset/region thực tế đã đánh giá. RGB-only chỉ kiểm tra lợi ích bổ sung NIR/RE tại branch, không tách NIR và RE riêng. CSBRL kết quả âm, WeedMap/PhenoBench không mở rộng claim khi thiếu bằng chứng. Không tuyên bố đã hoàn thành yêu cầu thầy khi chưa có output mới và chưa sửa Word.

**Bước tiếp theo:** coding agent đọc mục 6–8, audit repo và chuẩn bị patch/scripts; sau đó gửi diff và danh sách file đã sửa. Bắt đầu Kaggle Cell 22 khi audit PASS. Các file mới là đề xuất tên/đường dẫn, chưa tồn tại hoặc được thực thi trong repo hiện tại.
