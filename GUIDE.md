# Full pipeline, tham số và theo dõi tiến độ

Các lệnh chạy tại thư mục gốc project, dùng `venv1` cho Subtask 1 và `venv2` cho Subtask 2. Chọn một setting của một hướng mỗi lần. Hướng không có reranker ghi hai file `outputs/predictions/{hướng}_predictions.json` và `outputs/metrics/{hướng}_metrics.json`, với tên hướng tương ứng `official_baseline`, `img_to_txt`, `structured_reranker`, `finetune_visual_bge`. Riêng `img_to_txt` và `structured_reranker` ghi bốn file: `outputs/predictions/{hướng}_dense_predictions.json`, `outputs/predictions/{hướng}_reranker_predictions.json`, `outputs/metrics/{hướng}_dense_metrics.json`, `outputs/metrics/{hướng}_reranker_metrics.json`. Mỗi stage có metrics riêng, gồm F2 và Recall@1/5/10; prediction lấy top 5, recall tính từ thứ hạng trước khi cắt top 5. Validation fine-tune lưu nội bộ tại `runs/finetune_visual_bge/validation/`. Lệnh track chạy trong PowerShell thứ hai sau khi pipeline tạo log.

```powershell
Set-Location "C:\Users\long3\Documents\Multimodal QA"
```

GPU là setting mặc định cho các lệnh full pipeline bên dưới: dùng `--device cuda` theo yêu cầu trong `AGENTS.md`. Chỉ chọn CPU khi không thể dùng GPU. Với baseline và dense Visualized-BGE của structured reranker, model tự chọn CUDA khi `torch.cuda.is_available()` trả về `True`, ngược lại tự dùng CPU; tham số wrapper không ép CUDA cho hai phần này. Các bước chuẩn bị dữ liệu và tính metric vẫn dùng CPU theo implementation hiện tại.

## Môi trường Python 3.13

Cài mỗi bộ dependency trong môi trường của subtask tương ứng. Các lệnh dưới đây chọn PyTorch CUDA 13.2.

```powershell
py -3.13 -m venv venv1
py -3.13 -m venv venv2
.\venv1\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
.\venv2\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
.\venv1\Scripts\python.exe -m pip install -r requirements1.txt
.\venv2\Scripts\python.exe -m pip install -r requirements2.txt
```

## Subtask 2 — Baseline Vintern-3B-beta

Full pipeline đọc ảnh và câu hỏi public test, suy luận rồi tính Accuracy. Lần đầu tải checkpoint và mã mô hình từ Hugging Face nếu cache trống.

```powershell
.\venv2\Scripts\python.exe -u src/subtask2/baselines/official/run_pipeline.py --device cuda 2>&1 | Tee-Object -FilePath subtask2_official_baseline.log
```

Nếu không dùng được GPU, đổi `--device cuda` thành `--device cpu` trong lệnh trên.

| Tham số | Mặc định | Setting |
| --- | --- | --- |
| `--device` | `cuda` | GPU dùng BF16 nếu hỗ trợ và FP16 nếu không. CPU dùng FP32. |
| `--model` | `5CD-AI/Vintern-3B-beta` | Có thể dùng đường dẫn checkpoint cục bộ. |
| `--max-tiles` | `12` | Từ 1 đến 12 ô trước thumbnail. Dùng `--max-tiles 6` để giảm token ảnh khi cần giảm VRAM. |

Kết quả ghi vào `outputs/predictions/subtask2_official_baseline_predictions.json` và `outputs/metrics/subtask2_official_baseline_metrics.json`. Theo dõi số câu trong PowerShell thứ hai sau khi file log xuất hiện.

```powershell
Get-Content "subtask2_official_baseline.log" -Tail 50 -Wait
```

## Subtask 2 — Vintern-3B-beta với điều luật tham chiếu chuẩn

Full pipeline tra `relevant_articles` chuẩn của public test trong structured corpus, thêm nội dung điều luật vào prompt rồi suy luận và tính Accuracy.

```powershell
.\venv2\Scripts\python.exe -u -m src.subtask2.oracle_context.run_pipeline --device cuda 2>&1 | Tee-Object -FilePath subtask2_oracle_context.log
```

| Tham số | Mặc định | Setting |
| --- | --- | --- |
| `--device` | `cuda` | Dùng `cpu` khi không thể dùng GPU. |
| `--model` | `5CD-AI/Vintern-3B-beta` | Có thể chỉ định checkpoint cục bộ. |
| `--max-tiles` | `12` | Từ 1 đến 12 ô ảnh trước thumbnail. Dùng `--max-tiles 6` để giảm token ảnh. |
| `--context-tokens` | `2048` | Ngân sách token cho các đoạn điều luật mỗi câu. Dùng `--context-tokens 1024` để giảm độ dài phần luật. |

Kết quả ghi vào `outputs/predictions/subtask2_oracle_context_predictions.json` và `outputs/metrics/subtask2_oracle_context_metrics.json`. Log ghi độ phủ ngữ cảnh, tham chiếu chưa tra được và tiến độ theo câu.

```powershell
Get-Content -Encoding UTF8 "subtask2_oracle_context.log" -Tail 50 -Wait
```

## Official baseline — Visualized-BGE

### Chạy full pipeline — GPU mặc định

```powershell
.\venv1\Scripts\python.exe src/subtask1/baselines/official/run_pipeline.py --device cuda
```

Setting hiện tại: chuẩn bị corpus baseline, tạo embedding, retrieval và evaluate public test. Wrapper nhận `--device`, `--reuse-index`, `--rebuild-corpus`, `--batch-size`, `--accumulation-steps`, `--epochs`, `--max-train-samples` nhưng không sử dụng các giá trị này để thay đổi pipeline baseline. `--device cuda` trong lệnh thể hiện setting GPU mặc định; Visualized-BGE thực tế tự chọn CUDA nếu khả dụng, nên tham số này không bảo đảm model đã chạy GPU.

Loader dùng package `visual_bge` đã cài hoặc tự tìm mã nguồn tại `.runtime/FlagEmbedding/research/visual_bge/visual_bge/modeling.py` nếu thiếu module; không cần đặt `PYTHONPATH` trong lệnh chạy.

Setting token inference tự động trong loader, không có tham số CLI: truncate văn bản corpus/query theo giới hạn tokenizer và position embedding, dành chỗ cho image patch tokens khi có ảnh. Văn bản dài bị cắt cuối theo mặc định tokenizer BGE-M3. Sau lỗi CUDA device-side assert, chạy lại lệnh full pipeline ở tiến trình Python mới; pipeline tạo lại embeddings từ đầu, không resume ở điều luật bị lỗi.

### Track progress

```powershell
Get-Content -Encoding UTF8 "runs/official_baseline/pipeline.log" -Tail 50 -Wait
```

## Image-to-text — BGE-M3 dense + reranker

### Chạy full pipeline — CUDA, xây lại index

```powershell
.\venv1\Scripts\python.exe src/subtask1/img_to_txt/run_pipeline.py --device cuda
```

Pipeline tạo structured corpus nếu thiếu, sau đó xây index, dense retrieval, rerank và evaluate public test. Pipeline đọc caption có sẵn từ `data/img_to_txt/corpus_image_captioning_transformers/image_captions.jsonl` và `data/img_to_txt/query_image_captioning_public_test/image_captions.jsonl`. Log public test ghi số câu ghép được caption. Index lưu tại `runs/img_to_txt/caption_index/`.

| Tham số | Mặc định | Tác dụng |
| --- | --- | --- |
| `--device` | `cuda` | Device cho dense model và reranker; có thể dùng `cpu`. |
| `--reuse-index` | Không bật | Cho phép dùng lại index theo cơ chế kiểm tra cache của image-to-text. Nếu không bật, buộc xây lại index. |
| `--rebuild-corpus` | Không bật | Tạo lại `data/structured_corpus/structured_corpus.jsonl` dù đã tồn tại. |

Các tham số `--batch-size`, `--accumulation-steps`, `--epochs`, `--max-train-samples` được wrapper nhận nhưng không dùng cho hướng này.

### Setting CPU — chỉ khi không thể dùng GPU

```powershell
.\venv1\Scripts\python.exe src/subtask1/img_to_txt/run_pipeline.py --device cpu
```

### Setting dùng lại index

```powershell
.\venv1\Scripts\python.exe src/subtask1/img_to_txt/run_pipeline.py --device cuda --reuse-index
```

### Setting tạo lại corpus và index

```powershell
.\venv1\Scripts\python.exe src/subtask1/img_to_txt/run_pipeline.py --device cuda --rebuild-corpus
```

### Track progress

```powershell
Get-Content -Encoding UTF8 "runs/img_to_txt/pipeline.log" -Tail 50 -Wait
```

## Structured corpus + Visualized-BGE + reranker

### Chạy full pipeline — CUDA, xây lại index

```powershell
.\venv1\Scripts\python.exe src/subtask1/structured_reranker/run_pipeline.py --device cuda
```

Pipeline tạo structured corpus nếu thiếu, sau đó xây index, dense retrieval, rerank và evaluate public test.

| Tham số | Mặc định | Tác dụng |
| --- | --- | --- |
| `--device` | `cuda` | Device của reranker; không điều khiển device tải Visualized-BGE. `cpu` chỉ chuyển reranker sang CPU. |
| `--reuse-index` | Không bật | Cho phép dùng lại index hiện có; cache hướng này không kiểm tra fingerprint. Chỉ dùng khi corpus, trọng số và cấu hình index vẫn phù hợp. |
| `--rebuild-corpus` | Không bật | Tạo lại `data/structured_corpus/structured_corpus.jsonl` dù đã tồn tại. |

Các tham số `--batch-size`, `--accumulation-steps`, `--epochs`, `--max-train-samples` được wrapper nhận nhưng không dùng cho hướng này.

### Setting reranker dùng CPU — chỉ khi không thể dùng GPU

```powershell
.\venv1\Scripts\python.exe src/subtask1/structured_reranker/run_pipeline.py --device cpu
```

### Setting dùng lại index

```powershell
.\venv1\Scripts\python.exe src/subtask1/structured_reranker/run_pipeline.py --device cuda --reuse-index
```

### Setting tạo lại corpus và index

```powershell
.\venv1\Scripts\python.exe src/subtask1/structured_reranker/run_pipeline.py --device cuda --rebuild-corpus
```

### Track progress

```powershell
Get-Content -Encoding UTF8 "runs/structured_reranker/pipeline.log" -Tail 50 -Wait
```

## Fine-tune Visualized-BGE

### Chạy full pipeline — CUDA, cấu hình giảm VRAM, toàn bộ split train

```powershell
.\venv1\Scripts\python.exe src/subtask1/finetune_visual_bge/run_pipeline.py --device cuda --batch-size 1 --accumulation-steps 16 --hard-negative-count 1 --query-max-length 256 --document-max-length 512 --precision fp16 --gradient-checkpointing --epochs 5 --max-train-samples 0
```

Pipeline dùng structured corpus, kiểm tra đầu vào và chuẩn bị alias, tạo manifest/split, mine hard negatives, train, evaluate validation và evaluate public test. Mỗi lần chạy tạo lại manifest, negatives và train từ đầu; wrapper không có resume. Cấu hình giảm VRAM chưa được kiểm thử trên GPU 8 GB; full fine-tuning vẫn có thể OOM ở backward hoặc AdamW.

| Tham số | Mặc định | Tác dụng |
| --- | --- | --- |
| `--device` | `cuda` | Device cho mining, training và evaluation; CPU training dùng FP32. |
| `--batch-size` | `1` | Số query mỗi batch training; documents gồm các positive và hard negatives. |
| `--accumulation-steps` | `16` | Số batch tích lũy gradient trước cập nhật; không chia nhỏ forward documents. |
| `--hard-negative-count` | `1` | Số hard negative tối đa/query khi training; không thay pool mining. Cho phép 0. |
| `--query-max-length` | `256` | Giới hạn token văn bản query trong training, gồm special tokens; không gồm image tokens. |
| `--document-max-length` | `512` | Giới hạn token/document trong training, gồm special tokens; cắt phần cuối văn bản dài. |
| `--precision` | `fp16` | CUDA training chọn `fp16`, `bf16` (GPU hỗ trợ) hoặc `fp32`; loss tính FP32, FP16 dùng GradScaler. |
| `--gradient-checkpointing` / `--no-gradient-checkpointing` | Bật | Tính lại text encoder khi backward để giảm activation; tăng thời gian tính toán. Không bật checkpointing vision encoder. |
| `--epochs` | `5` | Số epoch training. |
| `--max-train-samples` | `0` | 0 dùng toàn bộ split train; số dương giới hạn query train, không giới hạn validation/public test. |
| `--aliases` | `data/finetune_visual_bge/label_aliases.json` | Giữ file alias hiện có hoặc tạo mặc định nếu thiếu. |
| `--rebuild-corpus` | Không bật | Tạo lại `data/structured_corpus/structured_corpus.jsonl`. |

Các tham số token, precision và checkpointing trên chỉ áp dụng training. Mining và evaluation giữ cấu hình inference riêng; validation trong training cũng không dùng giới hạn token training. Model vẫn train toàn bộ encoder, không đóng băng vision.

### Setting giới hạn 100 query train, 1 epoch

```powershell
.\venv1\Scripts\python.exe src/subtask1/finetune_visual_bge/run_pipeline.py --device cuda --batch-size 1 --accumulation-steps 16 --hard-negative-count 1 --query-max-length 256 --document-max-length 512 --precision fp16 --gradient-checkpointing --epochs 1 --max-train-samples 100
```

Lệnh vẫn chạy full pipeline, gồm mining và evaluate validation/public test.

### Setting giảm token document xuống 256

```powershell
.\venv1\Scripts\python.exe src/subtask1/finetune_visual_bge/run_pipeline.py --device cuda --document-max-length 256 --epochs 1 --max-train-samples 100
```

Các tham số không ghi dùng mặc định trong bảng. Giảm token có thể mất nội dung điều luật.

### Setting tạo lại corpus hoặc chỉ định alias

```powershell
.\venv1\Scripts\python.exe src/subtask1/finetune_visual_bge/run_pipeline.py --device cuda --rebuild-corpus --aliases "data/finetune_visual_bge/label_aliases.json"
```

### Track progress

```powershell
Get-Content -Encoding UTF8 "runs/finetune_visual_bge/pipeline.log" -Tail 50 -Wait
```

```powershell
Get-Content -Encoding UTF8 "runs/finetune_visual_bge/train.log" -Tail 50 -Wait
```

Training ghi `Batch start` kèm query IDs và số documents; `Tokenized before encoder` ghi shape `(batch, padded_tokens)` trước từng encoder. `Batch CUDA MiB` ghi allocated, reserved và peak sau mỗi batch; `Failure CUDA MiB` ghi bộ nhớ khi lỗi. Peak được reset đầu mỗi batch. `train.log` được ghi mới khi bắt đầu training; `pipeline.log` ghi nối tiếp.

```powershell
Get-Content -Encoding UTF8 "data/finetune_visual_bge/input_rejections.json"
Get-Content -Encoding UTF8 "data/finetune_visual_bge/manifest_rejected.json"
```

## Tham số theo dõi log

| Tham số / dấu mốc | Ý nghĩa |
| --- | --- |
| `-Encoding UTF8` | Đọc log tiếng Việt theo UTF-8. |
| `-Tail 50` | Hiển thị 50 dòng cuối khi bắt đầu theo dõi. |
| `-Wait` | Tiếp tục hiển thị dòng được ghi thêm; `Ctrl+C` tại cửa sổ track dừng theo dõi. |
| `START stage i/n`, `DONE` | Stage đang bắt đầu hoặc đã kết thúc. |
| `RUNNING` | Heartbeat khoảng 30 giây; không phải phần trăm tiến độ. |
| `FAILED`, `INTERRUPTED` | Pipeline lỗi hoặc bị ngắt. |
| `PIPELINE SUCCEEDED` | Các lệnh đã thoát thành công; cần đọc kết quả đánh giá trước khi xác nhận hướng hoàn thành. |

Log pipeline được ghi nối tiếp qua các lần chạy; đọc từ dòng `BEGIN` gần nhất để theo dõi lần chạy hiện tại.




## Tìm K cố định từ artifact trên validation

Chọn một lệnh mỗi lần tại thư mục gốc. Chỉ inference validation, không train
hoặc evaluate public test. Báo cáo: runs/find_optimal_k/{approach}_validation_k.json.

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/run_pipeline.py --approach official_baseline --device cuda 2>&1 | Tee-Object -FilePath find_optimal_k.log
```

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/run_pipeline.py --approach structured_reranker --device cuda 2>&1 | Tee-Object -FilePath find_optimal_k.log
```

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/run_pipeline.py --approach finetune_visual_bge --device cuda 2>&1 | Tee-Object -FilePath find_optimal_k.log
```

Image-to-text dùng lại index trong `runs/img_to_txt/caption_index/` và đọc caption validation mặc định từ `data/img_to_txt/query_image_captioning_train/image_captions.jsonl`. Chạy full pipeline image-to-text trước nếu thiếu index. Câu thiếu caption hợp lệ vẫn tham gia chọn K bằng văn bản câu hỏi.

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/run_pipeline.py --approach img_to_txt --device cuda 2>&1 | Tee-Object -FilePath find_optimal_k.log
```

`--approach` bắt buộc chọn một hướng; dense/reranker chọn K riêng.
`--device` mặc định cuda, hỗ trợ cpu khi không thể dùng GPU.
`--manifest` mặc định data/finetune_visual_bge/manifest.json, dùng split validation
hiện có. `--corpus` mặc định data/structured_corpus/structured_corpus.jsonl,
phải khớp hash manifest ngoài baseline. `--images-dir` mặc định
"data/train data/train_images". `--checkpoint` mặc định
runs/finetune_visual_bge/best.pt, chỉ dùng fine-tune; có thể chọn last.pt nếu
cùng manifest/split. `--validation-descriptions` cho phép chọn file caption JSONL validation khác cho image-to-text.
Không có setting train/rebuild index. K chạy cố định 1..10, hòa điểm chọn K nhỏ hơn.

Track ở PowerShell thứ hai sau khi tạo log:

```powershell
Get-Content -Encoding UTF8 "find_optimal_k.log" -Tail 50 -Wait
```

## Infer public test với K tối ưu đã lưu

Chọn một hướng mỗi lần, yêu cầu đã có báo cáo validation tương ứng trong runs.

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/infer_optimal_k.py --approach official_baseline --device cuda 2>&1 | Tee-Object -FilePath infer_optimal_k.log
```

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/infer_optimal_k.py --approach img_to_txt --device cuda 2>&1 | Tee-Object -FilePath infer_optimal_k.log
```

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/infer_optimal_k.py --approach structured_reranker --device cuda 2>&1 | Tee-Object -FilePath infer_optimal_k.log
```

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/find_optimal_k/infer_optimal_k.py --approach finetune_visual_bge --device cuda 2>&1 | Tee-Object -FilePath infer_optimal_k.log
```

`--approach` chọn một hướng. `--k-report` mặc định
runs/find_optimal_k/{approach}_validation_k.json. Dùng best_k riêng mỗi stage,
không chọn lại K. Manifest/corpus/checkpoint lấy theo báo cáo tuning;
giữ nguyên checkpoint/index từ lúc tuning. `--device` mặc định cuda,
cpu chỉ khi không thể dùng GPU. `--questions` mặc định
"data/public_test data/vlsp_2025_public_test.json"; `--images-dir` mặc định
"data/public_test data/public_test_images". `--test-descriptions` mặc định
"data/img_to_txt/query_image_captioning_public_test/image_captions.jsonl", chỉ dùng image-to-text.
Image-to-text yêu cầu báo cáo K vừa chọn với index caption tương ứng.
Inference dùng văn bản câu hỏi khi thiếu caption hợp lệ. Giữ mọi câu khi chấm
F2/Recall; metrics ghi số lượng/danh sách fallback, skipped_question_count=0.
Output ở outputs/predictions/{approach}_optimal_k_predictions.json và
outputs/metrics/{approach}_optimal_k_metrics.json; hướng có reranker dùng
{approach}_optimal_k_dense và {approach}_optimal_k_reranker.
F2 chấm top K, Recall@1/5/10 chấm ranking trước cắt.

Track ở PowerShell thứ hai sau khi tạo log:

```powershell
Get-Content -Encoding UTF8 "infer_optimal_k.log" -Tail 50 -Wait
```

## YOLO và truy hồi ảnh, văn bản

Cài thêm Ultralytics trong môi trường dự án nếu chưa có.

```powershell
.\venv1\Scripts\python.exe -m pip install ultralytics
```

Full pipeline xây index từ structured corpus, chọn K và trọng số ảnh trên
validation rồi đánh giá public test. Lần đầu cần tải checkpoint YOLO,
DINOv2 và BGE-M3 nếu chưa có trong cache.

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/yolo_dual_retrieval/run_pipeline.py --device cuda 2>&1 | Tee-Object -FilePath yolo_dual_retrieval.log
```

| Tham số | Mặc định | Setting |
| --- | --- | --- |
| `--device` | `cuda` | Dùng `cpu` khi không có GPU. |
| `--weights` | `best.pt` từ Hugging Face | Chỉ định đường dẫn nếu đã có checkpoint YOLO. |
| `--batch-size` | 8 | Giảm nếu thiếu VRAM khi embed. |
| `--conf` | 0.25 | Ngưỡng confidence YOLO, trong khoảng (0, 1]. |
| `--padding` | 0.08 | Tỷ lệ nới mỗi cạnh crop, trong khoảng [0, 1]. |
| `--depth` | 50 | Số điều tối đa mỗi nhánh trước fusion, tối thiểu 10. |
| `--sign-text-weight` | 0.25 | Trọng số truy vấn bổ sung theo tên biển, trong khoảng [0, 1]. Dùng 0 để chỉ truy vấn bằng câu hỏi gốc. |
| `--class-names-vi` | `class_names_vi.json` cạnh script | File ánh xạ tên lớp YOLO sang tiếng Việt. |
| `--manifest` | `data/finetune_visual_bge/manifest.json` | Manifest chứa split validation. |

Theo dõi tiến độ trong PowerShell thứ hai.

```powershell
Get-Content -Encoding UTF8 "yolo_dual_retrieval.log" -Tail 50 -Wait
```

## Train data assisted img to txt

Full pipeline đọc caption có sẵn của corpus, train và public test, tạo embedding BGE-M3, truy hồi điều luật và ví dụ train, trộn điểm rồi đánh giá public test.

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/train_data_assisted_img_to_txt/run_pipeline.py --device cuda 2>&1 | Tee-Object -FilePath train_data_assisted_img_to_txt.log
```

| Tham số | Mặc định | Setting |
| --- | --- | --- |
| `--device` | `cuda` | Dùng `cpu` khi không thể dùng GPU. |
| `--model` | `BAAI/bge-m3` | Dùng đường dẫn checkpoint BGE-M3 đã tải nếu có. |
| `--batch-size` | `1` | Số văn bản mỗi lượt embedding. |
| `--max-tokens` | `1024` | Giới hạn token của chunk và query. |
| `--overlap-tokens` | `128` | Overlap thân điều giữa các chunk, nhỏ hơn `max-tokens - 2`. |
| `--example-weight` | `0.6` | Trọng số nhánh ví dụ ở ngưỡng giữa, trong khoảng (0, 1). |

Theo dõi tiến độ embedding và kết quả đánh giá trong PowerShell thứ hai.

```powershell
Get-Content -Encoding UTF8 "train_data_assisted_img_to_txt.log" -Tail 50 -Wait
```

## Train data assisted txt

Full pipeline dùng văn bản trong structured corpus và trường `question` của tập train và public test. Pipeline tạo embedding, trộn điểm truy hồi từ corpus và ví dụ train, rồi đánh giá public test.

```powershell
.\venv1\Scripts\python.exe -u src/subtask1/train_data_assisted_txt/run_pipeline.py --device cuda 2>&1 | Tee-Object -FilePath train_data_assisted_txt.log
```

| Tham số | Mặc định | Setting |
| --- | --- | --- |
| `--device` | `cuda` | Dùng `cpu` khi không thể dùng GPU. |
| `--model` | `BAAI/bge-m3` | Có thể chỉ định đường dẫn checkpoint BGE-M3 đã tải. |
| `--batch-size` | 1 | Số văn bản mỗi lượt forward, tối thiểu 1. |
| `--max-tokens` | 1024 | Giới hạn token của chunk và câu hỏi, tối đa 8192. |
| `--overlap-tokens` | 128 | Số token thân điều lặp giữa các chunk, từ 0 đến dưới `max-tokens - 2`. |
| `--example-weight` | 0.6 | Trọng số nhánh ví dụ ở khoảng giữa và khi tập ứng viên ngưỡng cao rỗng, trong khoảng (0, 1). |

Theo dõi tiến độ embedding và kết quả đánh giá trong PowerShell thứ hai.

```powershell
Get-Content -Encoding UTF8 "train_data_assisted_txt.log" -Tail 50 -Wait
```
