# Image-to-text — BGE-M3 dense + reranker

Hướng này dùng mô tả ảnh đã chuẩn bị sẵn, truy xuất bằng `BAAI/bge-m3`, rồi rerank bằng `BAAI/bge-reranker-v2-m3`. Pipeline không đọc pixels, không sinh mô tả ảnh và không fine-tune. Lệnh chạy và track progress nằm trong [GUIDE.md](../../../GUIDE.md).

## Chuẩn bị dữ liệu

| Đầu vào | Đường dẫn mặc định |
| --- | --- |
| Structured corpus | `data/structured_corpus/structured_corpus.jsonl` |
| Mô tả ảnh corpus | `data/img_to_txt/corpus_image_captioning_transformers/image_captions.jsonl` |
| Mô tả ảnh test | `data/img_to_txt/query_image_captioning_public_test/image_captions.jsonl` |
| Câu hỏi | `data/public_test data/vlsp_2025_public_test.json` |

Wrapper tạo structured corpus từ `data/law_db/vlsp2025_law.json` nếu thiếu hoặc bật `--rebuild-corpus`. Hai file mô tả phải có sẵn. Không dùng dữ liệu train để học trọng số.

Pipeline đọc trường `description` dưới dạng object hoặc chuỗi JSON, kể cả chuỗi bọc trong code fence. Caption corpus ghép theo `filename` của block ảnh, kể cả ảnh trong ô bảng. Caption public test ghép theo `query_id` và được đối chiếu với tên ảnh và nội dung câu hỏi. Pipeline dùng `image_category`, `summary` và các item có `is_relevant: true` cho public test. Câu thiếu caption khớp hoặc thiếu item hợp lệ chỉ dùng văn bản câu hỏi. Hai tham số mô tả của `evaluate.py` vẫn nhận JSON schema cũ khi được chỉ định trực tiếp.

## Pipeline

1. Ghép tên văn bản, tên điều, paragraph và text trong ô bảng với mô tả ảnh. Gộp các record cùng `(law_id, article_id)`.
2. Chia theo dòng thành chunks với ngân sách token mềm, overlap theo số phần tử. Dòng quá dài có thể vượt ngân sách và bị tokenizer cắt khi encode.
3. Encode bằng CLS của BGE-M3, chuẩn hóa L2 và lưu index. Dense và reranker dùng cùng truy vấn được ghép từ câu hỏi và mô tả ảnh tương ứng.
4. Tính tích vô hướng query/chunks; lấy top chunks, nhóm theo cặp ID, chọn shortlist điều luật bằng score chunk lớn nhất và giữ evidence mỗi điều.
5. Cross-encoder chấm query/evidence; score điều luật là score evidence lớn nhất. Giữ thứ hạng dense và reranker tối đa max(10, top-k) cặp ID khác nhau; mỗi stage xuất prediction top-k và metrics riêng.
6. Yêu cầu tập câu hỏi có nhãn và không rỗng để xuất đủ bốn file kết quả. Nhãn chỉ dùng đánh giá, không đưa vào query.

## Cấu hình

Tham số chi tiết thuộc `evaluate.py`; wrapper chỉ cung cấp một tập con.

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--dense-model` | `BAAI/bge-m3` | Encoder text |
| `--reranker-model` | `BAAI/bge-reranker-v2-m3` | Cross-encoder |
| `--chunk-tokens` | `512` | Ngân sách chunk và giới hạn encode dense, cả query |
| `--chunk-overlap` | `1` | Số dòng overlap |
| `--chunk-shortlist-size` | `200` | Số chunks dense giữ lại |
| `--article-shortlist-size` | `50` | Số điều luật trước rerank, phải ≥ max(10, top-k) |
| `--chunks-per-article` | `3` | Evidence tối đa mỗi điều |
| `--dense-batch-size` | `8` | Batch encode dense |
| `--reranker-batch-size` | `4` | Batch cross-encoder |
| `--reranker-max-length` | `1024` | Giới hạn token cặp query/evidence |
| `--top-k` | `5` | Số cặp ID đầu ra tối đa |
| `--device` | `cuda` | Device cả hai model; hỗ trợ cpu |
| `--rebuild-index` | Tắt ở evaluate | Buộc xây lại cache |
| `--corpus`, `--descriptions`, `--test-descriptions`, `--questions` | Đường dẫn ở trên | Chọn dữ liệu |
| `--index-dir`, `--output-dir` | `runs/img_to_txt/caption_index`, `outputs` | Thư mục cache và kết quả |

Wrapper mặc định buộc xây lại index; `--reuse-index` cho phép cache nếu fingerprint khớp tên model, chunk config, đường dẫn và nội dung corpus/mô tả corpus. `--rebuild-corpus` tạo lại structured corpus. Các tham số training mà wrapper nhận không tác động hướng này.

## Artifact và đánh giá

Luồng optimal K dùng lại index caption của pipeline này. Nó dùng caption JSONL của tập train để ghép các câu thuộc split validation, chọn K từ 1 đến 10 theo F2 riêng cho dense và reranker, rồi áp dụng hai K đó trên public test. Xem cấu hình tại [README của find_optimal_k](../find_optimal_k/README.md).

- `runs/img_to_txt/caption_index/img_to_txt_index.npz` lưu embeddings, candidates và fingerprint.
- `outputs/predictions/img_to_txt_dense_predictions.json`: prediction dense top-k theo schema chính thức.
- `outputs/predictions/img_to_txt_reranker_predictions.json`: prediction sau rerank top-k theo schema chính thức.
- `outputs/metrics/img_to_txt_dense_metrics.json` và `outputs/metrics/img_to_txt_reranker_metrics.json`: metric riêng từng stage, chỉ gồm `f2`, `recall_at_1`, `recall_at_5`, `recall_at_10`.
- `runs/img_to_txt/pipeline.log`: log các stage và heartbeat.

F2 so sánh tập cặp ID từng câu rồi lấy trung bình, ưu tiên recall. Metric lịch sử được tổng hợp trong CHECKPOINT.md; cập nhật README không tạo thêm kết quả đánh giá.

Mỗi stage tính F2 trên prediction tương ứng (mặc định top 5). Recall@1/5/10 dùng thứ hạng của chính stage đó trước khi cắt prediction, loại trùng cặp ID và lấy trung bình recall theo câu; câu có nhãn rỗng được tính 0. Cache và log là artifact nội bộ, không phải kết quả cuối. Các file kết quả cũ không được tự xóa.


Thư mục gốc kết quả chứa hai thư mục con: `predictions/` và `metrics/`; `--output-dir` (ở script có tham số này) chọn thư mục gốc, mặc định public test là `outputs/`.


