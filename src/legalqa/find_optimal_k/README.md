# Tìm K cố định trên validation

## Infer và đánh giá với K đã chốt

`infer_optimal_k.py` đọc `runs/find_optimal_k/{approach}_validation_k.json`,
kiểm tra đúng hướng, split validation và K nguyên trong 1..10 cho mỗi stage.
Giữ manifest, corpus và đường dẫn checkpoint trong báo cáo tuning; kiểm tra
hash manifest/corpus. File checkpoint/index cần giữ nguyên từ lúc tuning,
vì báo cáo hiện chưa lưu hash các artifact này.

Inference dùng lại `generate` của pipeline tuning, chỉ truyền id, image_id,
question; nhãn public test chỉ dùng chấm điểm. Không tìm lại K trên public test.
Kiểm tra không trùng ID/ảnh với train/validation, lấy ranking 10 điều luật duy
nhất, cắt theo best_k riêng từng stage. F2 dùng top K; Recall@1/5/10 dùng
ranking trước cắt. Không training hoặc rebuild index.

Tham số: `--approach` bắt buộc; `--k-report` tùy chọn đường dẫn báo cáo;
`--device` mặc định cuda (cpu khi không thể dùng GPU); `--questions`,
`--images-dir` mặc định JSON và thư mục ảnh public test;
`--test-descriptions` mặc định data/img_to_txt/img_to_txt_test_descriptions.json,
chỉ dùng image-to-text. Cả validation tìm K và inference public test dùng
`build_dense_query` gốc: có mô tả thì nối vào câu hỏi, thiếu thì chỉ dùng câu
hỏi cho dense và reranker. Không skip câu hoặc lọc nhãn. Console ghi fallback;
metrics inference ghi question_only_fallback_count/questions,
missing_description_policy=question_only, evaluation_scope=all_input_questions,
input_question_count, evaluated_question_count và optimal_k; skipped luôn là 0.
File mô tả vẫn phải tồn tại và đúng schema; chỉ thiếu entry image_id mới fallback.

Output public test dùng tên `{approach}_optimal_k` trong outputs/predictions
và outputs/metrics. Với reranker, tên có hậu tố `_dense` và `_reranker`.
Mỗi hướng có hai file JSON, hướng reranker có bốn file; giữ kết quả K=5 cũ.
Metrics chứa F2 và Recall@1/5/10; K áp dụng được in ra console.
Người dùng đã chạy và xác nhận inference cả bốn hướng; image-to-text xác nhận
ngày 22/11/2026 sau sửa question-only, đánh giá đủ 100 câu. Agent chỉ đọc kết quả đã lưu.

Trạng thái: bản question-only đã chạy và hoàn thành theo xác nhận người dùng.
Các kết quả dưới đây dùng đủ 100 câu public test cho cả bốn hướng.

## Kết quả đã lưu

K chọn trên 108 câu validation; kết quả public test như sau:

| Hướng / stage | K | F2 validation | F2 public test | Số câu public test |
| --- | ---: | ---: | ---: | ---: |
| Official baseline | 4 | 0.12191358 | 0.13782738 | 100 |
| Structured dense | 6 | 0.15508257 | 0.15713564 | 100 |
| Structured reranker | 10 | 0.19646763 | 0.22011844 | 100 |
| Fine-tune Visualized-BGE | 2 | 0.24595826 | 0.30231990 | 100 |
| Image-to-text dense | 9 | 0.18650634 | 0.22312197 | 100 |
| Image-to-text reranker | 9 | 0.15792174 | 0.16126642 | 100 |

Image-to-text giữ public_test_45, public_test_53 bằng câu hỏi đơn thuần khi thiếu
mô tả public_test_5_11. Metrics ghi 100 câu được đánh giá, skip 0, fallback 2.
Kết quả này thay thế báo cáo 98 câu trước đây. Mô tả validation
lấy từ data/img_to_txt/img_to_txt_train_descriptions.json, phủ đủ validation;
lỗi train_5_2 trong file img_to_txt_train_descriptions_errors.json không ảnh hưởng
split này. Nguồn: báo cáo runs/find_optimal_k và metrics outputs/metrics có
tên optimal_k. Chi tiết Recall@1/5/10 và phạm vi đánh giá được ghi ở CHECKPOINT.md.

Pipeline đọc split validation có sẵn trong manifest fine-tune, kiểm tra ID và
ảnh không giao train, rồi inference một hướng mỗi lần. Nhãn canonical
`positives.label_id` trong manifest chỉ dùng để chấm điểm, không đưa vào model.
Đây là tập validation sau lọc của fine-tune, không phải toàn bộ train.

Lấy top 10 điều luật duy nhất theo score một lần, sau đó tính F2 từng câu rồi
lấy trung bình bằng metric hiện có cho K=1..10. Mỗi stage chọn một K cố định
cho mọi câu; hòa điểm chọn K nhỏ hơn. Dense và reranker chọn K riêng.
Thiếu 10 điều luật duy nhất thì báo lỗi.

## Artifact

| Hướng | Dùng lại | Tính lại |
| --- | --- | --- |
| official_baseline | artifacts/official_baseline/law_id.npy và law_embedding.npy, Visualized_m3.pth | Query embeddings |
| img_to_txt | runs/img_to_txt/img_to_txt_index.npz và mô tả corpus | Query embeddings, reranking |
| structured_reranker | runs/structured_reranker/structured_index.npz, Visualized_m3.pth | Query embeddings, reranking |
| finetune_visual_bge | runs/finetune_visual_bge/best.pt, manifest candidates, Visualized_m3.pth | Corpus embeddings một lần, query embeddings |

Không train, không rebuild index. Ngoài baseline, structured corpus phải khớp
SHA256 trong manifest. Image-to-text kiểm tra fingerprint index với corpus,
mô tả corpus, BAAI/bge-m3, chunk 512, overlap 1. Structured và baseline index
không có fingerprint nguồn: người chạy cần đảm bảo artifact khớp model/corpus.
Checkpoint phải được train với đúng manifest/split; tiện ích không xác minh
tự động lịch sử dữ liệu training của checkpoint.

Reranker dùng BAAI/bge-reranker-v2-m3, batch 4, max length 1024;
shortlist 200 chunks, 50 articles, tối đa 3 chunks/article. Image-to-text dùng
BAAI/bge-m3, batch 8, max length 512. Giải phóng dense model trước reranker.
Baseline dùng top K điều luật duy nhất theo score, khác chính sách top 5 vector
của baseline cũ, nên F2 tại K=5 không nhất thiết trùng kết quả cũ.

## Config

- `--approach`: bắt buộc, một trong bốn tên ở bảng.
- `--device`: mặc định cuda, cpu khi không thể dùng GPU.
- `--manifest`: mặc định data/finetune_visual_bge/manifest.json.
- `--corpus`: mặc định data/structured_corpus/structured_corpus.jsonl.
- `--images-dir`: mặc định data/train data/train_images.
- `--checkpoint`: mặc định runs/finetune_visual_bge/best.pt, chỉ dùng fine-tune.
- `--validation-descriptions`: bắt buộc cho image-to-text, schema_version "1.0"
  với object descriptions ánh xạ image_id sang mô tả theo loader hiện có.
  Tạo mô tả chỉ từ ảnh, không dùng nhãn. Thiếu entry ảnh thì dùng câu hỏi đơn
  thuần theo pipeline gốc, giữ câu trong validation. File mô tả public test
  không thay thế file train/validation này; không tự sinh mô tả.

Chỉ ghi báo cáo tuning nội bộ runs/find_optimal_k/{approach}_validation_k.json:
F2 cho mười K, best_k/best_f2 mỗi stage, validation IDs, hash manifest và config.
Chạy lại sẽ thay báo cáo cùng hướng. Không xuất hoặc ghi đè kết quả public test,
không tự áp dụng K vào pipeline cũ. Validation đã dùng chọn checkpoint fine-tune;
điểm tuning không phải đánh giá độc lập. Chốt K rồi đánh giá public test riêng.
