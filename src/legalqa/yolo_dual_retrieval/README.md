# YOLO và truy hồi ảnh, văn bản

Pipeline dùng structured corpus và ảnh trong `data/law_db/images.fld`. Mỗi lần chạy xây hai index trong bộ nhớ và dùng các model đã huấn luyện sẵn.

Khi torchvision thiếu kernel NMS cho CUDA, bước loại bounding box trùng của YOLO dùng TorchNMS của Ultralytics trên GPU. Log ghi một dòng khi fallback được dùng lần đầu.

- **Văn bản.** Serialize đoạn văn, bảng và caption gốc theo điều. Giữ tiêu đề tài liệu và điều trong mỗi chunk, tối đa 96 token cho phần tiêu đề. Cửa sổ thân văn bản chồng lấn 32 token trong ngân sách 512 token. BGE-M3 embed chuỗi câu hỏi và từng chunk bằng CLS chuẩn hóa.
- **Ảnh.** Duyệt block figure, kể cả ảnh trong ô bảng. Giữ liên kết từ tên ảnh tới tất cả cặp ID điều sở hữu ảnh. YOLO11s phát hiện biển ở kích thước inference 640. DINOv2 ViT-B/14 embed từng crop của ảnh truy vấn bằng CLS chuẩn hóa. Index corpus chứa ảnh nguyên và thêm các crop khi một ảnh có nhiều detection. Tên lớp YOLO không tham gia xếp hạng.
- **Xếp hạng.** Lấy cosine lớn nhất của mỗi điều trong từng nhánh. Nhánh ảnh lấy max qua mọi crop và ảnh ứng viên. Weighted RRF cộng `1/(60 + rank_text)` và `weight/(60 + rank_image)` khi điều xuất hiện ở mỗi nhánh. Khi không có detection, chỉ dùng điểm văn bản.
- **Mở rộng truy vấn.** Tra tên lớp YOLO trong `class_names_vi.json`. Giữ câu hỏi gốc và thêm một truy vấn cho mỗi tên biển tiếng Việt khác nhau. Với mỗi điều, điểm nhánh text là RRF của câu hỏi gốc cộng đóng góp lớn nhất từ các truy vấn bổ sung. Mỗi đóng góp bằng `sign_text_weight × confidence / (60 + rank)`. Tên trùng dùng confidence cao nhất. Nếu không có tên khớp, dùng câu hỏi gốc.
- **Validation.** Dùng split trong manifest fine-tune để chọn K trong `1..10` và trọng số ảnh trong `0, 0.25, 0.5, 1, 2` theo macro F2. Hòa điểm ưu tiên K nhỏ rồi trọng số ảnh nhỏ. Log so câu hỏi gốc với câu hỏi có tên biển trên cùng K, cho cả nhánh text và cấu hình kết hợp ảnh với cùng trọng số ảnh.
- **Public test.** Giữ cấu hình chọn từ validation và xuất top K điều. Dùng evaluator chung để tính F2 trên prediction và Recall@1/5/10 trên ranking trước cắt K. Hai artifact mang tiền tố `yolo_dual_retrieval` trong `outputs/predictions` và `outputs/metrics`.

| Tham số | Mặc định | Tác dụng |
| --- | --- | --- |
| `--device` | `cuda` | Thiết bị của ba model và phép tính cosine. Hỗ trợ `cpu`. |
| `--weights` | `best.pt` từ Hugging Face | Có thể chỉ định file YOLO checkpoint cục bộ. |
| `--batch-size` | 8 | Số input mỗi batch embedding. |
| `--conf` | 0.25 | Ngưỡng confidence YOLO. |
| `--padding` | 0.08 | Phần mở rộng ở mỗi cạnh crop theo chiều tương ứng của bounding box. |
| `--depth` | 50 | Số điều tối đa giữ mỗi nhánh trước fusion. Tối thiểu 10. |
| `--manifest` | `data/finetune_visual_bge/manifest.json` | Manifest chứa split validation và nhãn. |
