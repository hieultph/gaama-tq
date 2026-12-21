# Các hướng đã xét và vì sao bỏ (16 đến 17/12/2026)

Ghi lại để phiên mới không đề xuất lại những hướng Andrew đã loại.

## Bối cảnh chung

- Andrew muốn bài Q1 về Agentic AI (LLM, NLP), nộp ESWA hoặc EAAI năm 2027.
- Đã có bản tổng hợp 33 bài Agentic AI 2025 đến 2026 trên hai tạp chí (xem `reference/agentic-ai-eswa-eaai-tong-hop.md`).
- Đã học cách viết bài Q1 từ các bài thầy Huỳnh Thế Thiện đứng tên đầu (xem `reference/hoc-viet-q1-thay-thien.md`).

## Trình tự quyết định

| Hướng | Nội dung | Kết quả | Lý do |
|---|---|---|---|
| A | Điều phối đa tác tử theo ngân sách trên mô hình mở nhỏ | Bỏ | Dạng chung đã đông: MeterRouter, DAAO, AgentBalance, lập lịch GPU |
| A' | Điều phối theo chi phí GPU nội bộ thật | Bỏ cùng D | Gắn với dữ liệu nội bộ |
| B | Quy trách nhiệm lỗi rồi tự sửa trong hệ đa tác tử | Bỏ | Đã đông: Who&When, AgentDebugX, Repair or Resample?, AgentTracer |
| D (+A') | Tác tử LLM cho kế hoạch và log bay UAV, kiểm tra an toàn bằng luật | Bỏ | Andrew không được dùng dữ liệu bay của công ty |
| D' | Chẩn đoán sau chuyến bay từ log PX4 công khai | Bỏ | Không được Andrew chọn khi chuyển sang tiêu chí "chạy được trên Colab, so được với SOTA" |
| E' | Tác tử tìm kiếm xuyên ngôn ngữ cho tiếng Việt | Bỏ | Andrew: chỉ thêm tiếng Việt thì không đủ hay |
| F (GAAMA-Q) | GAAMA + trọng số học theo câu hỏi + truy xuất theo thời gian + cổng từ chối | Sửa | HAGE (2605.09942) đã học trọng số bằng RL nên ý chính không còn mới |
| **GAAMA-TQ** | GAAMA + C1 (ngữ cảnh theo câu hỏi) + C2 (hiệu lực thời gian, gộp mâu thuẫn) | **Chốt 17/12/2026** | Đúng hướng tác giả GAAMA tự nêu là việc tương lai; chạy được trên Colab; có bộ LongMemEval mà GAAMA chưa chạy |

## Tiêu chí Andrew đặt ra (theo lời Andrew)

- Khả thi trên Google Colab.
- Có đóng góp thật, so được với SOTA.
- Thích kiểu "lấy bài SOTA có sẵn, thay đổi hoặc kết hợp kiến trúc, rồi so với bài gốc".

## Mốc so sánh từ bài của thầy Thiện

Andrew hỏi bài Q1 của thầy mới và lớn tới đâu. Kết luận khi đọc 4 bài thầy đứng đầu có bản đầy đủ và tóm tắt vài bài thư ngắn:

- **CosPoint (JSTARS 2025):** lấy SPT, thay attention bằng cosine, đổi bộ giải mã sang cross-attention. mIoU: DALES 78,9 lên 80,2 (+1,3); S3DIS +0,1; KITTI-360 62,1 lên 63,4 (+1,3). Tham số 210K xuống 206K, suy luận 1,31 s xuống 1,02 s.
- **HBSeNet (JSTARS 2024):** ghép hai nhánh kiểu BiSeNet với atrous conv, thắng "small margin" trên 3 bộ, tự nhận yếu ở vật nhỏ.
- **LDSeCom (ICT Express):** mạng phân đoạn thua DeepLabV3+ và SegFormer về độ chính xác nhưng nhỏ hơn 24 lần.
- **Thư WCL (CMNet, SRNet, SpecDiff):** đưa Conv + Mamba, attention, latent diffusion vào bài toán phổ tần; nhấn mạnh mô hình nhỏ.
- **Vì sao vẫn Q1:** ngách ít người, luôn thắng ở một trục (độ chính xác hoặc độ nhẹ), nhiều bộ dữ liệu, ablation từng khối, tên mô hình rõ, đồng tác giả mạnh. Thư ngắn WCL/CL là Q1.
- **Bài học cho GAAMA-TQ:** cùng khuôn "CosPoint so với SPT". Nhắm +1 đến 2 điểm trên LoCoMo kèm giảm token, 2 đến 3 benchmark, ablation từng thành phần. Khác biệt: ESWA/EAAI là bài dài, reviewer mảng LLM khắt khe về baseline, nên phải so cả HAGE và các bài mới.
