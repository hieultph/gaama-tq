# Đối thủ và công trình liên quan

Mã arXiv ghi theo những gì đã đọc ngày 17/12/2026, phần lớn chỉ đọc tóm tắt hoặc phần kết quả. **Đọc toàn văn trước khi viết Related Work** và kiểm tra lại từng con số.

## Phải so trực tiếp hoặc phải nói rõ khác biệt

| Bài | Mã | Làm gì | Khác GAAMA-TQ ở đâu |
|---|---|---|---|
| HAGE | arXiv 2605.09942 | Học đặc trưng cạnh và bộ định tuyến truy vấn bằng RL; cần LLM đoán ý định. LoCoMo J 0,739 (GPT-4o-mini), 0,548 (Qwen2.5-3B). Không so GAAMA | Ý "trọng số học theo câu hỏi" của họ; GAAMA-TQ không dùng RL, không gọi LLM lúc truy vấn, nhắm độ chi tiết bằng chứng và thời gian |
| MemORAI | arXiv 2605.01386 (ACL Findings 2026) | PageRank trọng số động theo độ khớp câu hỏi, công thức tính tại chỗ. LoCoMo-10 60,22% (giám khảo GPT-4o) | Không học, không xử lý thời gian, không so GAAMA |
| FlexA-Mem | arXiv 2610.33274 | Đổi độ chi tiết theo ngân sách bằng luật cố định theo loại tác vụ | Gần C1 nhất. Khác: chọn theo từng câu trên đồ thị có cạnh fact → episode sẵn, có dừng sớm |
| TriMem | arXiv 2605.19952 | Giữ đoạn hội thoại gốc, fact và hồ sơ; chạy Qwen3-8B | Gần C1. Không chọn theo câu hỏi |
| Zep / Graphiti | arXiv 2501.13956 | Đồ thị tri thức thời gian, cạnh có cửa sổ hiệu lực, vô hiệu hoá fact cũ | Gần C2 nhất. Khác: áp vào đồ thị concept của GAAMA, hiệu lực tác động lên PPR, đo trên LoCoMo + LongMemEval + MemoryArena cùng cách chấm |
| MOSAIC | arXiv 2607.16211 | Dò mâu thuẫn lúc lưu; sót 34% | Gần C2. Báo precision/recall bộ dò của mình để so |
| REALM | arXiv 2609.16053 | Điều chỉnh trọng số cạnh sau mỗi câu hỏi, +2 điểm | Hướng khác (học sau truy vấn), dùng làm mốc mức tăng hợp lý |
| Supersede | arXiv 2606.27472 | Chỉ ra bộ nhớ giới hạn làm tụt câu cập nhật kiến thức | Dùng làm động lực cho C2 |
| MRAgent | arXiv 2606.06036 | LLM tự đi trên đồ thị bộ nhớ; J 84,21 (Gemini) | Đắt hơn nhiều; nhắc như hướng dùng LLM lúc truy xuất |
| Memory-R1 | arXiv 2508.19828 | RL học thao tác ADD/UPDATE/DELETE bộ nhớ | Gần C2 về gộp, nhưng dùng RL |
| HippoRAG 2 | | RAG đồ thị, PPR | Baseline chính, có trong bảng GAAMA |
| Mem0 | | Bộ nhớ trích fact, cập nhật | Baseline quen, có kịch bản trong repo GAAMA |
| A-Mem | NeurIPS 2025 | Bộ nhớ kiểu Zettelkasten | Baseline quen |

## Bộ dữ liệu

- **LoCoMo** (Maharana và cộng sự, 2024): 10 hội thoại dài, câu hỏi chia một bước, nhiều bước, thời gian, miền mở, đối kháng.
- **LongMemEval** (Wu và cộng sự, ICLR 2025): khoảng 500 câu, các loại một phiên, nhiều phiên, cập nhật kiến thức, suy luận thời gian, từ chối. Bản S khoảng 115 nghìn token mỗi câu.
- **MemoryArena**: bộ GAAMA dùng; runner có trong `evals/memorybench/`.

## Nhóm Related Work gợi ý (nhóm gần nhất để cuối, theo cách thầy Thiện)

1. Bộ nhớ dài hạn cho tác tử LLM (MemGPT, Mem0, A-Mem, Memory-R1).
2. RAG và bộ nhớ dạng đồ thị (HippoRAG 2, GAAMA, MemORAI, HAGE, MRAgent).
3. Xử lý thời gian và tri thức thay đổi trong bộ nhớ (Zep, MOSAIC, REALM, Supersede).
4. Chọn ngữ cảnh thích ứng (FlexA-Mem, TriMem) → kết bằng câu "motivating the need for ... such as the proposed GAAMA-TQ".

## Các bài trên ESWA/EAAI nên trích để hợp tạp chí

Xem mục 1.3 và 1.4 trong `reference/agentic-ai-eswa-eaai-tong-hop.md` (bộ nhớ, công cụ, RAG có tác tử). Trích vài bài cùng tạp chí là cách thường gặp để biên tập viên thấy bài hợp phạm vi.
