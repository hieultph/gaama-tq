# Abstract nháp (17/12/2026)

> Các con số trong abstract là MỤC TIÊU, chưa chạy. Khi có kết quả thật, thay bằng số thật hoặc xoá câu đó.

## Tiếng Việt (bản Andrew đã xem)

Bộ nhớ dài hạn dạng đồ thị giúp tác tử LLM trả lời câu hỏi trên hội thoại kéo dài nhiều phiên. Tuy vậy, các hệ hiện nay, tiêu biểu là GAAMA, gói ngữ cảnh theo một hạn mức cố định cho mọi câu hỏi, và coi mọi sự kiện đã lưu là vẫn còn đúng. Vì thế hệ trả lời kém ở câu hỏi về thời gian và ở thông tin đã thay đổi, lại tốn token cho phần ngữ cảnh không cần. Bài này đề xuất GAAMA-TQ, mở rộng GAAMA bằng hai thành phần. Thành phần thứ nhất là bộ dựng ngữ cảnh theo câu hỏi: nó tự chọn tỉ lệ giữa sự kiện rút gọn và đoạn hội thoại gốc tùy loại câu hỏi, thay cho hạn mức cố định. Thành phần thứ hai là cơ chế hiệu lực thời gian: mỗi sự kiện được gắn mốc bắt đầu và kết thúc, và khi lưu, sự kiện mâu thuẫn được phát hiện rồi gộp lại thay vì giữ song song. Bài thử trên LoCoMo, LongMemEval và MemoryArena, với GPT-4o-mini và mô hình mở Qwen3-8B, so trực tiếp với GAAMA gốc, HippoRAG 2, HAGE và Mem0, dùng cùng LLM và cùng giám khảo. [Dự kiến] GAAMA-TQ tăng 1,5 đến 2,5 điểm tổng trên LoCoMo, tăng rõ nhất ở câu hỏi thời gian, và giảm 20 đến 30% token ngữ cảnh. Thí nghiệm bỏ từng thành phần sẽ cho thấy mỗi phần đóng góp bao nhiêu.

## English draft (theo khuôn 7 bước trong `writing-style.md`)

Long-term memory is essential for large language model (LLM) agents that interact with users over many sessions, and graph-based memories have recently achieved strong results on conversational memory benchmarks. However, state-of-the-art systems such as GAAMA pack retrieved evidence under a fixed, question-agnostic budget and treat every stored fact as permanently valid, which wastes context on irrelevant detail and fails on questions about time and changing information. To address these issues, we introduce GAAMA-TQ, a temporally grounded and query-adaptive extension of GAAMA. First, a query-adaptive context builder (QACB) predicts the question type from its embedding, without an extra LLM call, and allocates the evidence budget between compact facts and their source episodes accordingly, with early stopping when evidence scores saturate. Second, a temporal validity and consolidation module (TVC) attaches validity intervals to facts, detects duplicate, updated, and contradictory facts at write time, and links superseded facts so that personalized PageRank down-weights outdated evidence. Experiments on LoCoMo, LongMemEval, and MemoryArena with GPT-4o-mini and Qwen3-8B show that GAAMA-TQ [RESULT PLACEHOLDER: overall gain vs. GAAMA on LoCoMo, gain on LongMemEval knowledge-update and temporal questions, reduction in context tokens]. Ablation studies confirm the contribution of each component.

(Khoảng 200 từ. Tên khối QACB, TVC là gợi ý theo cách thầy Thiện đặt tên khối; đổi nếu muốn.)

## Tiêu đề gợi ý

- GAAMA-TQ: Query-Adaptive Evidence Packing and Temporal Validity for Graph-Based Long-Term Memory in LLM Agents
- Temporally Grounded, Query-Adaptive Graph Memory for Long-Horizon Conversational Agents
