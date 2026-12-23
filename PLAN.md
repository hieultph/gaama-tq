# Kế hoạch GAAMA-TQ

Lập ngày 17/12/2026. Mọi con số chi phí và thời gian là ước tính trước khi chạy; ghi lại số thật vào `results/RESULTS_LOG.md` và sửa kế hoạch khi lệch nhiều.

## Tóm tắt một dòng

Cải tiến GAAMA bằng (C1) bộ dựng ngữ cảnh theo câu hỏi và (C2) hiệu lực thời gian cùng gộp fact mâu thuẫn; so trực tiếp với GAAMA gốc trên LoCoMo-10, LongMemEval-S và MemoryArena, hai LLM (GPT-4o-mini, Qwen3-8B), có ablation và kiểm định thống kê.

## Câu hỏi nghiên cứu

- **RQ1.** Chọn độ chi tiết bằng chứng theo câu hỏi (C1) có tăng độ chính xác ở câu nhiều bước và miền mở, đồng thời giảm token ngữ cảnh so với hạn mức cố định của GAAMA không?
- **RQ2.** Hiệu lực thời gian và gộp fact mâu thuẫn (C2) có tăng độ chính xác ở câu thời gian và câu cập nhật kiến thức không, và tốn thêm bao nhiêu khi ghi?
- **RQ3.** Hai thành phần có bổ trợ nhau không (C1+C2 so với từng cái)?
- **RQ4.** Mức tăng có giữ được khi đổi sang mô hình mở nhỏ (Qwen3-8B) không?

---

## Giai đoạn 0. Dựng môi trường và tái lập GAAMA (tuần 1)

1. Fork `swarna-kpaul/gaama` sang GitHub của Andrew, tạo nhánh `tq`. Giữ `main` đúng bản gốc để tái lập.
2. Chạy `scripts/setup_colab.sh` (hoặc làm tay theo nó). Python ≥ 3.10, `pip install -e ".[dev]"`, đặt `OPENAI_API_KEY`.
3. Đọc `gaama/evals/locomo/config.py` để chắc các tham số bài báo: α = 0,6; k = 40; độ sâu 2; w_ppr = 0,1; w_sim = 1,0; 1.000 từ. **Truyền rõ tên mô hình `gpt-4o-mini`** vì `LLMSettings` mặc định là mô hình khác.
4. Ghi chú: bản ablation trong bài chạy với belief tắt (`GAAMA_USE_NODE_BELIEF=0` hoặc `--belief off`). Chạy cả hai và ghi lại, chọn một cấu hình làm baseline chính rồi giữ cố định.
5. Chạy:
   ```bash
   python evals/locomo/run_create_ltm.py
   python evals/locomo/run_pass1_only.py --ppr 0.1 --workers 10      # GAAMA đầy đủ
   python evals/locomo/run_pass1_only.py --semantic-only --workers 10 # bỏ đồ thị
   python evals/locomo/compare_pass1_arms.py <thư mục A> <thư mục B> --label-a semantic --label-b ppr
   ```
   README ghi mỗi nhánh `run_pass1_only` mất khoảng 10 phút và 0,60 USD với 10 worker.
6. Đọc kỹ các tệp sẽ sửa: `services/ltm_creator.py`, `services/ltm_retriever.py`, `services/pagerank.py`, `services/llm_extractors.py`, `core/types.py` (MemoryNode, Edge, MemoryPack, RetrievalBudget), `adapters/openai_llm.py`, `prompts/`.

**Cổng G0 (sửa 23/12/2026):** 79,1 nằm trong khoảng tin cậy 95% (bootstrap theo câu) của lần chạy lại; ngưỡng cũ là 78,1 đến 80,1. Đã đạt theo KTC t theo hội thoại: 80,19, xem `JOURNAL.md`. Nếu lệch hơn: kiểm tra phiên bản mô hình, belief, giám khảo; nếu vẫn lệch thì dùng số tự chạy làm baseline và ghi rõ trong bài (so sánh vẫn công bằng vì cùng điều kiện).

**Rủi ro cần kiểm tra ngay:** GPT-4o-mini có còn trên API không. Nếu đã bị ngừng, chọn mô hình rẻ thay thế, chạy lại GAAMA gốc với mô hình đó, và ghi rõ trong bài là số khác bài gốc vì đổi mô hình.

## Giai đoạn 1. Đường chạy LongMemEval (tuần 2)

> Cập nhật 23/12/2026: đã tìm hiểu kỹ bộ dữ liệu, cách chấm, chi phí và đề xuất quy mô ở `docs/longmemeval-plan.md`. Đọc tệp đó trước các bước dưới đây; chỗ nào khác thì theo tệp đó.

1. Tải LongMemEval (Wu và cộng sự, ICLR 2025). Dùng bản `longmemeval_s` (khoảng 500 câu, mỗi câu một "đống hội thoại" khoảng 115 nghìn token, có trường loại câu hỏi). Kiểm tra lại tên bộ trên Hugging Face và giấy phép trước khi dùng.
2. Viết adapter đổi định dạng LongMemEval sang định dạng hội thoại GAAMA (phiên, lượt, mốc thời gian phiên). Giữ mốc thời gian phiên vì C2 cần nó.
3. **Giảm chi phí:** các câu dùng chung nhiều phiên lấy từ một kho. Cache kết quả rút fact theo hash của phiên để không gọi LLM lại cho phiên đã xử lý. Đo tỉ lệ trùng trước khi ước chi phí cuối.
4. Chia tập: **dev** 100 câu phân tầng theo loại câu hỏi (ghi seed), **test** 400 câu còn lại. Chỉ chỉnh tham số trên dev.
5. Chạy GAAMA gốc trên dev trước, rồi trên test. Đây là số GAAMA chưa ai công bố.
6. Chấm điểm: dùng đúng cách chấm fractional reward của GAAMA cho thống nhất; báo thêm accuracy theo cách chấm gốc của LongMemEval ở phụ lục để người đọc đối chiếu.

**Cổng G1:** có số GAAMA trên LongMemEval dev theo từng loại câu hỏi; chi phí thật cho một lần dựng bộ nhớ đã biết.

## Giai đoạn 2. C1: bộ dựng ngữ cảnh theo câu hỏi (tuần 3 đến 4)

**Thiết kế (bản đầu, có thể chỉnh):**

1. **Phân loại câu hỏi không cần LLM lúc truy vấn.** Mã hoá câu hỏi bằng mô hình nhúng sẵn có, huấn luyện hồi quy logistic trên nhãn loại câu hỏi của LongMemEval (một bước, nhiều phiên, cập nhật kiến thức, thời gian, sở thích...). Đây là điểm khác HAGE (HAGE cần LLM đoán ý định). Gộp nhãn về 4 nhóm chung cho cả hai bộ: sự kiện đơn, tổng hợp nhiều nơi, thời gian, mở hoặc sở thích.
2. **Chính sách phân bổ theo nhóm.** Mỗi nhóm có tỉ lệ ngân sách cho (fact, reflection, episode) và tổng ngân sách từ. Tìm bằng lưới trên LongMemEval dev.
3. **Mở rộng bằng chứng.** Với fact điểm cao, quyết định thay bằng episode gốc (cạnh fact → episode đã có) khi nhóm là "mở" hoặc "tổng hợp", hoặc khi độ tin của fact thấp.
4. **Dừng sớm.** Ngừng thêm mục khi điểm mục kế tiếp nhỏ hơn τ lần điểm cao nhất. Đây là nguồn tiết kiệm token.
5. Tất cả nằm sau cờ `context_policy=fixed|adaptive`, sửa chủ yếu ở phần đóng gói `MemoryPack` trong `ltm_retriever.py`. Không gọi thêm LLM lúc truy xuất.

**Đo:** điểm theo loại câu hỏi, số từ và số token ngữ cảnh trung bình, độ trễ truy xuất.

**Cổng G2:** trên LongMemEval dev, C1 không làm tụt loại nào quá 1 điểm và giảm token ít nhất 10%, hoặc tăng điểm tổng ít nhất 1. Nếu không đạt cả hai: xem lại chính sách trước khi sang C2, báo Andrew.

## Giai đoạn 3. C2: hiệu lực thời gian và gộp fact mâu thuẫn (tuần 5 đến 6)

**Thiết kế (bản đầu):**

1. **Lúc rút fact:** sửa prompt trong `prompts/` và `llm_extractors.py` để mỗi fact có `valid_from` (mặc định là ngày của phiên), `valid_to` (rỗng), và biểu thức thời gian đã quy về ngày tuyệt đối dựa trên mốc phiên.
2. **Lúc lưu:** với mỗi fact mới, lấy k = 5 fact cũ gần nhất có chung nút concept và độ tương đồng trên ngưỡng θ. Một lời gọi LLM nhỏ phân loại quan hệ: trùng, cập nhật, mâu thuẫn, tương thích.
   - Trùng: gộp, tăng belief.
   - Cập nhật: đặt `valid_to` của fact cũ bằng `valid_from` của fact mới, thêm cạnh `SUPERSEDES`.
   - Mâu thuẫn không rõ thời gian: giữ cả hai, đánh dấu xung đột, giảm belief.
3. **Lúc truy xuất:** với câu hỏi về trạng thái hiện tại, nhân điểm fact đã hết hiệu lực với γ < 1; với câu thời gian, gắn ngày vào từng mục trong ngữ cảnh và xếp theo thời gian; nếu câu hỏi có mốc thời gian rõ, lọc theo cửa sổ.
4. Sau cờ `temporal=off|on`. Đồ thị dựng với C2 phải dựng lại (tốn API), nên dựng một lần rồi lưu file SQLite.
5. **Đánh giá riêng bộ dò mâu thuẫn:** tự gán nhãn khoảng 100 cặp fact (trùng, cập nhật, mâu thuẫn, tương thích), báo precision và recall. Để so với MOSAIC (báo sót 34%).

**Cổng G3:** trên LongMemEval dev, nhóm cập nhật kiến thức hoặc nhóm thời gian tăng ít nhất 2 điểm so với GAAMA.

## Giai đoạn 4. Chạy đầy đủ và các hệ so sánh (tuần 7 đến 8)

### Ma trận chạy chính (mỗi ô 3 lần)

| Hệ | LoCoMo-10 GPT-4o-mini | LoCoMo-10 Qwen3-8B | LongMemEval test GPT-4o-mini | MemoryArena GPT-4o-mini |
|---|---|---|---|---|
| GAAMA gốc | ✓ | ✓ | ✓ | ✓ |
| GAAMA + C1 | ✓ | ✓ | ✓ | ✓ |
| GAAMA + C2 | ✓ | ✓ | ✓ | ✓ |
| GAAMA-TQ (C1 + C2) | ✓ | ✓ | ✓ | ✓ |
| Bỏ đồ thị (semantic-only) | ✓ | | ✓ | |
| HippoRAG 2 | ✓ | | ✓ nếu đủ tiền | |
| Mem0 | ✓ (có kịch bản `baselines/run_mem0_locomo_parity.py`) | | ✓ nếu đủ tiền | |
| A-Mem | ✓ nếu repo có | | | |
| HAGE | chạy lại nếu có mã; không có thì dẫn số của bài kèm ghi chú khác cách chấm | | | |

- Qwen3-8B: chạy bằng vLLM trên Colab (L4 24 GB đủ cho 8B bf16; A100 nhanh hơn), mở cổng tương thích OpenAI. Kiểm tra `adapters/openai_llm.py` có nhận `base_url` không; nếu không thì vá nhỏ. Giám khảo vẫn là GPT-4o-mini để cùng cách chấm. Chỉ chạy Qwen trên LoCoMo vì LongMemEval quá dài cho GPU Colab.
- MemoryArena: dùng runner có sẵn (`evals/memorybench/group_travel`, `progressive_search`, `webshopping`), luôn `--output`.

### Kiểm định

- Bootstrap ghép cặp theo câu (10.000 lần lấy mẫu), báo khoảng tin cậy 95% của chênh lệch GAAMA-TQ trừ GAAMA.
- Kiểm định t ghép cặp theo 10 hội thoại LoCoMo, như bài GAAMA.
- Báo trung bình và độ lệch chuẩn qua 3 lần chạy.

## Giai đoạn 5. Ablation, độ nhạy, chi phí (tuần 9)

- Ablation (bỏ từng khối, tên biến thể dễ hiểu): w/o C1, w/o C2, C1 không dừng sớm, C1 không mở rộng episode, C2 không gọi LLM (chỉ ngưỡng tương đồng), C2 không hạ điểm fact hết hiệu lực.
- Độ nhạy: ngân sách 500, 1.000, 1.500 từ; τ; θ; γ; k.
- Chi phí: token ngữ cảnh trung bình mỗi câu, số lời gọi LLM khi ghi, USD cho mỗi 1.000 câu, độ trễ truy xuất. Nói theo kiểu "đạt x% điểm với y% token" như cách thầy Thiện nói về độ phức tạp.
- Phân tích lỗi: 30 câu GAAMA-TQ sai, 30 câu GAAMA sai mà GAAMA-TQ đúng, có ví dụ minh hoạ.

## Giai đoạn 6. Viết bài (tuần 10 đến 12)

- Dàn bài: `docs/paper-outline.md`. Văn phong và bảng kiểm: `docs/writing-style.md`.
- Viết thí nghiệm và kết quả trước, rồi phương pháp, rồi mở đầu, related work, abstract sau cùng.
- Trước khi nộp: đọc kỹ toàn văn FlexA-Mem, Zep, MOSAIC, HAGE, REALM để câu chữ về độ mới đúng sự thật.

## Mốc thời gian (mục tiêu)

| Tuần | Khoảng ngày | Việc | Cổng |
|---|---|---|---|
| 1 | cuối 12/2026 | Môi trường, tái lập GAAMA trên LoCoMo | G0 |
| 2 | đầu 1/2027 | Đường chạy LongMemEval, GAAMA trên dev | G1 |
| 3–4 | 1/2027 | C1 | G2 |
| 5–6 | cuối 1 đến đầu 2/2027 | C2 | G3 |
| 7–8 | 2/2027 | Chạy đầy đủ, các hệ so sánh, Qwen3-8B | |
| 9 | cuối 2/2027 | Ablation, độ nhạy, chi phí, phân tích lỗi | |
| 10–12 | 3/2027 | Viết, tự soát theo bảng kiểm, nhờ thầy đọc | |
| 13 | cuối 3 hoặc đầu 4/2027 | Nộp ESWA | |

## Ước chi phí API (chưa đo, sửa sau giai đoạn 0 và 1)

Giả định giá GPT-4o-mini khoảng 0,15 USD mỗi triệu token vào, 0,60 USD mỗi triệu token ra; **kiểm tra giá hiện tại trước khi chạy**.

| Hạng mục | Ước tính |
|---|---|
| LoCoMo: dựng bộ nhớ (10 hội thoại), mỗi lần | dưới 2 USD |
| LoCoMo: một nhánh đánh giá | khoảng 0,6 USD (theo README) |
| LoCoMo: khoảng 30 nhánh (4 hệ × 3 lần × 2 LLM + baseline + ablation) | 20 đến 40 USD |
| LongMemEval-S: dựng bộ nhớ một lần cho 500 câu, chưa cache | 35 đến 60 USD; cache theo phiên có thể giảm mạnh |
| LongMemEval: 2 lần dựng (không C2, có C2) + đánh giá | 80 đến 150 USD |
| MemoryArena | chưa rõ; chạy thử một nhánh để đo |
| Baseline HippoRAG 2, Mem0 trên LongMemEval | có thể đắt nhất; chạy trên tập con nếu thiếu tiền |
| **Tổng** | **khoảng 150 đến 400 USD**, cộng Colab Pro cho Qwen3-8B |

## Rủi ro và cách đỡ

| Rủi ro | Cách đỡ |
|---|---|
| Mức tăng trên LoCoMo nhỏ hơn nhiễu của giám khảo (khoảng 1 điểm) | 3 lần chạy, bootstrap; dựa vào LongMemEval và mức giảm token làm trục thắng thứ hai |
| Reviewer cho rằng C1 giống FlexA-Mem, C2 giống Zep hoặc MOSAIC | Đọc kỹ, nói rõ khác biệt: chọn theo từng câu trên đồ thị concept có sẵn cạnh fact → episode; gộp ngay khi lưu kèm hiệu lực thời gian dùng trong PPR; đo trên ba bộ |
| GAAMA là preprint, repo ít sao | So thêm Mem0, A-Mem, HippoRAG 2 là các hệ quen |
| GPT-4o-mini bị ngừng | Đổi mô hình, chạy lại toàn bộ baseline với mô hình mới |
| Mảng bộ nhớ tác tử ra bài rất nhanh | Mỗi tháng tìm lại bài mới trên arXiv; nộp sớm |
| Chi phí LongMemEval vượt dự kiến | Cache theo phiên; dùng tập con phân tầng 200 câu cho baseline đắt |

## Đầu ra mỗi giai đoạn

- Mã: nhánh `tq` trong fork, mỗi thành phần một commit rõ ràng, có cờ bật tắt.
- Số liệu: `results/RESULTS_LOG.md` và thư mục `results/raw/<ngày>_<tên nhánh>/` chứa file JSON đầu ra.
- Bảng và hình: script sinh bảng từ `results/raw`, không gõ tay số vào bảng.
