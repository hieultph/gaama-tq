# LongMemEval: tìm hiểu trước khi làm (23/12/2026)

Tài liệu này gom những gì đã kiểm trước khi viết runner LongMemEval (Giai đoạn 1 trong `PLAN.md`). Mục đích là không tốn tiền và thời gian vào một cấu hình chạy sai. Mọi chi phí và thời gian ở đây đều là **ước tính**, kèm cách tính, chưa chạy. Số đo thật sẽ ghi vào `results/RESULTS_LOG.md` và `JOURNAL.md`.

## 1. Bộ dữ liệu

Nguồn: README và `src/evaluation/evaluate_qa.py` của https://github.com/xiaowu0162/LongMemEval, thẻ dữ liệu https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned, và bài gốc Wu et al., ICLR 2025 (arXiv 2410.10813).

- **Giấy phép:** MIT (cả repo và bộ dữ liệu).
- **Bản nên dùng:** `xiaowu0162/longmemeval-cleaned`, phát hành tháng 9/2025. Theo thẻ dữ liệu, bản này thay cho bản gốc và bỏ những phiên nhiễu làm sai đáp án. Trong bài phải ghi rõ là dùng bản cleaned, vì các bài cũ chạy bản gốc.
- **Các biến thể.** Mỗi biến thể có 500 câu, mỗi câu kèm một lịch sử hội thoại riêng (haystack):

| Tệp | Kích thước | Lịch sử mỗi câu |
|---|---|---|
| `longmemeval_oracle.json` | 15,4 MB | chỉ các phiên chứa bằng chứng |
| `longmemeval_s_cleaned.json` | 277 MB | khoảng 115 nghìn token, khoảng 40 phiên (README) |
| `longmemeval_m_cleaned.json` | 2,74 GB | khoảng 500 phiên |

- **Loại câu hỏi** (số câu theo bài LongMemEval; nhiều bài 2026 lặp lại đúng các số này): single-session-user 70, single-session-assistant 56, single-session-preference 30, multi-session 133, knowledge-update 78, temporal-reasoning 133, tổng 500. Ngoài ra có 30 câu từ chối (abstention), nhận ra bằng `question_id` có đuôi `_abs`. Các câu này nằm rải trong các loại trên. Một số bài bỏ chúng và chỉ báo 470 câu.
- **Trường dữ liệu:** `question_id`, `question_type`, `question`, `answer`, `question_date`, `haystack_session_ids`, `haystack_dates`, `haystack_sessions` (mỗi phiên là danh sách lượt `{role, content}`; lượt chứa bằng chứng có `has_answer: true`), `answer_session_ids`.
- **Liên hệ với C2:** có `haystack_dates` (mốc từng phiên) và `question_date` (ngày hỏi). Đây đúng là thứ C2 cần để gắn hiệu lực thời gian. Loại knowledge-update (78 câu) và temporal-reasoning (133 câu) là nơi C2 nhắm vào.

## 2. Cách chấm chính thức của LongMemEval

- Lệnh: `python3 evaluate_qa.py gpt-4o <tệp hypothesis jsonl> <tệp dữ liệu>`. Mỗi dòng của tệp đầu vào có `question_id` và `hypothesis`.
- Giám khảo: tên `gpt-4o` trỏ tới `gpt-4o-2024-08-06`. Script cũng nhận `gpt-4o-mini`, trỏ tới `gpt-4o-mini-2024-07-18`. Đặt temperature 0, max_tokens 10.
- Kết quả mỗi câu là nhị phân (giám khảo trả "yes" hoặc "no"); điểm báo cáo là accuracy, kèm accuracy theo từng loại câu hỏi.
- **Prompt khác nhau theo loại câu:**
  - temporal-reasoning: dặn không phạt lệch một khi đếm ngày, tuần, tháng.
  - knowledge-update: chấp nhận câu trả lời có kèm thông tin cũ, miễn là đáp án mới đúng.
  - preference: chấm theo rubric.
  - abstention: hỏi xem mô hình có nhận ra câu hỏi không trả lời được không.
- **So với cách chấm của GAAMA:** GAAMA dùng fractional reward với giám khảo gpt-4o-mini và không có prompt riêng theo loại câu. Điểm hai cách chấm không so trực tiếp được với nhau.

## 3. GAAMA và các bài khác đã báo LongMemEval thế nào

- **GAAMA:** bài báo (bản HTML v4 trên arXiv) không nhắc tới LongMemEval. Mã GAAMA có trong repo cũng không có dòng nào liên quan (đã grep `gaama/`). Như vậy số GAAMA trên LongMemEval mà ta chạy sẽ là số chưa ai công bố.
- **Zep** (arXiv 2501.13956 và blog của Zep): LongMemEval-S. Zep đạt 63,8 với gpt-4o-mini (đưa cả lịch sử vào ngữ cảnh được 55,4), và 71,2 với gpt-4o (cả lịch sử: 60,2). Với gpt-4o-mini, nhóm temporal-reasoning được 54,1 (cả lịch sử 36,5); nhóm knowledge-update được 74,4 (cả lịch sử 76,9, tức Zep thua ở nhóm này). Các số này chạy trên bản dữ liệu gốc, trước bản cleaned.
- **Mem0, A-Mem:** bài gốc của hai hệ này chỉ báo LoCoMo. Mình nhớ như vậy nhưng **cần kiểm lại** trước khi viết Related Work. Con số 94,4 trên LongMemEval mà Mem0 đăng trên blog là số tự báo, chạy với mô hình và giám khảo khác.
- **Các bài 2026:** phần lớn báo LongMemEval-S trên đủ 500 câu với giám khảo GPT-4o theo script chính thức. Một số báo 470 câu (bỏ câu từ chối). Theo MemFlow (arXiv 2605.03312), giám khảo GPT-4o và GPT-4o-mini đồng ý trên 85,7% số câu; khi bất đồng thì 4o-mini chặt hơn. Đổi giám khảo thường làm điểm dịch đều chứ ít làm đổi thứ hạng.
- **Hệ quả cho bài:** số nội bộ dùng để so GAAMA với GAAMA-TQ phải theo đúng cách chấm GAAMA (để khớp LoCoMo). Để người đọc đặt cạnh các bài khác, báo thêm accuracy theo script chính thức với giám khảo `gpt-4o-2024-08-06`, ghi rõ là bản cleaned.

## 4. Chi phí và thời gian dựng bộ nhớ (ước, chưa đo)

**Số đo được trên LoCoMo** (run `20261223-070611_full`):

- **Thời gian dựng:** conv-26 mất 606 s (10.428 từ, khoảng 28 đoạn); conv-49 mất 632 s (11.450 từ); conv-50 mất 653 s (14.837 từ, log ghi 41 đoạn). GAAMA cắt hội thoại thành các đoạn tối đa 500 token (`max_tokens_per_chunk=500`), mỗi đoạn gọi LLM để rút fact và tạo reflection. Tính ra khoảng **15 đến 21 giây mỗi đoạn**, chạy tuần tự.
- **Token và tiền của bước dựng:** chưa đo, vì `run_create_ltm.py` không ghi lại. Cần một trong hai cách: xem tổng tiền trên trang Activity của OpenRouter cho khoảng 07:06–09:24 UTC ngày 23/12 rồi trừ phần chấm (khoảng 0,55 USD), hoặc sửa runner để ghi `usage_snapshot()` (adapter đã đếm sẵn).

**Quy đổi sang LongMemEval-S.** Mỗi câu có khoảng 115 nghìn token lịch sử, tức khoảng 230 đoạn 500 token. Con số thật có thể tới khoảng 300 đoạn, vì lượt trả lời của trợ lý thường dài và một lượt dài hơn 500 token sẽ thành một đoạn riêng.

> **Sửa 23/12/2026:** bộ cắt đoạn của GAAMA đếm **từ** chứ không đếm token (`_estimate_event_tokens` lấy số từ làm xấp xỉ), mỗi lượt còn có tiền tố ngày tháng. Vì vậy số đoạn thật có thể khác ước tính trên. `prepare_data.py` mô phỏng đúng bộ cắt này và ghi số đoạn của từng câu vào `per_question.jsonl`. Bảng dưới sẽ được thay bằng số đo từ lần chạy thử 3 câu (notebook 01).

| | Mỗi câu | 100 câu | 500 câu |
|---|---|---|---|
| Thời gian chạy tuần tự (230–300 đoạn × 15–21 s) | 1,0 đến 1,75 giờ | 100 đến 175 giờ | 500 đến 875 giờ |
| Thời gian với 16 tiến trình song song | | khoảng 6 đến 11 giờ | khoảng 31 đến 55 giờ |
| Tiền, giả định 0,001 đến 0,003 USD mỗi đoạn (chưa kiểm) | 0,23 đến 0,9 USD | 23 đến 90 USD | 115 đến 450 USD |
| Nhúng (0,02 USD mỗi triệu token) | khoảng 0,002 USD | 0,2 USD | 1 USD |
| Chấm, theo mức đo trên LoCoMo (khoảng 0,00036 USD mỗi câu) | | khoảng 0,04 USD | khoảng 0,2 USD |
| Chấm thêm bằng script chính thức với gpt-4o (khoảng 500 token mỗi câu) | | khoảng 0,15 USD | khoảng 0,7 USD |

Khoảng ước rất rộng vì chưa biết số token mỗi đoạn. **Phải chạy thử 3 câu** (gợi ý: một câu multi-session, một knowledge-update, một temporal-reasoning) có ghi token, tốn cỡ 1 đến 3 USD, trước khi chọn quy mô.

**Có cache được không?** Các haystack dùng chung nhiều phiên lấy từ một kho. Nhưng prompt rút fact của GAAMA đưa vào ngữ cảnh những episode, fact và concept đã có trong đồ thị (`services/ltm_creator.py`, `_step2_generate_facts_and_concepts`), và đoạn 500 token có thể vắt qua ranh giới hai phiên. Kết quả rút fact của cùng một phiên vì thế phụ thuộc vào những gì đã nạp trước nó. Cache theo phiên sẽ đổi phương pháp của GAAMA, nên **không nên dùng cho baseline**. Có thể đo tỉ lệ phiên trùng (không tốn API) để ghi vào bài, nhưng đừng trông vào nó để giảm chi phí.

## 5. Dùng lại bộ nhớ giữa các nhánh thí nghiệm

- **C1 (QACB)** chỉ đổi cách truy xuất và đóng gói (`ltm_retriever.py`, `MemoryPack`), không gọi thêm LLM và không ghi vào đồ thị. Mọi nhánh C1, các ablation C1 và phân tích độ nhạy đều chạy trên **cùng một đồ thị đã dựng**, giống cách `run_pass1_only.py` chép DB ra một bản làm việc. Mỗi nhánh chỉ tốn tiền trả lời và chấm.
- **C2 (TVC)** theo thiết kế trong PLAN sửa cả prompt rút fact lẫn bước lưu, nên phải dựng lại toàn bộ, tức gấp đôi chi phí dựng. **Đề xuất thay thế rẻ hơn:**
  - Giữ nguyên bước rút fact của GAAMA.
  - Làm C2 thành một lượt gộp chạy theo thứ tự thời gian trên đồ thị đã dựng. Mốc `valid_from` lấy từ thời điểm episode nguồn (cạnh fact → episode `DERIVED_FROM` đã có, episode mang mốc thời gian của phiên).
  - Với mỗi fact, tìm ứng viên trùng hoặc mâu thuẫn (cùng concept, độ tương đồng vượt ngưỡng θ), rồi gọi một lời LLM nhỏ để phân loại; sau đó thêm cạnh SUPERSEDES và đặt `valid_to`.
  - Cách này chỉ tốn tiền cho các cặp ứng viên, không phải dựng lại. Nó còn có lợi về mặt khoa học: GAAMA và GAAMA+C2 dùng chung đúng bộ fact đã rút, nên chênh lệch điểm là do C2, không lẫn với độ dao động của bước rút fact.
  - Phần "quy biểu thức thời gian về ngày tuyệt đối lúc rút fact" cần sửa prompt, nên để thành biến thể phụ, chỉ làm nếu phần gộp cho kết quả tốt.
- Phải xác nhận trên mã khi bắt đầu Giai đoạn 3, nhất là việc fact nào cũng có cạnh tới episode mang mốc thời gian.

## 6. Kế hoạch đề xuất (rẻ nhất mà vẫn đáng tin)

1. **Bước 0, không tốn API (Colab, CPU):**
   - Tải `longmemeval_s_cleaned.json` (277 MB) vào Drive.
   - Thống kê số token, số phiên, số đoạn 500 token cho từng câu, số câu theo loại, tỉ lệ phiên trùng.
   - Chia tập phân tầng theo loại câu (có giữ tỉ lệ câu từ chối), seed cố định, ghi lại danh sách `question_id`.
2. **Bước 1, chạy thử 3 câu** (khoảng 1 đến 3 USD, dưới 2 giờ): runner LongMemEval, mỗi câu một DB SQLite riêng, ghi token của bước dựng. Từ đó tính lại bảng ở mục 4 bằng số thật.
3. **Bước 2, tập dev 100 câu** (ước 23 đến 90 USD, khoảng 6 đến 11 giờ với 16 tiến trình): chạy GAAMA gốc. Dùng tập này để chỉnh C1 và C2.
4. **Bước 3, tập test:** đề xuất **200 câu phân tầng** thay cho 400 câu còn lại (ước 46 đến 180 USD), mở rộng lên 400 nếu chi phí thật ở bước 1 thấp. Báo kết quả theo loại câu, kèm khoảng tin cậy bootstrap.
5. **Giám khảo:**
   - Chính: fractional reward của GAAMA với gpt-4o-mini (khớp LoCoMo, dùng để so nội bộ).
   - Phụ: script chính thức với `gpt-4o-2024-08-06` qua OpenRouter (rẻ, dưới 1 USD cho 500 câu), để so với các bài khác. Script chính thức gọi OpenAI SDK, nên cần vá nhỏ để trỏ sang OpenRouter.
6. **Song song trên Colab:** chạy nhiều tiến trình `create`, mỗi câu một DB, tránh khoá SQLite. Xong câu nào thì chụp lên Drive câu đó. Phiên Colab có giới hạn giờ, nên runner phải chạy tiếp được, giống notebook 00.
7. **Chạy lặp 3 lần** (quy tắc 5 trong CLAUDE.md) chỉ áp cho bước trả lời và chấm, trên cùng đồ thị (rẻ). Không dựng lại đồ thị 3 lần.

## 7. Cần Andrew quyết

1. **Quy mô tập test LongMemEval:** 200 câu phân tầng (đề xuất), 400 câu còn lại theo PLAN, hay đủ 500 câu như phần lớn các bài khác. Nên quyết sau bước chạy thử 3 câu, khi đã có giá thật.
2. **Làm C2 thành lượt gộp trên đồ thị đã dựng (đề xuất)** hay gộp ngay lúc ghi như PLAN viết. Cách thứ hai buộc dựng lại toàn bộ.
3. **Ngân sách trần cho Giai đoạn 1**, theo quy tắc hỏi trước khi chạy việc tốn hơn khoảng 20 USD. Tập dev 100 câu có thể vượt mức này.


> **Sửa 24/12/2026 (chia tập):** bản chia v1 theo từng câu để 15 cặp câu "anh em" (cùng bằng chứng: `X`/`X_abs`, id liền kề) nằm ở hai phía dev/test. Từ nay chia theo nhóm bằng chứng (`prepare_data.py --split grouped`, thư mục `splits/seed2026_dev100_grouped`); chi tiết trong JOURNAL 24/12. Mọi tập test con (ví dụ 200 câu) cũng phải lấy theo nhóm.
