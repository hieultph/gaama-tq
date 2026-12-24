# Nhật ký nghiên cứu và thực nghiệm GAAMA-TQ

Ghi theo ngày, mục mới ở cuối. Mỗi mục có: vấn đề hoặc mục tiêu, ý tưởng, cách làm (lệnh, commit), kết quả, nhận xét, bước tiếp.

Quy ước:

- Chỉ ghi **số đã đo**, kèm `run_id` trên Drive (`MyDrive/gaama-tq/results/<run_id>/`). Bảng đầy đủ từng lần chạy ở `results/RESULTS_LOG.md`.
- Các số trong `docs/expected-results.md` là **MỤC TIÊU, chưa chạy**. Không bao giờ chép sang đây hay vào bài như kết quả. Khi nhắc tới chúng thì ghi rõ "mục tiêu".
- Số ước tính (chi phí, thời gian chưa đo) ghi rõ "ước", kèm cách tính.

---

## 2026-12-17: Chốt hướng (trước khi có repo)

**Vấn đề.** Cần một bài Q1 về Agentic AI (ESWA, hoặc EAAI) chạy được trên Colab, so trực tiếp được với một mô hình SOTA có mã nguồn.

**Ý tưởng.** Lấy GAAMA (arXiv 2603.27910, LoCoMo-10 79,1) và thêm hai thành phần, cả hai đều là việc tương lai do chính tác giả GAAMA nêu:

- **C1 (QACB)**, bộ dựng ngữ cảnh theo câu hỏi: thay hạn mức cố định 60 fact, 20 reflection, 80 episode, 1.000 từ bằng chính sách theo loại câu hỏi (fact gọn hay kéo episode gốc), có dừng sớm. Không gọi thêm LLM lúc truy vấn.
- **C2 (TVC)**, hiệu lực thời gian và gộp fact mâu thuẫn: mỗi fact có `valid_from` / `valid_to`; khi ghi thì dò fact trùng hoặc mâu thuẫn và nối bằng cạnh SUPERSEDES; khi truy xuất thì hạ điểm fact đã hết hiệu lực.

**Đã bỏ.** Các hướng A, B, D, E', F và lý do: xem `docs/context-history.md`.

**Bước tiếp.** Giai đoạn 0: tái lập GAAMA trên LoCoMo.

## 2026-12-21: Đọc gói bàn giao, khảo sát máy, dựng repo

**Vấn đề.** Máy của Andrew yếu (i7-3517U, RAM 7,6 GB, không GPU). `work/gaama/.venv` hỏng vì bản Python uv gốc đã bị xoá, máy không có pip.

**Quyết định.** Mọi thí nghiệm chạy trên Google Colab. Đầu ra (SQLite, kết quả thô, log) lưu ở Google Drive `MyDrive/gaama-tq/`. Mã ở GitHub `hieultph/gaama-tq`, commit và push sau mỗi phần việc.

**Cách làm.**

- `ba79193`: đưa tài liệu bàn giao và GAAMA upstream `94b261c` (bản sạch xuất bằng git archive, MIT) vào `gaama/`.
- `125c544`: viết notebook `notebooks/00_reproduce_gaama_locomo.ipynb`:
  - Dựng bộ nhớ bằng `run_create_ltm.py`, mỗi lần một hội thoại, xong hội thoại nào thì chụp SQLite lên Drive.
  - Chấm bằng `run_pass1_only.py --ppr 0.1 --belief on`.
  - Có cờ `SMOKE`, và chạy tiếp được bằng `RUN_ID` nếu Colab ngắt.

**Nhận xét về mã GAAMA (quan trọng khi tái lập).**

- **`run_eval.py`:** README ghi đây là bước chấm chính, nhưng script đọc `data/graft_run/<conv>/locomo_original_db.sqlite`, không khớp với đầu ra của `run_create_ltm.py`. Số 79,1 lấy từ pass trước sửa của `run_graft_react.py`, cùng công thức với `run_pass1_only.py` (docstring ghi mốc 0,7908 trên 1.540 câu), nên ta dùng `run_pass1_only.py`.
- **`--source-db`:** giá trị mặc định trỏ tới `evals/locomo_sdk/...`, tệp này không có trong repo. Phải truyền DB vừa dựng.
- **Dựng bộ nhớ:** `run_create_ltm.py` ghi cộng dồn, và tệp tiến độ có đường dẫn cố định. Vì vậy hội thoại bị ngắt giữa chừng phải dựng lại từ ảnh chụp sạch, nếu không sẽ trùng fact.
- **Cách rút fact:** prompt rút fact dùng ngữ cảnh đồ thị đã có (episode liên quan, fact và concept có sẵn). Kết quả rút fact của một đoạn vì thế phụ thuộc vào những gì đã nạp trước nó. Điều này ảnh hưởng tới việc cache trên LongMemEval (xem mục ngày 23/12).

**Trục trặc hạ tầng.**

- Fine-grained token trong `.env` không có quyền ghi vào repo mới, nên push bị lỗi 403.
- Khoá SSH bí mật bị ghi đè bằng khoá công khai. Andrew tạo lại khoá, sau đó push được.

## 2026-12-22: Chuyển API sang OpenRouter

**Vấn đề.** Andrew muốn dùng OpenRouter thay cho OpenAI trực tiếp.

**Cách làm (`72cd3ee`).**

- Mã GAAMA đã có sẵn nhà cung cấp `openrouter`. Chỉ các script đánh giá ghi cứng OpenAI.
- Thêm `GAAMA_LLM_PROVIDER` / `GAAMA_EMBEDDING_PROVIDER` vào `evals/locomo/config.py`. Mặc định vẫn là `openai`, tức đúng như upstream.
- Trên OpenRouter, ghim nguồn phục vụ là OpenAI (`provider.order=["openai"]`, `allow_fallbacks=false`) và xin vector dạng float.
- Kiểm tra trên danh sách mô hình công khai của OpenRouter: `openai/gpt-4o-mini` giá 0,15 / 0,60 USD mỗi triệu token (vào / ra); `openai/text-embedding-3-small` giá 0,02 USD mỗi triệu token. Cả hai đều có nguồn OpenAI và Azure.

**Nhận xét.** Số chạy qua OpenRouter có thể lệch nhẹ so với bài gốc gọi thẳng OpenAI. Khi viết bài phải ghi rõ điều này. GAAMA gốc và GAAMA-TQ luôn chạy cùng một nhà cung cấp.

## 2026-12-23: Tái lập GAAMA trên LoCoMo-10 (Giai đoạn 0)

**Mục tiêu.** Kiểm chứng đường chạy, rồi tái lập con số 79,1.

**Cách làm.** Notebook 00 trên Colab, qua OpenRouter (`openai/gpt-4o-mini` vừa trả lời vừa làm giám khảo; `openai/text-embedding-3-small`; nguồn phục vụ OpenAI; w_ppr 0,1; belief bật; ngân sách 60F/20R/80E, 1.000 từ).

**Kết quả (đã đo).**

| run_id | commit | Tập | n | Tổng | Multi-hop | Temporal | Open Domain | Single Hop |
|---|---|---|---|---|---|---|---|---|
| `20261223-062152_smoke` | 72cd3ee | conv-26, 10 câu | 10 | 90,0 | | | | |
| `20261223-070611_full` | df93d68 | LoCoMo-10 | 1.540 | **80,19** | 75,94 | 77,47 | 46,54 | 86,50 |
| (bài GAAMA, để đối chiếu) | | LoCoMo-10 | 1.540 | 79,1 | 72,4 | 74,3 | 47,0 | 86,8 |

Tên loại câu hỏi lấy theo bảng 2 của bài GAAMA: Cat1 = Multi-hop, Cat2 = Temporal, Cat3 = Open Domain, Cat4 = Single Hop. Script lại gọi chúng là `cat1_factual`, `cat2_temporal`, `cat3_inference`, `cat4_detailed`. Khi viết bài thì dùng tên theo bài báo.

- **Độ lệch:** +1,09 so với bài báo (+1,11 so với mốc 0,7908 của script).
- **Khoảng tin cậy:** trung bình theo hội thoại là 80,36. Khoảng tin cậy 95% theo t trên 10 hội thoại là 78,32 đến 82,41, chứa 79,1. Khoảng tin cậy bootstrap theo câu **chưa tính**: `results.jsonl` nằm trên Drive. Notebook mới tính được bằng cách chạy lại ô Bước 3 với `RUN_ID = "20261223-070611_full"`, không tốn API.
- **Chi phí:** bước chấm gồm 3.080 lời gọi, 3,01 triệu token vào, 0,165 triệu token ra, ước khoảng 0,55 USD theo giá niêm yết. Chi phí bước dựng **chưa ghi** (script không đếm token); cần xem trang Activity của OpenRouter.
- **Thời gian:** dựng mất 606 s (conv-26), 632 s (conv-49) và 653 s (conv-50), tức khoảng 1,7 đến 1,8 giờ cho 10 hội thoại khi chạy tuần tự. Chấm mất 858 s với 10 worker.
- **Đồ thị:** 10.340 nút, 15.690 cạnh.

**Nhận xét.**

- **Tái lập đạt.** Chênh +1,1 gần bằng mức nhiễu giám khảo mà PLAN đã lường (khoảng 1 điểm). Hai loại Multi-hop và Temporal cao hơn bài báo khoảng 3,5 và 3,2 điểm; Open Domain và Single Hop gần như bằng bài báo. Nguyên nhân có thể là đồ thị dựng lại khác bản của tác giả: rút fact bằng LLM không tất định dù đặt temperature 0, và nhà cung cấp khác. Đây mới là giả thuyết, chưa kiểm.
- **Giám khảo dễ dãi với ngày tháng.** Ở lần SMOKE, câu có đáp án ngày 21/5 nhưng trả lời 20/5 vẫn được đủ điểm. Đây là điểm yếu của fractional reward với GPT-4o-mini, và nó nhắm đúng vào loại Temporal mà C2 muốn cải thiện. Ở bộ chấm chính thức của LongMemEval, prompt cho câu thời gian cũng ghi rõ không phạt lệch một (khi đếm ngày, tuần, tháng). Cần đo xem giám khảo cho qua những lỗi gì, ví dụ lấy mẫu 50 câu Temporal rồi chấm tay, trước khi khẳng định C2 tăng điểm thời gian.
- **Cổng G0 cũ không hợp lý.** Ngưỡng cứng 78,1 đến 80,1 đánh trượt lần chạy chỉ vì nó cao hơn bài báo.

**Quyết định.**

1. Coi Giai đoạn 0 là tái lập thành công.
2. **Baseline GAAMA cho mọi so sánh là số tự chạy, 80,19** (cùng nhà cung cấp và cùng cách chấm với GAAMA-TQ), không phải 79,1.
3. Sửa cổng G0: đạt khi 79,1 nằm trong khoảng tin cậy 95% bootstrap theo câu của lần chạy. Notebook mới ghi thêm khoảng tin cậy theo hội thoại.
4. PLAN yêu cầu chạy 3 lần cho mỗi cấu hình, nên GAAMA trên LoCoMo còn thiếu 2 lần chấm. Chỉ cần chạy lại bước chấm trên cùng đồ thị (khoảng 0,55 USD mỗi lần). Có nên dựng lại đồ thị để đo cả độ dao động của bước dựng hay không thì chưa quyết.

**Bước tiếp.**

- Chạy lại ô Bước 3 để lấy khoảng tin cậy bootstrap.
- Xem tổng chi phí dựng trên OpenRouter Activity.
- Nghiên cứu LongMemEval trước khi viết runner (mục kế tiếp).

**Câu hỏi còn mở.**

- Có đo độ dao động của bước dựng (dựng lại 2 lần nữa, mỗi lần khoảng 1,8 giờ) không, hay chỉ đo độ dao động của bước chấm?
- Có cần ablation belief off như bài báo đã làm không?

## 2026-12-23: Tìm hiểu LongMemEval trước khi viết runner

**Mục tiêu.** Tránh tốn tiền vào một cấu hình chạy sai. Chưa viết runner, chưa gọi API trả phí. Chi tiết và nguồn: `docs/longmemeval-plan.md`.

**Đã kiểm.**

- **Bộ dữ liệu:** dùng `xiaowu0162/longmemeval-cleaned` (MIT, phát hành 9/2025, thay bản gốc). Bản S có 500 câu; mỗi câu kèm khoảng 115 nghìn token lịch sử, khoảng 40 phiên; tệp nặng 277 MB.
- **Loại câu:** single-session-user 70, single-session-assistant 56, preference 30, multi-session 133, knowledge-update 78, temporal-reasoning 133; ngoài ra có 30 câu từ chối (`_abs`).
- **Cách chấm chính thức:** script `evaluate_qa.py`, giám khảo `gpt-4o-2024-08-06`, chấm nhị phân, prompt riêng theo loại câu. Prompt cho câu thời gian không phạt lệch một.
- **GAAMA:** cả bài báo lẫn mã đều không có LongMemEval.
- **Zep:** báo LongMemEval-S với gpt-4o-mini được 63,8 (đưa cả lịch sử vào ngữ cảnh được 55,4), chạy trên bản dữ liệu gốc.

**Ước chi phí (chưa đo).** Dựng LoCoMo mất khoảng 15 đến 21 giây cho mỗi đoạn 500 token. Mỗi câu LongMemEval-S có khoảng 230 đến 300 đoạn, nên mất khoảng 1 đến 1,75 giờ nếu chạy tuần tự. Về tiền: 100 câu ước 23 đến 90 USD, 500 câu ước 115 đến 450 USD. Khoảng ước rộng vì chưa biết số token của bước dựng (script không ghi).

**Nhận xét.**

- Cache theo phiên không an toàn cho baseline. Lý do: prompt rút fact của GAAMA dùng ngữ cảnh đồ thị đã có, và đoạn 500 token có thể vắt qua ranh giới phiên.
- C1 dùng lại được đồ thị đã dựng.
- C2 nên làm thành lượt gộp theo thứ tự thời gian trên đồ thị đã dựng. Cách này rẻ, lại tách được hiệu quả của C2 khỏi độ dao động của bước rút fact.

**Bước tiếp (đề xuất, chờ Andrew duyệt).**

1. Thống kê bộ dữ liệu và chia tập dev/test, không tốn API.
2. Chạy thử 3 câu có ghi token, khoảng 1 đến 3 USD.
3. Chạy tập dev 100 câu.
4. Chạy tập test 200 câu phân tầng (hoặc 400 câu nếu giá thật thấp).
5. Giám khảo chính là fractional reward của GAAMA với gpt-4o-mini; phụ là script chính thức với gpt-4o.

**Cần quyết.** Quy mô tập test; C2 làm thành lượt gộp hay gộp lúc ghi; ngân sách trần cho Giai đoạn 1.

## 2026-12-23: Viết runner LongMemEval và ghi token (chưa chạy)

**Mục tiêu.** Có công cụ để đo chi phí thật trước khi chạy lớn. Thiết kế phải dùng được cho cả hai phương án C2 (gộp sau khi dựng, hoặc gộp ngay lúc ghi); hiện vẫn để ngỏ.

**Cách làm.**

- **Ghi token bước dựng trên LoCoMo:**
  - Adapter nhúng giờ đếm token (`usage_snapshot()`).
  - `gaama/evals/tq_usage.py` đọc số token của LLM và của nhúng từ SDK, rồi ước tiền theo giá niêm yết.
  - `run_create_ltm.py` ghi `build_usage.json` theo từng hội thoại; notebook 00 chép tệp này lên Drive và cộng vào `run_summary.json`. Lần chạy 20261223 không có số này, vì nó chạy trước khi thêm tính năng.
- **`gaama/evals/longmemeval/`** (mã thêm của GAAMA-TQ, không đụng GAAMA gốc):
  - `lme_common.py`: nạp mỗi lượt thành một sự kiện, giống hệt LoCoMo (`[ngày phiên] role: text`, các lượt cách nhau 30 s), dùng đúng bộ cắt đoạn 500 từ của GAAMA. Mỗi câu một DB riêng.
  - `prepare_data.py`: thống kê (số phiên, số lượt, số từ, số đoạn GAAMA theo đúng bộ cắt, độ trùng phiên) rồi chia tập phân tầng theo loại câu và cờ từ chối, seed 2026. Dev 100 câu, phần còn lại là test pool. Ba câu chạy thử là các câu có số đoạn ở mức trung vị trong dev, mỗi loại một câu: multi-session, knowledge-update, temporal-reasoning.
  - `run_build.py`: dựng song song nhiều tiến trình. Đồ thị lưu ở `ltm/<BUILD_ID>/<qid>/`. Tệp `build_meta.json` ghi cuối cùng, đánh dấu câu đã dựng xong, gồm thời gian, số đoạn, số token và tiền ước. Chạy tiếp được nếu bị ngắt.
  - `run_qa.py`: truy xuất giống `run_pass1_only.py`, chạy trên bản sao DB. Hai giám khảo: GAAMA (gpt-4o-mini) và giám khảo chính thức (prompt `get_anscheck_prompt` nạp thẳng từ `evaluate_qa.py`, commit 9e0b455; mô hình `gpt-4o-2024-08-06`). Ghi `results.jsonl` sau từng câu, xuất `hypotheses.jsonl` đúng định dạng chính thức, cộng dồn token theo vai trò (trả lời, giám khảo GAAMA, giám khảo chính thức).
- **Notebook `01_longmemeval_prepare_pilot.ipynb`:** chế độ `STAGE="prepare"` không tốn API; chế độ `STAGE="pilot"` chạy 3 câu và ngoại suy chi phí cho dev 100, test pool và đủ 500 câu, dựa trên giá thật mỗi đoạn.

**Quyết định thiết kế (áp như nhau cho mọi nhánh).**

- Câu trả lời được kèm "(Current date: <question_date>)". Truy xuất vẫn dùng câu hỏi gốc. Lý do: câu temporal-reasoning hỏi theo ngày hỏi ("bao nhiêu ngày trước"). Có thể tắt bằng `--date-in-answer off`.
- Sửa ước tính: bộ cắt của GAAMA đếm **từ**, không đếm token. Ước tính chi phí trong `docs/longmemeval-plan.md` sẽ được thay bằng số đo.

**Kiểm tra.** Đã chạy luồng trên dữ liệu giả với SDK và LLM giả: chia tập; dựng (cả lần chạy tiếp, câu đã dựng được bỏ qua); chấm (một câu lỗi thì các câu khác vẫn chạy, lần chạy lại chỉ làm câu lỗi, token cộng dồn đúng); prompt chính thức nạp được. Chưa chạy với API thật vì máy này không cài được `sqlite-vec`.

**Bước tiếp.**

1. Andrew chạy notebook 01 với `STAGE="prepare"` và gửi `stats.json`.
2. Duyệt rồi chạy `STAGE="pilot"` (ước 1 đến 3 USD).
3. Từ giá thật mỗi đoạn, chốt quy mô dev và test.

## 2026-12-24: Chia lại LongMemEval theo nhóm bằng chứng (sửa rò rỉ dev/test)

**Vấn đề.** Andrew đã chạy notebook 01 với `STAGE="prepare"` (23/12). Số liệu ra đúng như bài gốc: 500 câu, 30 câu từ chối, trung bình 204,2 đoạn GAAMA mỗi câu, tổng 102.094 đoạn. Nhưng bản chia v1 (`splits/seed2026_dev100`) xếp riêng từng câu. LongMemEval lại có những câu "anh em" dựng trên cùng bằng chứng:
- `X` và biến thể từ chối `X_abs`. Phiên trả lời của `X_abs` được đổi tên thành `answer_..._abs_k`, nhưng nội dung giữ nguyên.
- Những cặp có id liền nhau (ví dụ `9a707b81`/`9a707b82`), hỏi hai câu khác nhau trên cùng một bộ bằng chứng.

Dev sẽ dùng để khớp chính sách theo loại câu hỏi và các ngưỡng của C1. Nếu một câu nằm ở dev mà câu anh em của nó nằm ở test thì đó là rò rỉ.

**Kiểm chứng.** Mình dùng tệp oracle (chỉ chứa các phiên bằng chứng), băm từng lượt nói từ 8 từ trở lên sau khi chuẩn hoá, rồi đếm số lượt chung giữa các cặp câu.
- Có đúng 51 cặp liên kết, và chúng tách bạch rõ: cặp ít nhất cũng chung 8 lượt, các cặp còn lại không chung lượt nào. Cụ thể có 29 cặp `X`/`X_abs` (cả 30 câu từ chối, trừ một câu không có câu gốc tương ứng), 5 cặp chung id phiên trả lời, và 17 cặp chỉ chung nội dung lượt nói.
- Bản v1 có **15 cặp nằm ở hai phía**, khớp đúng 15 cặp đã nghi ngờ: 031748ae, 0862e8bf, 19b5f2b3, 2698e78f, 29f2956b, 6456829e, eeda8a6d và gpt4_fe651585 cùng bản `_abs` của chúng; thêm 4dfccbf7/8, 9a707b81/2, b46e15ed/e, eac54adc/d, gpt4_468eb063/4, gpt4_e061b84f/g, gpt4_fa19884c/d.
- Các phiên đệm (không phải bằng chứng) được LongMemEval cố ý dùng chung giữa các haystack, nên không tính là rò rỉ. Số phiên đệm chung giữa dev và test vẫn được ghi lại để tham khảo.

**Cách làm (`prepare_data.py --split grouped`, mặc định mới).**
- Gom nhóm bằng union-find. Hai câu vào cùng nhóm khi thoả một trong ba điều: (a) id giống nhau sau khi bỏ `_abs`; (b) id phiên trả lời giống nhau sau khi bỏ `_abs`; (c) các phiên trả lời chung từ 3 lượt dài trở lên.
- Kết quả: 449 nhóm, gồm 398 nhóm một câu và 51 nhóm hai câu.
- Phân tầng theo "chữ ký" của nhóm, tức bộ (loại câu × cờ từ chối) của các thành viên. Số ghế chia theo phần dư lớn nhất, tính theo nhóm nguyên, seed 2026. Ba câu chạy thử được giữ cố định bằng `--pilot-ids` và ép vào dev.
- Có kiểm tra rò rỉ ghi trong `split_dev.json["leakage_check"]` và `stats.json`. Nếu vẫn còn cặp nằm hai phía thì script dừng, notebook cũng assert.
- Bản v1 vẫn tái lập được bằng `--split flat`. Thư mục mới là `splits/seed2026_dev100_grouped`; thư mục cũ trên Drive giữ nguyên để đối chiếu.

**Kết quả (chạy thử trên oracle; dev chỉ phụ thuộc id, loại câu và phiên bằng chứng nên ra giống hệt trên tệp S).**
- Dev 100 câu, test pool 400 câu, 0 cặp nằm hai phía. Dev có 10 nhóm hai câu (20%, khớp tỉ lệ 102/500 của toàn bộ).
- Phân bổ dev (thực tế/mục tiêu): KU 16/14,4, KU_abs 1/1,2, MS 24/24,2, MS_abs 2/2,4, SSA 11/11,2, SSP 6/6, SSU 13/12,8, SSU_abs 1/1,2, TR 25/25,4, TR_abs 1/1,2.
- Lệch lớn nhất là 1,6 câu (knowledge-update), do phải chia theo nhóm nguyên.
- Ba câu chạy thử vẫn ở dev: 7024f17c, 945e3d21, gpt4_2c50253f.

**Nhận xét.** Lần chạy thử 3 câu không bị ảnh hưởng. Việc chọn câu cho test (200 hay 400) cũng phải lấy theo nhóm, không lấy theo câu lẻ.

## 2026-12-24: Kết quả chạy thử LongMemEval 3 câu, chọn giám khảo, tăng song song

**Kết quả (run `20261223-170537_lme_pilot`, commit c719623, không phải số kết quả; ghi ở RESULTS_LOG).**
- Cả 3 câu dựng xong, không lỗi, 612 đoạn. Có 2 lần JSON reflection lỗi, nhưng tự thử lại được.
- Chi phí: 0,000879 USD và 12,62 s cho mỗi đoạn; tổng 0,54 USD. Mỗi câu ~205 đoạn, mất ~42–45 phút.
- Ba tiến trình chạy song song không làm chậm nhau. Vậy bước dựng bị giới hạn bởi độ trễ API, tuần tự theo đoạn trong một câu, chứ không phải bởi CPU hay hạn mức.
- QA + hai giám khảo: 0,0025 USD.

**Hai giám khảo lệch nhau ở 7024f17c (multi-session).**
- Câu hỏi: "How many hours of jogging and yoga did I do last week?". Ngày hỏi 2023/05/30. Đáp án chuẩn: "0.5 hours".
- Câu trả lời của hệ: chạy bộ 30 phút ngày 20/5; không có ghi nhận yoga tuần trước; "0.5 hours of jogging and potentially 0-4 hours of yoga".
- Giám khảo GAAMA chấm 1,0, vì câu trả lời "có chứa ý chính 0,5 giờ chạy bộ". Giám khảo chính thức chấm "No".
- Nhận xét: giám khảo chính thức đúng. Câu hỏi đòi tổng giờ, mà câu trả lời không chốt tổng, lại đưa ra một khoảng 0–4 giờ yoga, tức là rào đón chứ không trả lời. Giám khảo GAAMA khoan dung vì nó cho điểm khi câu trả lời có chứa một mảnh đúng. Kiểu chấm này hợp với LoCoMo (đáp án là một sự kiện), nhưng không hợp với câu đếm hoặc cộng gộp.
- Lần pilot không lưu ngữ cảnh truy xuất (chỉ lưu số từ, 639 từ cho câu này), nên chưa xem được truy xuất đã thiếu gì.

**Quyết định đề xuất.** Với LongMemEval, giám khảo chính thức (gpt-4o-2024-08-06, prompt theo loại câu) là giám khảo chính, để so được với các số đã công bố. Giám khảo GAAMA là phụ, để nhất quán với LoCoMo. `run_qa.py` giờ ghi `judge_agreement`: tỉ lệ đồng thuận và kappa giữa hai giám khảo, cùng danh sách câu bị chấm lệch. Từ dev100 sẽ có số đồng thuận thật để báo trong bài.

**Đã sửa.**
- `run_qa.py` lưu `memory`, tức ngữ cảnh truy xuất, vào `results.jsonl` để phân tích lỗi.
- `run_build.py` hỗ trợ chạy song song nhiều câu một cách an toàn:
  - `--max-retries 8` và `--timeout 180` cho client openai, có backoff mũ, tôn trọng Retry-After với 429/5xx/timeout. Cấu hình qua biến môi trường `GAAMA_OPENAI_MAX_RETRIES`/`GAAMA_OPENAI_TIMEOUT`; nếu không đặt thì giữ mặc định của SDK như GAAMA gốc.
  - `--question-retries 1`: câu nào lỗi thì dựng lại từ đầu.
  - Chỉ nộp tối đa `--procs` câu cùng lúc.
  - `--stop-after-hours`: không bắt đầu câu mới sau mốc giờ này, để kết thúc sạch trước khi Colab ngắt; chạy lại thì tiếp tục, vì mỗi câu xong đã có `build_meta.json` trên Drive.
- Notebook 01: `BUILD_PROCS=12`, `STOP_AFTER_HOURS=10.5`.

**Hạn mức OpenRouter** (theo trang docs/api-reference/limits, đọc 24/12).
- Với model trả phí, OpenRouter không đặt trần RPM/TPM chung. Giới hạn đến từ nhà cung cấp gốc, trả về 429 kèm `provider_code`.
- Tài khoản mới có trần RPM tạm thời theo từng model, kéo dài vài ngày sau lần nạp tiền đầu.
- Còn một "in-flight budget": tổng chi phí của các request đang chạy không được vượt một phần số dư, nếu vượt thì trả 402. Vì vậy nên giữ số dư đủ lớn khi chạy song song.
- Không nói gì riêng về embeddings.
- Ta ghim upstream OpenAI với `allow_fallbacks=false`, nên khi OpenAI trả 429 thì request không được chuyển sang nhà cung cấp khác. Việc này giờ do backoff ở client lo.
- Tải ước tính ở 16 tiến trình là ~5 nghìn token/s (~300 nghìn TPM), thấp hơn nhiều so với hạn mức gpt-4o-mini của OpenAI ở các bậc cao.

**Ước thời gian thực.** Dựa trên 12,62 s/đoạn, với giả định độ trễ không tăng khi chạy song song; cần kiểm lại ở lần chạy đầu bằng cách xem `seconds` trong `build_meta`.

| Tập | Đoạn | Tuần tự | 12 tiến trình | 16 tiến trình | Chi phí dựng |
|---|---|---|---|---|---|
| dev100 | 20.471 | 71,8 h | ~6,5 h, 1 phiên Colab | ~5 h | ~18 USD |
| test400 | 81.623 | 286 h | ~24 h, 3 phiên × 10,5 h | ~18 h, 2 phiên | ~72 USD |

- Thời gian đã cộng thêm phần đuôi, vì mỗi câu mất ~0,7 h và không chia nhỏ được: các đoạn trong một câu phụ thuộc đồ thị đã dựng trước đó.
- Nếu bị ngắt giữa chừng, chỉ mất các câu đang dựng dở, tối đa `procs` × ~0,18 USD.

## 2026-12-24: Thêm chế độ `STAGE="dev"` cho notebook 01 (chưa chạy)

**Mục tiêu.** Dựng 100 câu dev của tập chia theo nhóm (`seed2026_dev100_grouped`) rồi chấm nhánh GAAMA gốc, để có mốc so sánh cho C1/C2 trên dev.

**Cách làm.**
- `STAGE="dev"` dựng `split_dev.json` với `BUILD_PROCS=12` và `STOP_AFTER_HOURS=10.5`. 3 câu pilot đã dựng trong `ltm/s_cleaned__gaama_v1`, nên lần này chỉ còn 97 câu, ước ~17,5 USD và ~6,5 giờ.
- Ô chấm chỉ chạy khi cả 100 câu đã dựng xong. Nếu còn thiếu, ô sẽ báo và yêu cầu chạy lại với cùng RUN_ID.
- Ô chấm lặp qua `ARMS`. Hiện chỉ có `gaama_ppr0.1`: GAAMA gốc theo cấu hình bài báo, có kèm ngày hỏi. C1/C2 sẽ được thêm vào đây sau cờ cấu hình.
- Mỗi nhánh chấm bằng hai giám khảo. **Chỉ số chính là giám khảo chính thức LongMemEval**; giám khảo GAAMA là phụ.
- `results.jsonl` lưu ngữ cảnh truy xuất của từng câu. `summary.json` ghi `judge_agreement`.
- Ô tổng hợp dev ghi `run_summary.json`, gồm thông tin bước dựng, điểm chính thức theo loại câu, điểm GAAMA và mức đồng thuận giữa hai giám khảo.
- Ô tổng hợp pilot giờ chỉ chạy khi `STAGE="pilot"`.

**Lưu ý.** Dev chỉ để chỉnh C1/C2; số báo cáo trong bài lấy trên test pool. Lần chạy đầu cần xem `seconds` trong `build_meta` để kiểm xem độ trễ có tăng khi chạy 12 tiến trình không, và xem RAM Colab có đủ cho 12 tiến trình không.
