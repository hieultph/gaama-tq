# GAAMA: bài gốc, đọc kỹ

- Bài: "GAAMA: Graph Augmented Associative Memory for Agents", arXiv 2603.27910 (đọc bản HTML mới nhất ngày 17/12/2026). Tác giả: Paul, Sharma, Sareen (Nagarro).
- Mã: https://github.com/swarna-kpaul/gaama (MIT).

## Cách xây bộ nhớ

- Mỗi lượt hội thoại là một nút **episode**, nối nhau bằng cạnh NEXT.
- Lượt LLM thứ nhất rút **fact** (kèm độ tin, belief) và **concept** chủ đề.
- Lượt LLM thứ hai tổng hợp **reflection**.
- 5 loại cạnh, trọng số cố định 0,8 hoặc 0,5. Không có nút thực thể hay người.
- Lưu trong SQLite (`adapters/sqlite_memory.py`, `sqlite_vector.py`). Nhúng: text-embedding-3-small (1536 chiều).

## Cách truy xuất (không gọi LLM)

1. Lấy k = 40 nút gần nhất làm hạt giống (KNN).
2. Mở rộng độ sâu 2.
3. Chạy Personalized PageRank, α = 0,6.
4. Điểm nút: b(n) × (0,1 × PPR + 1,0 × độ tương đồng), b(n) là belief.
5. Đóng gói: tối đa 60 fact, 20 reflection, 80 episode, trong 1.000 từ.

Tham số bài báo nằm ở `gaama/evals/locomo/config.py`. Belief bật mặc định; tắt bằng `GAAMA_USE_NODE_BELIEF=0`. Bản ablation trong bài chạy với belief tắt.

## Kết quả (LoCoMo-10, 1.540 câu không tính câu đối kháng, giám khảo GPT-4o-mini, fractional reward)

| Hệ | Tổng | Nhiều bước | Thời gian | Miền mở | Một bước |
|---|---|---|---|---|---|
| GAAMA | 79,1 | 72,4 | 74,3 | 47,0 | 86,8 |
| GAAMA + GRAFT | 79,4 | | | | |
| HippoRAG 2 | 78,2 | | | | |
| Semantic-only (bỏ đồ thị) | 77,8 | | | | |
| Đồ thị thực thể | 76,1 | | | | |
| RAG | 74,9 | | | | |
| Mem0 | 68,6 | | | | |
| MAGMA | 66,5 | | | | |
| A-Mem | 61,7 | | | | |

- Đồ thị góp +1,3 so với semantic-only (khoảng tin cậy 0,2 đến 2,3).
- MemoryArena trung bình: GAAMA 62,6; HippoRAG 2 61,2.
- Kiểm định trong bài: bootstrap ghép cặp, kiểm định t theo 10 hội thoại.
- Cảnh báo: một bản cũ của bài có số khác (A-Mem 47,2, HippoRAG 69,9, Mem0 62,1). Dùng số bản mới ở bảng trên.

## GRAFT

Bước sửa đồ thị bằng tác tử ReAct, ghi ngược fact. Tăng 0,3 điểm toàn bộ; trong 40 fact ghi thêm chỉ 22 fact khớp đáp án. Không nằm trong phạm vi GAAMA-TQ.

## Việc tương lai tác giả tự nêu (đây là chỗ GAAMA-TQ bám vào)

1. Học trọng số theo loại câu hỏi hoặc từ phản hồi.
2. Bộ dựng ngữ cảnh chọn fact hay episode. → **C1**
3. Kiểm chứng mạnh hơn cho GRAFT.
4. Gộp fact mâu thuẫn hoặc lỗi thời, cập nhật đồ thị tăng dần. → **C2**

Ngoài ra bài chỉ dùng một họ LLM (GPT-4o-mini) và chưa chạy LongMemEval.

## Lệnh có sẵn trong repo (theo README)

```bash
pip install -e .            # hoặc pip install -e ".[dev]" để có pytest
python evals/locomo/run_create_ltm.py
python evals/locomo/run_eval.py
python evals/locomo/run_pass1_only.py --ppr 0.1 --workers 10
python evals/locomo/run_pass1_only.py --ppr 0.0 --workers 10
python evals/locomo/run_pass1_only.py --semantic-only --workers 10
python evals/locomo/run_pass1_only.py --ppr 0.1 --belief off
python evals/locomo/compare_pass1_arms.py <arm_a_dir> <arm_b_dir> --label-a semantic --label-b ppr
python evals/locomo/run_graft_react.py --sample all --procs 5 --relax-dedup --paraphrase 3
python evals/locomo/baselines/run_mem0_locomo_parity.py
python evals/locomo/baselines/compare_systems.py
python evals/memorybench/group_travel/run_capped_budget.py --output my_run
python evals/memorybench/progressive_search/run_capped_budget.py --output my_run
python evals/memorybench/webshopping/run_capped_budget.py --output my_run
GAAMA_SMOKE_DB=/path/to/graph.sqlite python evals/smoke_test.py
```

## Các tệp sẽ sửa

- `services/ltm_creator.py`, `services/llm_extractors.py`, `prompts/`: C2 (thêm trường thời gian, dò mâu thuẫn khi lưu).
- `services/ltm_retriever.py`, `core/types.py` (MemoryPack, RetrievalBudget): C1 (chính sách đóng gói), C2 (hạ điểm fact hết hiệu lực).
- `services/pagerank.py`: có thể thêm cạnh SUPERSEDES.
- `config/settings.py`: thêm cờ `context_policy`, `temporal`.
- `adapters/openai_llm.py`: kiểm tra `base_url` cho vLLM.
