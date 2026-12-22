#!/usr/bin/env bash
# Dựng môi trường GAAMA-TQ trên Colab (terminal) hoặc máy Linux.
# Cách dùng: bash scripts/setup_colab.sh            (chạy từ gốc repo đã clone)
# Notebook notebooks/00_reproduce_gaama_locomo.ipynb tự làm các bước này; script này cho ai muốn chạy tay.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python3 --version   # cần >= 3.10
python3 -m pip install -q -e "./gaama[dev]"

python3 - <<'PY'
import sqlite3, sqlite_vec
c = sqlite3.connect(":memory:"); c.enable_load_extension(True); sqlite_vec.load(c)
print("sqlite-vec", c.execute("select vec_version()").fetchone()[0])
PY

if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Chưa có OPENAI_API_KEY (bỏ qua nếu dùng OpenRouter với OPENROUTER_API_KEY)." >&2
fi

# Test offline (không gọi API)
(cd gaama && python3 -m pytest -q) || echo "Có test lỗi, xem lại trước khi chạy đánh giá."

# Tái lập LoCoMo bằng tay (từ thư mục gaama/). Mặc định --source-db của run_pass1_only.py
# trỏ tới evals/locomo_sdk/... không có trong repo, nên phải truyền đường dẫn DB vừa dựng:
#   python evals/locomo/run_create_ltm.py --llm-model gpt-4o-mini
#   python evals/locomo/run_pass1_only.py --ppr 0.1 --belief on --workers 10 \
#       --source-db evals/locomo/data/ltm/locomo_memory.sqlite --out <thư mục kết quả>
#
# Tuỳ chọn: phục vụ Qwen3-8B bằng vLLM (cần GPU L4 hoặc A100)
#   pip install vllm
#   python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-8B --port 8000 &
#   LLMSettings nhận base_url, trỏ sang http://localhost:8000/v1
#
# Nhà cung cấp: export GAAMA_LLM_PROVIDER=openrouter (cần OPENROUTER_API_KEY); không đặt = OpenAI trực tiếp.

echo "Xong."
