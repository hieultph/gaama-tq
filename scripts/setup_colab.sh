#!/usr/bin/env bash
# Dựng môi trường GAAMA trên Colab hoặc máy Linux. CHƯA CHẠY THỬ: kiểm tra từng bước.
# Cách dùng: bash scripts/setup_colab.sh <url_fork_cua_ban>
set -euo pipefail

REPO_URL="${1:-https://github.com/swarna-kpaul/gaama.git}"
WORKDIR="${WORKDIR:-$PWD/work}"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

if [ ! -d gaama ]; then
  git clone "$REPO_URL" gaama
fi
cd gaama
python3 --version   # cần >= 3.10
pip install -e ".[dev]"

if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Chưa có OPENAI_API_KEY. Trên Colab: đặt trong Secrets rồi export trước khi chạy." >&2
fi

# Kiểm tra offline
pytest -q || echo "Có test lỗi, xem lại trước khi chạy đánh giá."

# Tuỳ chọn: phục vụ Qwen3-8B bằng vLLM (cần GPU L4 hoặc A100)
# pip install vllm
# python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-8B --port 8000 &
# Sau đó trỏ adapter OpenAI của GAAMA sang http://localhost:8000/v1 (kiểm tra adapters/openai_llm.py có nhận base_url không)

echo "Xong. Bước tiếp: python evals/locomo/run_create_ltm.py (nhớ truyền model gpt-4o-mini)."
