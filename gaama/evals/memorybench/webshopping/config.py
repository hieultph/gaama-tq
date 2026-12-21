"""
Default configurations for MemoryBench WebShopping evaluation.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_FILE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FILE_DIR.parent.parent.parent.parent  # webshopping -> memorybench -> evals -> gaama -> agentic-memory
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gaama.core import RetrievalBudget  # noqa: E402

# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------
AGENT_ID = "agent-memorybench-ws"
USER_ID = "memorybench-ws"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATA_PATH = _FILE_DIR / "data" / "data.jsonl"
DOMAINS = ["baking", "beauty", "electronics", "grocery", "home"]

# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
DATA_DIR = _FILE_DIR / "data" / "ltm"
DB_NAME = "memorybench_ws.sqlite"

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
BUDGET = RetrievalBudget(
    max_facts=40,
    max_reflections=5,
    max_episodes=60,
)
PPR_WEIGHT = 0.1
SIM_WEIGHT = 1.0
MAX_MEMORY_WORDS = 1000

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
LLM_MODEL = "gpt-4o-mini"
EVAL_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
MAX_WORKERS = 10

# Routing. Defaults keep the historical behaviour (direct OpenAI, OPENAI_API_KEY);
# set GAAMA_LLM_PROVIDER=openrouter to send the same models through OpenRouter.
# Embeddings follow chat unless routed separately. api_key_env=None lets the
# provider registry pick its own default variable.
LLM_PROVIDER = os.environ.get("GAAMA_LLM_PROVIDER", "openai")
EMBEDDING_PROVIDER = os.environ.get("GAAMA_EMBEDDING_PROVIDER", LLM_PROVIDER)
LLM_API_KEY_ENV = os.environ.get("GAAMA_LLM_API_KEY_ENV") or None
EMBEDDING_API_KEY_ENV = os.environ.get("GAAMA_EMBEDDING_API_KEY_ENV") or None
