"""统一配置入口：可调参全部集中，默认值保证「无 .env 也能启动」"""
import os
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent  # .../aistudy/llm_app/03_rag
ROOT_DIR = BASE_DIR.parents[1]              # .../aistudy

# 显示指定路径，比 load_dotenv() 靠 cwd 向上搜索更确定
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

def _env(key: str, default: str) -> str:
    return os.getenv(key, default)

def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise RuntimeError(f"环境变量 {key} 必须是整数，当前值：{raw!r}")

# -------------- 路径 --------------
DATA_DIR = Path(_env("RAG_DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = Path(_env("RAG_DB_PATH", str(BASE_DIR / "milvus_rag.db")))
BM25_PKL_PATH = DATA_DIR / "bm25_model.pkl"
CHUNKS_META_PATH = DATA_DIR / "chunks_metadata.json"

# -------------- 向量库与模型 --------------
COLLECTION_NAME = _env("RAG_COLLECTION", "professional_collection")
EMB_MODEL = _env("RAG_EMB_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = _env("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")

# -------------- 检索漏斗 --------------
RECALL_K = _env_int("RAG_RECALL_K", 20)         # 单路宽召回
CANDIDATE_K = _env_int("RAG_CANDIDATE_K", 10)   # RRF 融合后候选
TOP_K = _env_int("RAG_TOP_K", 3)                # 精排后喂 LLM

# -------------- 服务 --------------
MAX_FILE_BYTES = _env_int("RAG_MAX_FILE_MB", 5) * 1024 * 1024
SESSION_MAX_TURNS = _env_int("RAG_SESSION_TURNS", 6)
SESSION_MAX = _env_int("RAG_SESSION_MAX", 200)

# -------------- LLM --------------
LLM_MODEL = _env("LLM_MODEL", "deepseek-flash")
LLM_API_KEY = _env("DEEPSEEK_API_KEY", "ollama")
LLM_BASE_URL = _env("DEEPSEEK_BASE_URL", "http://localhost:11434/v1")

# 启动即校验：漏斗必须单调收敛
if not (RECALL_K >= CANDIDATE_K >= TOP_K):
    raise RuntimeError(
        f"检索漏斗参数非法：RECALL_K({RECALL_K}) >= CANDIDATE_K({CANDIDATE_K}) "
        f">= TOP_K({TOP_K}) 必须成立"
    )