"""04_agent 统一配置：复用仓库根目录 .env，不新建密钥文件"""
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent  # .../aistudy/llm_app/04_agent
ROOT_DIR = Path(os.getenv("AGENT_ROOT_DIR", BASE_DIR.parents[1])).resolve() # .../aistudy

# 显式指定路径
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

# -------------- LLM --------------
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

# -------------- Agent 循环 --------------
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "5"))  # 兜底，防止死循环烧token
TEMPERATURE = 0.0                                   # 不发散，结果可复现

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

def describe() -> str:
    """启动时打印一次，key 打码，方便排查 base_url / 模型名问题"""
    masked = (LLM_API_KEY[:6] + "***") if LLM_API_KEY else "(空)"
    return f"model={LLM_MODEL} base_url={LLM_BASE_URL} api_key={masked} max_steps={MAX_STEPS}"