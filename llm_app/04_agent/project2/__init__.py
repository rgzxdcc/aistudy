"""project2 包：智能运维与知识助手

把父目录（llm_app/04_agent）加入 sys.path，这样包内模块可以直接
import config / tools / graph_react （复用已有的模型与工具定义）。

运行方式（从 llm_app/04_agent 目录执行）：
    python -m project2.main
    python -m project2.main "磁盘还剩多少？"
"""
import sys
from pathlib import Path

_AGENT_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))