"""Milvus 技术知识库 RAG 服务

- /ask      流式问答（SSE: retrieval / token / citations / done / error）
- /ingest   增量入库（切块 -> 稠密入库 -> BM25 全量重建 -> 热更新）
- /health   健康检查

关键工程约定:
1. 所有异常统一出口：{"error": {"type", "message", "request_id"}}，绝不向客户端泄露堆栈
2. 每个请求分配 request_id, 写入响应头 X-Request-ID，并贯穿所有日志
3. 流式响应开流后无法再改状态码，异常只能走 SSE 的 event:error
"""
import os
# 必须在 import 模型库之前设置，否则 transformers/tokenizer 会尝试联网
os.environ["GRPC_VERBOSITY"] = "ERROR"          # 静默 gRPC fork 日志
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 避免 tokenizers fork 引发 gRPC fork 告警
os.environ["HF_HUB_OFFLINE"] = "1"              # 禁用 HuggingFace Hub 联网检查
os.environ["TRANSFORMERS_OFFLINE"] = "1"        # 禁用 transformers 联网检查

import json
import time
import threading
import uuid, asyncio, logging
import re, shutil, hashlib, tempfile, pickle
from collections import deque
from typing import Iterator

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHttpException
from pydantic import BaseModel, Field
from openai import OpenAI
from pymilvus import MilvusClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import config as C
from advanced_rag_pipeline import AdvancedRAGPipeline, SparseIndexManager
from ingest import parse_markdown_with_hierarchy, tokenize_en

# ================================ 0. 日志 ================================
logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("rag")

# ================================ 1. 业务异常（进阶处理） ================================
# 单独建类：500 是“我写错了”，502 是“上游挂了”， 503 是“还没准备好”
# 状态码区分开，监控才能告警到正确的人
class RagError(Exception):
    """业务异常基类，带HTTP 状态码与机器可读错误码"""
    status:int = 500
    code:str = "internal"

    def __init__(self, message:str) -> None:
        super().__init__(message)
        self.message = message

class UpstreamLLMError(RagError):
    """LLM 服务不可用（网络、鉴权、限流），不是我方逻辑错误"""
    status, code = 502, "upstream_llm"

class IndexNotReadyError(RagError):
    """向量库/稀疏索引未就绪（没跑过 ingest，或文件缺失）"""
    status, code = 503, "index_not_ready"

# ================================ 2. 全局单例（启动一次，常驻复用） ================================
COLLECTION_NAME = C.COLLECTION_NAME
MAX_FILE_BYTES = C.MAX_FILE_BYTES
CHUNKS_META_PATH = C.CHUNKS_META_PATH
BM25_PKL_PATH = C.BM25_PKL_PATH

ingest_lock = threading.Lock()

milvus = MilvusClient(str(C.DB_PATH))
sparse_mgr = SparseIndexManager(str(C.DATA_DIR))
emb_model = SentenceTransformer(C.EMB_MODEL)
reranker = CrossEncoder(C.RERANK_MODEL)
llm_client = OpenAI(api_key=C.LLM_API_KEY, base_url=C.LLM_BASE_URL)

pipeline = AdvancedRAGPipeline(milvus, sparse_mgr, emb_model, reranker, llm_client)

app = FastAPI(title="Milvus 技术知识库 RAG 服务", version="1.0")

logger.info(
    "启动完成 | chunks=%d | collection=%s | emb=%s | funnel=%d→%d→%d",
    len(getattr(sparse_mgr, "chunks", []) or []),
    COLLECTION_NAME, C.EMB_MODEL, C.RECALL_K, C.CANDIDATE_K, C.TOP_K
)

# ================================ 3. 全局异常处理 ================================
def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", "-")

def _err_response(status: int, err_type: str, message: str, 
                    rid: str, code: str | None = None) -> JSONResponse:
    """统一错误响应体：前端只需解析一种结构"""
    payload = {"type": err_type, "message": message, "request_id": rid}
    if code:
        payload["code"] = code
    return JSONResponse(status_code=status, content={"error": payload})

# ① 业务预期错误：保留 4xx 语义，统一格式
@app.exception_handler(StarletteHttpException)
async def handle_http_exception(request: Request, exc: StarletteHttpException):
    # 预期内错误不打 error 级日志，否则真正的故障会被淹没
    logger.info("[%s] HTTP %d %s %s", _rid(request), exc.status_code, request.url.path, exc.detail)
    # 让 type 字段更语义化
    type_map = {404: "NotFound", 405: "MethodNotAllowed", 401: "Unauthorized"}
    err_type = type_map.get(exc.status_code, "BadRequest")
    return _err_response(exc.status_code, err_type, str(exc.detail), _rid(request))

# ② 参数校验失败：把 422 的嵌套数组压成一句话
@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        field = ".".join(str(p) for p in e.get("loc", []) if p != "body")
        details.append(f"{field}: {e.get('msg', '参数非法')}")
    message = ";".join(details) or "请求参数校验失败"
    logger.info("[%s] 422 %s %s", _rid(request), request.url.path, message)
    return _err_response(422, "ValidationError", message, _rid(request))

# ③ 业务异常：语义化状态码 + 错误码
@app.exception_handler(RagError)
async def handle_rag_error(request:Request, exc: RagError):
    logger.warning("[%s] 业务异常 %s: %s", _rid(request), exc.code, exc.message)
    return _err_response(exc.status, type(exc).__name__, exc.message, _rid(request), code=exc.code)

# ④ 兜底：任何未预期异常。被 FastAPI 放到最外层 ServerErrorMiddleWare，可以兜住中间件抛出的异常
@app.exception_handler(Exception)
async def handle_unhandled(request: Request, exc: Exception):
    rid = _rid(request)
    # exc_info=exc 让日志带完整堆栈：用户侧只给摘要 + request_id
    logger.error("[%s] 未捕获异常 %s %s", rid, request.method, request.url.path, exc_info=exc)
    return _err_response(500, type(exc).__name__, "服务器内部错误，请稍后重试", rid)

# ================================ 4. 请求日志与 request_id ================================
@app.middleware("http")
async def request_context(request: Request, call_next):
    """ 为每个请求分配 request_id，记录耗时并回写响应头

    注意：本中间件位于 ServerErrorMiddleware 内层、ExceptionMiddleWare 外层
    - HTTPException 会被内层处理掉，这里看不到异常（看到的是正常 4xx响应）
    - 未预期异常在这里被补货后必须 re-raise，交给外层全部 handler 生成 500
    - StreamingResponse 的耗时不在这里统计（call_next 只等到响应头就返回），
      真实流耗时在 generator 的 finally 里记录
    """
    rid = uuid.uuid4().hex[:8]
    request.state.request_id = rid
    t0 = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        # 这里只记“摘要”，堆栈交给全局 handler，避免统一异常打两遍堆栈
        logger.error("[%s] %s %s 失败（%.0fms）",
                     rid, request.method, request.url.path,
                     (time.perf_counter() - t0) * 1000)
        raise

    response.headers["X-Request-ID"] = rid
    logger.info("[%s] %s %s -> %d  %.0fms",
                rid, request.method, request.url.path, response.status_code,
                (time.perf_counter() - t0) * 1000)
    return response

# ================================ 5. SSE 帧构造 ================================
def sse(event:str, data) -> str:
    """ 把一条消息序列化为 SSE 文本帧

    - data中不允许有换行，否则会被客户端切成两条消息，所以统一走 json.dumps
    - 结尾必须是 \n\n(空行 = 一帧结束)，少一个客户端就一直等
    """
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"

# ================================ 6. 会话历史（进程内，滑动窗口） ================================
class SessionStore:
    """session_id->最近 max_turns 轮（user, assistant）

    只做生成侧的上下文，不参与检索 Query（否则上轮实体污染本轮召回）
    """
    def __init__(self, max_turns:int=6, max_sessions:int=200) -> None:
        self._data:dict[str, deque] = {}
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
    
    def get(self, session_id:str) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._data.get(session_id, ()))

    def append(self, session_id:str, user:str, assistant:str) -> None:
        with self._lock:
            dq = self._data.get(session_id)
            if dq is None:
                if len(self._data) >= self._max_sessions:
                    self._data.pop(next(iter(self._data)))
                dq = deque(maxlen=self._max_turns)
                self._data[session_id] = dq
            dq.append((user, assistant))

session_store = SessionStore(
    max_turns=C.SESSION_MAX_TURNS,
    max_sessions=C.SESSION_MAX
)

# ================================ 7. 请求/响应模型 ================================
class AskRequest(BaseModel):
    query:str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="anonymous")
    top_k:int = Field(default=C.TOP_K, ge=1, le=10)

class IngestResponse(BaseModel):
    doc_id:str
    action:str
    chunks_added:int
    chunks_removed:int
    total_chunks:int
    rebuild_ms:int
    elapsed_ms:int

# ================================ 8. Prompt 组装 ================================
def build_context(final_chunks: list[dict]) -> str:
    blocks = []
    for i, chunk in enumerate(final_chunks, start=1):
        meta = chunk["metadata"]
        blocks.append(
            f"【参考文档 {i}】[ID: {chunk['id']} | 路径： {meta.get('breadcrumb', '')}]\n"
            f"{meta.get('raw_content', meta.get('content', ''))}"
        )
    return "\n\n".join(blocks)

def build_history_block(history: list[tuple[str, str]]) -> str:
    if not history:
        return ""
    lines = []
    for user_q, assistant_a in history:
        lines.append(f"用户：{user_q}")
        lines.append(f"助手：{assistant_a[:200]}") # 截断，防历史吃掉上下文预算
    return "【最近对话】\n" + "\n".join(lines) + "\n\n"

def build_prompt(query:str, history: list[tuple[str, str]], final_chunks: list[dict]) -> str:
    return f"""{build_history_block(history)}基于以下参考资料回答问题。如果提供的上下文中未包含答案所需的信息，请明确回答‘知识库中未找到相关信息’，严禁自由发挥或推测。
    在回答的每一个关键陈述或结论句末，必须标注所参考的文档ID，如...需调大 efConstruction 参数... from [reference_index#c005]

    【参考资料】：
    {build_context(final_chunks)}

    【用户问题】：
    {query}

    【回答】："""

# ================================ 9. 流式生成 ================================
def stream_llm(prompt: str)->Iterator[str]:
    """逐 token 产出 LLM 输出
    
    调用失败统一包成 UpstreamLLMError (502)，让监控能区分“上游故障”与“我方 bug”
    """
    try:
        stream = llm_client.chat.completions.create(
            model = C.LLM_MODEL,
            messages=[
                {"role":"system", "content":"你是一个专业、严谨的 Milvus 技术架构专家"},
                {"role":"user", "content":prompt}
            ],
            stream = True,
            temperature=0,
            extra_body={"thinking": {"type":"disabled"}}
        )
    except Exception as e:
        raise UpstreamLLMError(f"LLM 调用失败：{type(e).__name__}") from e

    for delta in stream:
        piece = delta.choices[0].delta.content if delta.choices else None
        if piece:
            yield piece

# ================================ 10. 检索（开流前完成） ================================
def retrieve(query: str, top_k: int) -> tuple[list[dict], dict]:
    """完整检索链路：重写->混合检索->RRF->重排

    在开流之前调用：此处抛异常时还没写任何字节，可以直接返回 5xx，
    客户端拿到的是干净的错误 JSON，而不是半截流
    """
    if not getattr(sparse_mgr, "chunks", None):
        raise IndexNotReadyError("索引未就绪，请先执行 python ingest.py 完成初始入库")

    t0 = time.perf_counter()
    queries = [query] + list(pipeline.rewrite_query(query))
    candidates = pipeline.hybrid_search(queries, recall_k=C.RECALL_K, candidate_k=C.CANDIDATE_K)
    final_chunks = pipeline.rerank(query, candidates, top_k=top_k)

    meta = {
        "chunks": len(final_chunks),
        "queries": len(queries),
        "recall_k": C.RECALL_K,
        "candidate_k": C.CANDIDATE_K,
        "top_k": top_k,
        "retrieval_ms": round((time.perf_counter() - t0) * 1000)
    }
    return final_chunks, meta


# ================================ 11. /ask ================================
@app.post("/ask")
# 提问：此处为什么不使用 async def？
def ask(req:AskRequest, request:Request):
    rid = _rid(request)
    history = session_store.get(req.session_id)
    
    # -------------- A. 开流前：所有可能失败的事都做完 --------------
    final_chunks, retr_meta = retrieve(req.query, req.top_k)
    prompt = build_prompt(req.query, history, final_chunks) if final_chunks else None

    def event_stream() -> Iterator[str]:
        t0 = time.perf_counter()
        full_answer = ""
        try:
            yield sse("retrieval", retr_meta)

            # 空召回：直接拒答,不给 LLM 编造机会
            if not final_chunks:
                msg = "知识库中未找到相关信息"
                yield sse("token", {"t":msg})
                yield sse("citations", [])
                yield sse("done", {"total_ms": 0, "chars": len(msg), "citations": 0})
                session_store.append(req.session_id, req.query, msg)
                return

            # -------------- B. 流式生成 --------------
            for piece in stream_llm(prompt):
                full_answer += piece
                yield sse("token", {"t": piece})

            # -------------- C. 流结束后解析引用 --------------
            citations = pipeline.extract_citations(full_answer, final_chunks)
            yield sse("citations", citations)

            # -------------- D. 落历史--------------
            session_store.append(req.session_id, req.query, full_answer)

            yield sse("done", {
                "total_ms": round((time.perf_counter() - t0) * 1000),
                "chars":len(full_answer),
                "citations":len(citations)
            })        
        except GeneratorExit:
            # 客户端提前断开：静默收尾，不写历史，不刷日志噪音
            logger.info("[%s] 客户端断开 chars=%d", rid, len(full_answer))
            raise

        except asyncio.CancelledError:
            # 服务端取消（anyio 取消作用域）。必须 re-raise，吞掉会破坏结构化并发
            logger.info("[%s] 流被取消 chars=%d", rid, len(full_answer))
            raise
        
        except RagError as e:
            logger.warning("[%s] 流内业务异常 %s: %s", rid, e.code, e.message)
            yield sse("error", {"code": e.code, "msg":e.message})

        except Exception as e:
            # 已开流，状态码锁死在 200，只能通过 SSE 告知前端
            logger.error("[%s] 流内异常", rid, exc_info=e)
            yield sse("error", {"code": "internal", "msg": f"{type(e).__name__}: {e}"})

        finally:
            # 唯一能拿到"流真实总耗时"的地方（中间件只统计到响应头）
            logger.info("[%s] /ask 结束 %.0fms chars=%d",
                        rid, (time.perf_counter() - t0) * 1000, len(full_answer))

    return StreamingResponse(
        event_stream(),
        media_type = "text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "x-Accel-Buffering": "no",
            "X-Request-ID": rid
        }
    )


# ================================ 12. /ingest：增量入库 ================================
# -------------- 12.1 原子写盘（先写.tmp 再 os.replace, 防止写一半崩溃毁掉索引）--------------
def _dump_json_atomic(path:str, obj) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def _dump_pickle_atomic(path:str, obj) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)

# -------------- 12.2 文件名 -> 安全 doc_id --------------
def _to_doc_id(filename: str) -> str:
    """把上传文件名转成可安全拼进 Milvus filter 表达式的 doc_id
    
    只保留 [A-Za-z0-9_-]，其余（中文、空格、引号、斜杠）折叠成下划线，
    从跟上杜绝 'id like "...{doc_id}..."' 的表达式注入
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return safe or hashlib.md5(stem.encode("utf-8")).hexdigest()[:10]

# -------------- 12.3 接口本体 --------------
@app.post("/ingest", response_model=IngestResponse)
def ingest(file:UploadFile = File(...)):
    """上传/覆盖一篇 .md文档： 切块 -> 稠密入库 -> 重建稀疏 -> 热更新"""
    t0 = time.perf_counter()

    # ============ 阶段A：校验 ============
    if not file.filename or not file.filename.lower().endswith(".md"):
        raise HTTPException(400, "仅支持 .md 文件")
    
    raw = file.file.read()
    if not raw:
        raise HTTPException(400, "文件内容为空")
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(413, f"文件超过上限 {MAX_FILE_BYTES // 1024 // 1024}MB")

    text = raw.decode("utf-8", errors="ignore")
    if not text.strip():
        raise HTTPException(400, "解码后内容为空，请确认是 UTF-8 编码的 Markdown")
    
    doc_id = _to_doc_id(file.filename)

    # 用临时目录 + 净化后的文件名落盘
    tmp_dir = tempfile.mkdtemp(prefix="ingest_")
    tmp_path = os.path.join(tmp_dir, f"{doc_id}.md")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)

    try:
        # ============ 阶段 B：切块 ============
        new_chunks = parse_markdown_with_hierarchy(text, tmp_path)
        if not new_chunks:
            raise HTTPException(400, "切块结果为空，请检查文档结构")
        for c in new_chunks:
            c["source_filename"] = file.filename    # 溯源展示使用

        # ============ 阶段 C：串行化写入 ============
        if not ingest_lock.acquire(blocking=False):
            raise HTTPException(409, "已有入库任务在执行，请稍后重试")
        try:
            # C1.找同 doc_id 的旧块（重复上传，按覆盖处理）
            old_rows = milvus.query(
                collection_name=COLLECTION_NAME,
                filter = f"id like '{doc_id}#c%'",
                output_fields=["id"],
                limit=10000
            )
            old_ids = [r["id"] for r in old_rows]
            action = "replaced" if old_ids else "created"

            # C2.稠密侧：先删旧，再插新（若编码失败不会破坏任何数据）
            vectors = emb_model.encode([c["content"] for c in new_chunks])
            rows = [{"id": c["chunk_id"], "vector":v, "text":c["content"], "meta": c}
                for v, c in zip(vectors, new_chunks)]
            if old_ids:
                milvus.delete(collection_name=COLLECTION_NAME, ids=old_ids)
            milvus.insert(COLLECTION_NAME, rows)
            try:
                milvus.flush(COLLECTION_NAME) # 落盘,更新
            except Exception:
                pass

            # C3.更新”真相源“：剔除同 doc_id 旧块，追加新块
            with open(CHUNKS_META_PATH, "r", encoding="utf-8") as f:
                all_chunks = json.load(f)
            all_chunks = [c for c in all_chunks if c.get("doc_id") != doc_id] + new_chunks
            _dump_json_atomic(CHUNKS_META_PATH, all_chunks)

            # C4.稀疏测：全量重建
            t_bm25 = time.perf_counter()
            bm25 = BM25Okapi([tokenize_en(c["content"]) for c in all_chunks])
            _dump_pickle_atomic(BM25_PKL_PATH, bm25)
            rebuild_ms = round((time.perf_counter() - t_bm25) * 1000)

            # C5.热更新：正在服务的 /ask 立刻用上新索引
            sparse_mgr.reload()

        finally:
            ingest_lock.release()
    
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True) # 无论成败都清临时目录

    return IngestResponse(
        doc_id=doc_id,
        action=action,
        chunks_added=len(new_chunks),
        chunks_removed=len(old_ids),
        total_chunks = len(all_chunks),
        rebuild_ms=rebuild_ms,
        elapsed_ms=round((time.perf_counter() - t0) * 1000)
    )

# ================================ 13. /health ================================
@app.get("/health")
def health():
    """压测/演示前先确认索引正确加载"""
    chunks = len(getattr(sparse_mgr, "chunks", []) or [])
    return {
        "status": "ok" if chunks > 0 else "degraded",
        "chunks": chunks,
        "collection": COLLECTION_NAME,
        "emb_model": C.EMB_MODEL,
        "rerank_model": C.RERANK_MODEL,
        "llm_model": C.LLM_MODEL,
        "retrieval_funnel": [C.RECALL_K, C.CANDIDATE_K, C.TOP_K]
    }