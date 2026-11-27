# Milvus 技术知识库 RAG 服务

面向 Milvus 运维/开发场景的垂直领域问答服务，解决一个具体问题：\
**官方文档 57 篇、上千个章节，工程师排查一个参数或报错时既搜不准也读不完。**

本服务把文档切块入库，用「查询重写 + 稠密/稀疏双路召回 + RRF 融合 + Cross-Encoder 精排」取回最相关的 3 个片段，再由 LLM 严格基于这 3 个片段作答，**每句结论都标注原文出处**，检索不到时明确拒答。

全部检索与生成链路**纯手写**，不依赖 LangChain / LlamaIndex —— 每一环的参数与算法都可控可调。

| 指标 | 当前值 |
|---|---|
| 语料规模 | 57 篇官方文档 / 1065 个语义块 |
| 向量维度 | 384（`BAAI/bge-small-en-v1.5`） |
| 检索漏斗 | 单路宽召回 20 → RRF 融合 10 → 精排 3 |
| 首字节延迟 | 检索 ~1.7s（含一次 LLM 查询重写）+ 生成流式输出 |
| 接口数 | 3（`/ask` `/ingest` `/health`） |

## 目录结构

```text
llm_app/03_rag/
├── server.py                  # 【生产入口】FastAPI 服务：/ask /ingest /health
│                              #   含全局异常处理、request_id 中间件、SSE 帧构造
├── config.py                  # 【配置】所有可调参数集中于此，默认值保证无 .env 也能启动
├── advanced_rag_pipeline.py   # 【核心】AdvancedRAGPipeline 类 + SparseIndexManager 单例
│                              #   查询重写 / 双路检索 / RRF / 精排 / 引用提取
├── ingest.py                  # 【离线入库】文档清洗、层级切块、Milvus 建库、BM25 落盘
│                              #   parse_markdown_with_hierarchy / tokenize_en
├── eval_test.py               # 【压测】10 个业务用例的端到端批量评测（耗时/漏斗/溯源/意图）
├── test_client.py             # 【调试】SSE 客户端，把事件流解析成"用户视角"输出
│
├── ── 以下是 10.09–10.14 的单点学习脚本，保留作算法对照，服务不依赖 ──
├── chunking.py                # 递归标点切块（后被 ingest.py 的层级切块取代）
├── embedding.py               # BGE 编码 + 手写余弦 Top-k
├── vector_store.py            # Milvus Lite 建表与入库
├── pipeline.py                # 最早的端到端问答闭环
├── query_rewrite.py           # 查询重写（多角度扩写 + 去重融合）
├── hybrid_search.py           # BM25 + 稠密检索 + 手写 RRF
├── rerank.py                  # Cross-Encoder 两阶段精排
├── doc_texts.md               # 学习阶段的中文测试语料
│
├── data/                                  # 数据产物（.gitignore，不入库）
│   ├── milvus_docs/                       # 57 篇源文档（Milvus 官方 2.4.x 精选）
│   ├── bm25_model.pkl                     # 序列化的 BM25Okapi（离线构建，在线秒加载）
│   └── chunks_metadata.json               # 全量块的"真相源"：正文 + 元数据 + 面包屑
│
└── milvus_rag.db/                         # Milvus Lite 单文件数据库（.gitignore，不入库）
    └── collections/professional_collection/   # 稠密向量集合（id + vector + text + meta）
```

## 架构

Ask 链路

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant S as FastAPI
    participant P as Pipeline
    participant M as Milvus/BM25
    participant L as LLM
    C->>S: POST /ask {query, session_id, top_k}
    S->>P: rewrite_query → 4 条 query
    P->>M: dense(bge) ∥ sparse(bm25)，各 recall_k=20
    M-->>P: 两路候选
    P->>P: RRF 融合 → candidate_k=10
    P->>P: CrossEncoder 精排 → top_k=3
    S-->>C: event: retrieval
    S->>L: stream chat.completions（上下文+防幻觉约束）
    L-->>S: token...
    S-->>C: event: token × N
    S->>P: extract_citations(完整回答)
    S-->>C: event: citations
    S-->>C: event: done
```

Ingest 链路

```mermaid
flowchart LR
    A["POST /ingest<br/>.md"] --> B["校验<br/>后缀 / 5MB / UTF-8"]
    B --> C["落临时文件<br/>净化为 doc_id"]
    C --> D["层级切块<br/>面包屑注入"]
    D --> E{"doc_id<br/>已存在？"}
    E -- 是 --> F["删旧块<br/>id like 'doc_id#c%'"]
    E -- 否 --> G["bge-small-en<br/>编码 384 维"]
    F --> G
    G --> H[("Milvus<br/>插入")]
    H --> I["合并 metadata<br/>原子写 tmp→replace"]
    I --> J["BM25 全量重建<br/>IDF 全局，无法增量"]
    J --> K["reload<br/>热更新，无需重启"]
```

## 快速开始
```bash
# 1. 配置（密钥不入库；.env 已在 .gitignore）
cp .env.example .env        # 需要填入 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL

# 2. 依赖（venv 由 uv 创建，内部无 pip）
uv pip install --python /Users/xuwen/Documents/dcc_study/aistudy/.venv/bin/python \
    fastapi uvicorn pymilvus milvus-lite sentence-transformers rank-bm25 python-multipart

# 3. 首次全量入库（57 → 1065 块，约 2~3 分钟）
python -c "import ingest; ingest.process_data_ingest()"

# 4. 启动
uvicorn server:app --host 127.0.0.1 --port 8000
```
> ⚠️ **`milvus-lite` 是进程级排他锁**：服务运行时，任何第二进程（入库脚本、评测脚本、
> 调试脚本）都无法打开同一个库。跑离线脚本前先停服务。

## 接口

### `POST /ask` —— 流式问答（SSE）

请求：
```json
{"query": "HNSW 的 efConstruction 有什么作用", "session_id":"s1", "top_k":3}
```
响应为 `text/event-stream`，事件序列：

| SSE 事件 | 负载 | 触发时机   |
| --- | --- | --- |
| `retrieval` | `{chunks, queries, recall_k, candidate_k, top_k, retrieval_ms}`| 检索完成、开流的第一帧 |
| `token` | `{t}` | 每生成一个文本片段 |
| `citations` | `[{chunk_id, doc_id, title, breadcrumb, snippet}]` | **流结束后**统一解析 |
| `done` | `{total_ms, chars, citations}` | 正常结束 |
| `error` | `{code, msg}` | 开流后的任意失败 |

示例（`curl -N`）：

```text
event: retrieval
data: {"chunks":3,"queries":4,"recall_k":20,"candidate_k":10,"top_k":3,"retrieval_ms":1706}

event: token
data: {"t": "efConstruction"}

event: citations
data: [{"chunk_id":"reference_index#c005","breadcrumb":"In-memory Index > ANNS vector indexes > HNSW"}]

event: done
data: {"total_ms":2870,"chars":218,"citations":1}
```

设计要点：**引用解析必须等流结束**，因为 `[reference_index#c005]` 这类标记可能被 token 边界切成两半（`[reference_index#c00]` + `5`），提前正则一定漏。

### `POST /ingest` —— 增量入库

`multipart/form-data`，字段名 `file`，仅支持 `.md`，上限 5MB。

```bash
curl -X POST http://127.0.0.1:8000/ingest -F "file=@api_smoke.md"
```

| 字段 | 说明 |
|---|---|
| `doc_id` | 由文件名净化得到（仅 `[A-Za-z0-9_-]`），同时作为 `chunk_id` 前缀 |
| `action` | `created`（新文档）/ `replaced`（同名覆盖，旧块先删） |
| `chunks_added` | 本次新增块数 |
| `chunks_removed` | 被覆盖掉的旧块数 |
| `total_chunks` | 全库当前块数（覆盖时**不应增长**） |
| `rebuild_ms` | BM25 全量重建耗时（1065 块约 95ms） |
| `elapsed_ms` | 接口总耗时（含编码） |

设计要点：入库后调用 `SparseIndexManager.reload()` 热更新，**无需重启服务**即可被 `/ask` 检索到。

### `GET /health` —— 健康检查

压测、演示、部署后自检的第一步，确认“起来了”而且“索引加载正确”。

```bash
curl -s http://127.0.0.1:8000/health
```
| 字段 | 含义 | 正常值 |
|---|---|---|
| `status` | 总状态 | `ok`（有数据）/ `degraded`（索引为空） |
| `chunks` | 已加载的块数 | **1065** |
| `collection` | 使用的集合名 | `professional_collection` |
| `emb_model` | 稠密编码模型 | `BAAI/bge-small-en-v1.5` |
| `rerank_model` | 精排模型 | `BAAI/bge-reranker-base` |
| `llm_model` | 生成模型 | `deepseek-flash` |
| `retrieval_funnel` | 三段漏斗参数 | `[20, 10, 3]` |

```json
{"status":"ok","chunks":1065,"collection":"professional_collection",
 "emb_model":"BAAI/bge-small-en-v1.5","rerank_model":"BAAI/bge-reranker-base",
 "llm_model":"deepseek-flash","retrieval_funnel":[20,10,3]}
```

这个接口的价值在**排障**：`chunks=0` 说明 `data/` 路径错了或没跑过初始入库， `collection` 不对说明读到了早期实验的残留集合 —— 比翻日志快得多。 

#### 统一错误格式
所有异常出口 (4xx / 5xx)都是同一接口，前端只需解析一种：

```json
{"error": {"type": "ValidationError", "message": "query: String should have at least 1 character", "request_id": "524c0d2f"}}
```

| 状态码 | type | 场景 |
|---|---|---|
| 400 | `BadRequest` | 非 .md / 空文件 / 切块为空 |
| 404 / 405 | `NotFound` / `MethodNotAllowed` | 路径或方法不对 |
| 409 | `BadRequest` | 已有入库任务在跑 |
| 413 | `BadRequest` | 文件超限 |
| 422 | `ValidationError` | 参数校验失败 |
| 502 | `UpstreamLLMError` | LLM 服务不可用 |
| 503 | `IndexNotReadyError` | 索引未就绪 |
| 500 | `<异常类名>` | 未预期异常（**堆栈只进服务端日志**） |

## 关键设计决策

| 决策 | 理由 | 代价 |
|---|---|---|
| 纯手写 pipeline，不用 LangChain | 每一环可控可调：能讲清 RRF 公式与 IDF 变化 | 开发慢，无生态现成组件 |
| 切块时注入标题面包屑 | 子块脱离章节后语义丢失， `[In-memory Index > HNSW]` 让短片段可被检索命中 | 块内容变长，占用少量上下文预算 |
| BM25 全量重建，不做增量 | IDF 是全局量，加文档后所有老块分数都变 | 单次重建 ~95ms，随块数线性增长 |
| 精排只对 10 个候选打分 | Cross-Encoder 需 query-doc 拼接后送入 Transformer，无法预计算 | 宽召回阶段丢掉的答案救不回来 |
| SSE 而非 WebSocket | 单向推送足够；普通 HTTP、穿网关无障碍 |  不能中途接收用户打断 |
| 进程内 Session（deque） | 本地项目零依赖 | 重启丢历史，不能多 worker |
| 引用解析放在流结束后 | 标记可能被 token 边界打断 | 引用卡片要等最后才出现 |

## 已知限制

- **单进程**：Session 存在内存里， `--workers 2` 会导致多轮对话随机失忆
- **入库串行**：`/ingest` 持全局锁，并发上传返回 409（BM25 重建不能并发）
- **BM25 重建是全量的**：块数超过 5 万需换 Tantivy / Elasticsearch，或改用 Sparse Vector
- **离线脚本与服务互斥**：`milvus-lite` 排他锁，同一时刻只能一个进程持有 
- **`milvus_rag.db/collections/` 下有早期实验残留集合 `rag_collection`**，当前服务只用 `professional_collection`；清理时请注意区分
- **无超时控制**：LLM 卡住不返回时 `/ask` 会一直挂着占用线程池

## RAG 面试问答

**Q1. 分块为什么不能只按固定长度切？保留标题层级有什么用？**

固定长度切块会把语义边界切断——一个参数说明可能前半句在上一块、后半句在下一块，
单独任何一块都不完整。更致命的是**子块失去上下文**：`efConstruction: 默认 360` 这种短片段
脱离「In-memory Index > HNSW」这个标题后，向量化出来几乎无法被技术问题命中。
我们的做法是**状态机扫行**：遇到 `#/##/###` 就作为自然切分点并更新层级栈，同时在每个块的
正文前注入面包屑 `[In-memory Index > ANNS vector indexes > HNSW]`。另外用 `in_code_block`
标志保护 ``` 代码块绝不断开——配置示例被切一半是最难排查的脏数据。

**Q2. 为什么需要混合检索？向量检索和 BM25 各自的盲区在哪？**

向量检索擅长语义近似，但对**精确专名和参数**不敏感：`efConstruction` 和 `efSearch` 在
嵌入空间里方向非常接近，容易召回错的那个。BM25 正相反，专名、缩写、错误码一次就能命中，
但不懂同义改写（"写入慢" 查不到 "insert latency"）。所以两路各召回 20 个：稠密路负责
"用户说得不准确也能找到"，稀疏路负责"术语必须精准命中"。**技术文档语料里专名密度极高，
这是混合检索收益最大的场景** —— 纯向量方案在我们的评测里 Context Precision 明显偏低。

**Q3. RRF 为什么用倒数排名相加，而不是把两路分数加权求和？**

因为**两路分数不可比**。向量相似度是余弦值（0~1 之间，实际集中在 0.5~0.8），BM25 是无上界
的实数（几分到几十）。直接加权必须先归一化，而归一化本身就要引入假设，且对分布敏感——
一个新文档进来分数分布就变了。RRF 只用**排名**不用分数：`score = Σ 1/(k + rank)`，k 取 60。
它把所有信息压缩成"在第几名"，天然免疫量纲问题。k=60 的作用是**压制头部**：第一名贡献
1/61≈0.0164，第十名 1/70≈0.0143，差距只有 13%，避免某一路的单一结果垄断最终排名。

**Q4. 既然 Cross-Encoder 精度更高，为什么不直接用它检索全量文档？**

算不起。Cross-Encoder 把 `[query, doc]` 拼成一个序列送进 Transformer，让两者在 token 级别
做全交叉注意力——**没有任何东西可以预计算**。Bi-Encoder（稠密检索）可以把 1065 个文档
预先编码成向量存起来，查询时只算一次 query 向量再做内积。前者是 O(N) 次 Transformer 前向，
后者是 1 次前向 + N 次点积。所以正确用法是两阶段：Bi-Encoder/BM25 宽召回 20 个候选 →
Cross-Encoder 只对这 20 个精排 → 取 3 个。**精度用在刀刃上，成本才可控**。

**Q5. 检索漏斗 20 → 10 → 3 是怎么定的？调大会怎样？**

三段各有职责：`recall_k=20` 是单路宽召回上限（宁可多召回，别漏掉正确答案）；
`candidate_k=10` 是 RRF 融合后进入精排的候选数（Cross-Encoder 的成本就在这里，10 个是
精度与延迟的平衡点）；`top_k=3` 是喂给 LLM 的最终片段数（再多会稀释注意力，也会挤占
上下文预算）。调大的代价很具体：`recall_k` 变大 → 检索延迟线性上涨；`candidate_k` 变大 →
精排延迟线性上涨（20 个候选约翻倍）；`top_k` 变大 → LLM 输入变长、生成变慢，且注意力被
噪音分散。我们 10.17 的压测就是在这个三维里找平衡。

**Q6. 引用溯源是怎么实现的？怎么防止模型编造不存在的出处？**

三步：① **给模型可引用的 ID**——注入上下文时每块都带显式标签
`【参考文档 1】[ID: reference_index#c005 | 路径: In-memory Index > HNSW]`，
ID 由 `doc_id#c序号` 构成，全局唯一；② **Prompt 强制格式**——
"每个关键陈述句末必须标注 `[reference_index#c005]`"；③ **后置校验**——
流结束后用正则 `\[([a-zA-Z0-9_\-.]+#c\d+)\]` 提取所有 ID，再和本轮实际检索到的块做交集。
**不在交集里的 ID 一律丢弃并打日志告警**（这就是模型编造引用的证据）。
之所以放在流结束后而不是边流边解析，是因为 ID 可能被 token 边界切成两半。

**Q7. 除了 Prompt 里写"不要瞎编"，工程上还有哪些防幻觉手段？**

三层，缺一不可：
1. **入口拦截**：检索结果为空时**不调用 LLM**，直接返回"知识库中未找到相关信息"。
   这是最硬的一层——模型没有机会编；
2. **Prompt 约束**：明确"上下文未包含的信息，请回答未找到，严禁自由发挥或推测"，
   并要求每句标注出处（有引用压力时模型的编造成本会上升）；
3. **出口校验**：如 Q6 的交集校验，编造的 ID 会被识别并记录。

另外 `temperature=0` 也降低了发散。实测超纲问题（如"Milvus 如何与 UE5 跨进程绑定"）
三层联动后能稳定拒答——10.17 的压测里边界用例是 100% 拒答。

**Q8. 你们用的 BM25 为什么不能增量更新？每次入库重建索引不慢吗？**

因为 **IDF 是全局统计量**：`IDF(t) = ln(N - df_t + 0.5) - ln(df_t + 0.5)`。
`N`（总块数）和 `df_t`（含该词的块数）一变，**所有老块**的分数都要重算——不存在"只更新
新文档"的增量 BM25。具体数字：原来 N=1065、某词 df=100，IDF=2.263；新增 100 块（其中 20
块含该词）后 N=1165、df=120，IDF 降到 2.160，跌了 4.6%，同时 `avgdl` 也变了。
所以正确做法是维护一份全量块的"真相源"（`chunks_metadata.json`），每次入库整体重建。
1065 块重建约 **95ms**，这个成本比"排名错乱"便宜得多。块数超过 5 万才需要换 ES/Tantivy。

**Q9. 线上怎么评估 RAG 效果？光看"回答对不对"够吗？**

不够，因为"不对"可能是检索的锅、也可能是生成的锅，必须拆开看。我们用 Ragas 四个指标：
**Faithfulness**（把回答拆成断言，看有多少能被 context 支持 → 测幻觉）、
**Answer Relevancy**（由回答反生成问题，算与原问题的相似度 → 测跑题）、
**Context Precision**（召回块里相关的排得多靠前 → 测排序质量）、
**Context Recall**（ground_truth 的断言有多少被 context 覆盖 → 测漏召回）。
有了这四个数才能定位：Precision 低是排序问题（该加 Rerank）、Recall 低是召回问题
（该加混合检索或调大 recall_k）、Faithfulness 低是生成问题（该收紧 Prompt）。

**Q10. 你这个系统在什么情况下会答错？**

诚实讲有四种：
1. **答案跨多篇文档综合**——top_k=3 只取 3 个块，跨文档的对比类问题（"A 和 B 两种索引的
   差异"）容易漏掉一方；
2. **表格类内容**——官方文档里的参数表切块后行列表头与数据分离，模型读到"16"却不知道
   这是哪个参数的默认值；
3. **文档里没有但相关的推理**——比如"该选多大的 efConstruction"，文档只讲了原理没给推荐
   值，会被拒答（这符合设计，但用户体验上是"没帮上忙"）；
4. **专名拼写变体**——`ef_search` 与 `efSearch` 在 BM25 分词时是两个词，大小写/下划线
   变体可能漏召回。
前两条的改进方向是**父子块索引**（小块检索、大块喂 LLM）和**表格结构化提取**。

### 高频追问

**Q11. 文档量涨到 10 万块，你的架构哪里先崩？**
先崩的是 **BM25 全量重建**：10 万块重建约 10 秒，`/ingest` 会超时，且全量在内存里构建
会占数百 MB。其次是**精排延迟**（与 candidate_k 线性相关，与语料规模无关，这条反而安全）。
向量侧 Milvus 加 IVF/HNSW 索引后仍可支撑。改造顺序：BM25 → 换成 ES/Tantivy（真正的倒排索引、
支持 doc-at-a-time 更新），然后再把 `/ingest` 改为异步任务队列。

**Q12. 为什么用英文 Embedding 模型处理英文文档，不直接用中文模型？**
`bge-small-zh-v1.5` 虽然对英文有基本表征能力，但词表和精调任务都以中文为主，
在专名密集的技术文本上区分度明显下降。用 `bge-small-en-v1.5` 配英文语料是"同语种对齐"。
真正的跨语言场景（中文提问查英文文档）应该在**查询侧**解决：在 `rewrite_query` 的 Prompt
里让 LLM 把中文问题改写成 1~2 句专业英文查询，而不是指望嵌入模型做跨语言映射。

**Q13. 流式输出和引用溯源天然矛盾，你怎么处理的？**
矛盾在于：引用要等全文完整才能正则解析，但流式意味着文本是渐进的。我的处理是**分成两类
SSE 事件**：`token` 边生成边推，`citations` 在流结束后一次性推。前端可以立刻显示正文气泡，
引用卡片稍后渲染。代价是引用有延迟，收益是引用绝对准确——如果为了"边流边出引用"而提前
解析半截文本，会出现 `[xxx#c00` 这种残标记，进而导致溯源失败。

## 量化结果

在 12 组黄金评测集（9 组可答题 + 3 组边界题）上，用 Ragas 四指标对比三种配置：

| 配置 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | 命中率 | 检索延迟 |
|---|---|---|---|---|---|---|
| Naive（纯向量 Top-3） | 0.7430 | 0.5003 | 0.5741 | 0.5231 | 6/9 | 58ms |
| + 混合检索（BM25 + RRF） | 0.8565 | 0.6101 | 0.6481 | 0.4815 | 6/9 | 48ms |
| + 查询重写 + Cross-Encoder 重排 | **0.9375** | **0.8114** | **0.8426** | **0.7963** | **8/9** | 1631ms |
| 相对提升 | +26.2% | +62.2% | +46.8% | +52.2% | +2 题 | x28 |

边界题（3 组超纲问题）拒答率三组为 **2/3**.

### 关键结论

1. ** 检索侧的根本瓶颈是跨语言，不是检索算法。** 语料为英文官方文档、嵌入模型为单语
   `bge-small-en-v1.5`，中文提问在缺乏英文专名锚点时会产生“向量中心”效应，
   使导航型长块对任意问题获得0.72的虚高相似度。在查询重写中强制英文输出（Query Translation）后，
   此前三组全部失效的 2 道题立即被召回，命中率 6/9 -> 8/9，Context Recall +52.2%。
   相比更换跨语言嵌入模型（需重跑全量向量化），该方案零索引成本。

2. ** 混合检索的收益体现在排序质量而非覆盖度。** Context Precision +12.9%, Context Recall 无提升（单题判定波动）。
   RRF 融合的价值在于把专有名词命中结果提前，而非扩大召回集。

3. ** Cross-Encoder 重排是 Context Precision 的主要贡献者 （+30%）。**重排不改变召回集，
   只改变顺序，因此 Precision 上升而 Recall 基本持平，符合两阶段检索的设计预期。

4. ** 延迟成本集中在 LLM 查询重写。** 混合检索本身几乎零成本（48 ms vs 58ms，差异在测量噪声内），
   而开重写后延迟至 1631 ms -- 其中约 1.5 s 来自一次 LLM 往返。工程上应把重写做成可选开关并对改写结果做缓存。

5. **幻觉主要由检索质量决定，不是 Prompt。** Faithfulness 随检索质量单调上升（0.743 -> 0.857 -> 0.938）,
    说明“限制模型不要编”只能兜底，让模型拿到正确上下文才是治本。

### 指标局限说明

- `Answer Relevancy` 基于反生成问题与 `noncommittal` 判定，对拒答类回答直接归零。
   三组配置的归零样本数分别为 4/9、3/9、1/9，该指标的部分提升来自“拒答减少”而非“答得更好”。
- Ragas 的 Precision 判的是“每个上下文是否有助于推出标准答案”，与“是否命中人工标注块”是两个口径。
   测试中出现过 advanced 命中全部 3 个标注块，但 Precision 低于 hybrid 的情况（Q08：0.583 vs 1.000），属于逐块 LLM 判定的固有噪声。
- 单题指标差值小于 judge 噪声，故结论仅基于 9 题均值，未做逐题显著性推断。
