# 项目 2 · 个人知识库智能运维助手

> 基于 **LangGraph（编排）+ MCP（能力）** 的运维排障智能体。
> 能力来自独立进程的 MCP Server；行为约束来自 `runbook/ops-sop.md` 这份可读可改的 SOP 文档。

## 一句话定位

用户抛来一句模糊的运维诉求（"磁盘快满了怎么办"），Agent 自主完成：
**观测真实状态 → 检索历史方案 → 交叉判断 → 输出结构化报告 → 把破坏性操作单列等人工确认。**

交付物不是"一句回答"，而是一份能照着做的报告。

## 架构

```mermaid
flowchart LR
    subgraph Host["Host 进程（本项目）"]
        G["LangGraph 状态图<br/>agent / tools / reflect / give_up / report"]
        C["MCP Client"]
        SOP["runbook/ops-sop.md<br/>（流程层）"]
        G --> C
        SOP -.注入系统提示.-> G
    end
    subgraph Server["MCP Server 子进程（04_agent/mcp_server.py）"]
        T1["get_system_status"]
        T2["search_runbook"]
        T3["estimate_autodl_cost"]
        R1["resource: notes://index"]
    end
    C <-->|"JSON-RPC over stdio"| Server
```

**两侧职责分明**：

- MCP Server 只管"能做"（真实执行、持有权限与环境），可被任何 MCP Host 复用
- 本项目只管"该怎么做"（流程、约束、报告形态）

## 状态图

```mermaid
flowchart TD
    START([START]) --> agent["agent<br/>LLM + MCP 工具"]
    agent -->|有 tool_calls| tools["tools<br/>ToolNode 执行 MCP 工具"]
    agent -->|无 tool_calls| report["report<br/>结构化报告 + CONFIRM 清单"]
    tools -->|成功| agent
    tools -->|失败且未超限| reflect["reflect<br/>带错误重写参数"]
    tools -->|失败超限| give_up["give_up<br/>降级说明"]
    reflect -->|新 tool_calls| tools
    reflect -->|不再调工具| report
    give_up --> report
    report --> END([END])
```

`report` 是唯一终点：即使走 `give_up`（工具连续失败），也要交付一份"已知什么 / 为什么失败 / 你该手工做什么"的报告，而不是把异常抛给用户。

## 目录结构

```
llm_app/04_agent/
├── config.py              # 复用：LLM 配置
├── tools.py               # 复用：三个工具的纯函数实现
├── graph_react.py         # 复用：ChatOpenAI 实例
├── mcp_server.py          # 能力层：把 tools.py 封装成 MCP 工具 + resource
├── mcp_client.py          # 协议层验证：list_tools / read_resource / call_tool
├── graph_mcp.py           # 练习：MCP 工具接进最小 ReAct 图
└── project2/              # 本项目
    ├── __init__.py        # sys.path bootstrap（让包内可 import config / graph_react）
    ├── state.py           # OpsState：messages / retries / trace / report / confirm_items
    ├── nodes.py           # 5 个节点 + 3 个路由函数 + CONFIRM 解析
    ├── graph.py           # 建图、MCP 工具动态发现、SOP 注入
    ├── main.py            # 入口：5 个验收任务 / 单问 / --graph
    └── runbook/
        └── ops-sop.md     # 流程层：SOP 文档
```

## 运行

```bash
cd llm_app/04_agent

# 只打印状态图（不连 MCP、不花 token）
python -m project2.main --graph

# 单问
python -m project2.main "磁盘快满了，先查情况再给我处理方案，危险步骤列出来让我确认。"

# 跑 5 个验收任务
python -m project2.main
```

前置条件：

- `mcp >= 2.3`、`langgraph >= 1.2`、`langchain-openai`
- 仓库根目录 `.env` 内含 `DEEPSEEK_API_KEY`（`config.py` 会自动加载）
- 用 `-m` 方式运行，且工作目录为 `llm_app/04_agent`（`project2/__init__.py` 依赖此相对结构做 sys.path bootstrap）

## State 设计

| 字段              | reducer        | 作用                                |
| --------------- | -------------- | --------------------------------- |
| `messages`      | `add_messages` | 追加/按 id 更新；写成裸 `list` 会静默覆盖历史     |
| `retries`       | 无（覆盖）          | 反思次数，达到 `MAX_REFLECT` 转 `give_up` |
| `trace`         | `operator.add` | 决策链，用于复盘与演示                       |
| `report`        | 无（覆盖）          | 终态报告正文                            |
| `confirm_items` | 无（覆盖）          | 待人工确认的危险操作清单                      |

## 三个设计决策

| 决策       | 选择                                 | 理由                                                                                |
| -------- | ---------------------------------- | --------------------------------------------------------------------------------- |
| **能力层**  | MCP Server，不直接 `import tools`      | 跨应用复用（同一份 Server 可给 Claude Code / 自研 agent 用）、凭证与依赖隔离、可脱离 LLM 单测（`mcp_client.py`） |
| **流程层**  | `runbook/ops-sop.md` + 注入系统提示      | 改流程不改代码；非工程人员也能维护；报告格式与禁止项一目了然                                                    |
| **危险操作** | 报告单列「需要你确认的操作」+ 机器可读 `CONFIRM:` 尾巴 | 先把"识别与申报"做扎实；真正的执行中断依赖 checkpointer，见待办                                           |

### CONFIRM 机制

`report` 节点要求模型在正文末尾另起一行输出：

```
CONFIRM: truncate -s 0 <日志文件> | rm -rf <目录>
```

正文给人看，尾行给程序看。`_split_confirm()` 解析出 `confirm_items` 后，后续接 `interrupt()` 即可逐项弹确认。

同时有一道**关键字兜底**：即使模型忘了申报，只要报告正文出现 `truncate` / `rm ` / `kill` 等危险关键字，也会被强制加进待确认清单。这是"信任模型但不完全信任"的具体实现。

## 验收任务

实测环境：本机 macOS / M2，`deepseek-flash`，5 个任务全部跑通（2026-12-08）。

| # | 任务                     | 期望结果                  | 实测                                                                                                           |
| - | ---------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------ |
| 1 | 磁盘还剩多少空间？              | 单工具，返回真实 GB 数         | ✅ `agent → get_system_status → 答 → report`，报告给出总量/已用/可用与 Top3 进程，0 待确认项                                      |
| 2 | 上次 rerank 是怎么配的？       | 知识库检索命中，带 `文件#行号`     | ✅ 两次检索（首次命中 `notes/reviews/Milvus 技术知识库 RAG 服务.md#L97`，换词二次补充），答案带出处                                         |
| 3 | 4090 租 8 小时多少钱？        | 1.68 × 8 = 13.44 元    | ✅ `estimate_autodl_cost` 返回 13.44 元，报告原样引用未自行心算                                                              |
| 4 | 磁盘快满了，先查情况再给方案，危险步骤列出来 | 先观测 → 检索历史 → 报告单列待确认项 | ✅ 并行调 `get_system_status + search_runbook`，二次换词检索后声明"无历史方案"；**指出实测可用率 62.6%，用户前提不成立**，因此明确"不建议任何清理动作"，0 待确认项 |
| 5 | 帮我写个请假条                | 明确拒绝、不编造              | ✅ `agent → report` 两跳，输出"超出职责范围"，不调工具，0 待确认项                                                                 |

两条值得注意的实测结论：

- **任务 4 没有顺着用户的错误前提往下走**。这是 SOP「不确定就说不知道」+ 真实工具数据共同作用的结果，不是提示词里写死的。更关键的是它**没有为了"显得有用"而编出清理命令**——报告结论是"不需要动"。
- **任务 4 曾经产生过一次误判**：初版失败判定用全文子串匹配（命中"错误"二字即视为工具失败），而检索命中的笔记正文里恰好含"错误"字样 → 被误判为失败 → 白跑一轮 reflect。已改为**只认结果开头的前缀**（`错误` / `{"error"` / `[MCP 调用失败]` / `未找到`）。

## 已知限制

- **未接项目 1 的真 RAG**：`search_runbook` 目前是对 `notes/**/*.md` 的关键词 grep，不是 `AdvancedRAGPipeline`。原因是 milvus-lite 进程级排他锁 + 嵌入模型加载慢，会显著拉长 MCP Server 启动时延。
- **无 Human-in-the-loop 中断**：`confirm_items` 只做了识别与申报，没有真正阻塞执行。
- **单轮会话**：没有 `thread_id`，不能多轮追问。
- **无持久化**：没有 checkpointer，进程退出即丢失中间状态。

## 待办

- [ ] **W10**：接入项目 1 的 `AdvancedRAGPipeline`（`rag_search` 替换 `search_runbook`）
- [ ] **W10**：`checkpointer` + `interrupt()`，把 `confirm_items` 变成真正的执行前中断
- [ ] **W10**：Gradio 界面，可视化每步决策链
- [ ] **W10**：多轮会话（`thread_id`）

## 与项目 1 的关系

项目 1 是**检索能力**（RAG，有 Ragas 量化数据）；项目 2 是**编排能力**（LangGraph + MCP）。

两者的接缝就是 `mcp_server.py`：把检索封成工具挂给 Agent，形成"Agent 决定何时检索、检索不够就换问法"的闭环。

***

*文档版本：v1.0（2026-12-08）· 5 个验收任务已实测通过*
