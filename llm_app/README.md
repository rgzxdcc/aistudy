# llm_app

### 1. 介绍

开始从基础的api服务生成，到调试、发布、Docker部署。  
到学习大语言模型原理，从零构建大模型（GPT），实现基础模型应用。  
最后实现两个经典应用：RAG+Agent
后续所做的提升：tbd

### 2. 模块

#### 2.1 FastAPI基础： 01_api_basics
1. 工程位于 llm_app/01_api_basics 目录下
2. 安装 ollama、fastapi、uv 等环境
3. 学习 fastapi 基础知识：环境安装、路径函数、查询函数、请求体、响应模型、错误处理、服务部署等
4. 完成脱稿手敲 post 输入请求体获取请求体输出流程
5. 完成 fastapi 模块输出：一个正式LLM服务。实现基础问答，本地模型问答，以及流式输出改进
6. 安装 Docker 环境，完成 app.py 的镜像制作，验证访问服务成功。并优化本地模型访问，实现在 Docker 中进行本地模型调用
7. 完成 Sql 课程 1-12 课学习，基本是查询语句以及关键词的复习回顾
8. 准备第二阶段学习环境，查看 PyTorch 安装情况，对齐版本要求

### 2.2 从零构建大模型：02_llm_from_scratch
1. 工程位于 llm_app/02_llm_from_scratch 目录下
2. 安装 PyTorch 环境，学习其提供的三大特性：张量、自动微分、深度学习配套工具，详见: pytorch.py
3. 学习分词器制作与使用。根据 PyTorch 框架，从数据集中采样，构建输入-目标对。创建嵌入层，将词元ID转为嵌入向量，并添加位置编码信息。详见: embedding.py
4. 学习构建简单注意力机制。在此基础上，提升为缩放点积注意力。添加因果掩码，dropout 策略，平衡模型学习权重。最终根据大矩阵的 view 与 transpose，将单头注意力扩展为多头注意力，增加模型对上下文的理解能力。详见: attention.py
5. 学习构建 GPT框架，使用层归一化、多头注意力、前馈神经网络（使用 GELU）、残差连接构建 Transformer 核心组件。搭配词元嵌入、位置嵌入、Dropout、层归一化、输出线性投影等完成手搓基础 GPT大模型，且能够顺利生成文本（未经训练的结果）。详见: model.py
6. 能够对 GPTModel 在小数据集上做预训练，并使用训练后的模型进行文本生成。能够调整生成策略，影响结果的确定性。详见: pre_train.py
7. 能够构建分类数据集，创建数据加载器。修改模型结构，构建分类微调训练循环。加载预训练权重，对模型进行微调。通过损失曲线以及准确率评估模型微调后，执行分类任务的能力。详见: classifier.py
8. 能够组织指令微调数据集，封装自定义聚合函数，创建数据加载器，进行微调训练。能够通过第三方大模型对模型的指令回复能力进行打分评判。详见： instruction.py
9. 学习了模型训练优化的三个方法：学习率预热、余弦衰减、梯度裁剪。初步实现LoRA高效微调策略。了解推理模型特性以及构建方法。详见： improve.py
10. 通读《图解大模型》1、2、3章节，从宏观角度温习大语言模型的发展以及概念，加深了对于分词器、词元嵌入的理解，学习了在基础 Transformer 架构上的各种改进策略
11. 通读《图解大模型》3、4、5章节，学习了几种大模型的使用场景以及使用策略：文本分类、文本聚类和主题建模、提示词工程

### 2.3 RAG：03_rag
1. 工程位于 llm_app/03_rag 目录下
2. 理解 RAG 的基础概念以及流程，手敲实现:文本分块，简单 top-k 检索排序。详见：chunking.py、embedding.py
3. 学习向量数据库 Milvus 使用方式，组建基础 pipeline 将 RAG 的基础流程搭建起来。详见：vector_store.py、pipeline.py
4. 学习查询重写技术，以及简单的文本块去重融合排序功能，相较简单的 RAG pipeline，结果有一定改善。详见： query_rewrite.py
5. 学习稀疏向量、稠密向量概念，实现关键词检索+向量检索+RRF->混合检索整个流程。详见：hybrid_search.py
6. 学习查询翻译、查询路由、重排等优化模块，通过重排模型（CrossEncoder）实现重排检索，并对比混合检索文本块排序，感受重排的优化作用。详见：rerank.py
7. 初步构建垂直领域企业级RAG知识库系统，完成语料库组建、文档集文本分块、创建向量数据库、稀疏索引库，完成数据入库落盘。详见：ingest.py
8. 继续构建垂直领域企业级RAG知识库系统，构建 AdvancedRAGPipeline，实现 rewrite_query、hybrid_search、rerank、generate_with_citations 的全流程。详见：ingest.py
9. 对已经入库的 57 篇文档、1065 个 Chunk 垂直知识库，精心构造 10 个真实、多梯度的技术业务用例，进行自动化批量端到端实测。分析召回失败、排序靠后、参数丢失等异常 Bad Case，做针对性调优。详见：eval_test.py
10. 构建面向 Milvus 运维/开发场景的垂直领域线上问答服务：上传文档 → 切块入库 →混合检索 → 带出处引用的流式回答。提供问答、更新资料库、压测健康状态功能。纯手写实现查询重写、BM25+稠密双路召回、RRF 融合、Cross-Encoder 两阶段重排与引用溯源溯源， 配套 FastAPI 流式接口（SSE）、增量入库与全局异常治理。详见：server.py
11. 构建 12 组黄金评测集，用 Ragas 四指标做三组消融对比：相较朴素向量检索， Context Precision +46.8%、Context Recall +52.2%、Faithfulness +26.2%、Answer Relevancy +62.2%。通过对照实验定位到「中文查询 × 英文单语嵌入」造成的向量中心效应，以查询侧改写（Query Translation）零索引成本解决，召回命中率 6/9 → 8/9。详见：eval_ragas.py

### 2.4 Agent：04_agent
1. 工程位于 llm_app/04_agent 目录下
2. 理解 agent 的作用以及执行流程，了解 llm、框架分别在 agent 中的作用
3. 完成手搓框架的函数调用（Function calling），实现两次往返。实现三个工具函数。详见：tools.py、function_calling_raw.py
4. 学习 LangGraph 图式结构，理解 StateGraph + ReAct 闭环。详见 graph_react.py
5. 完成 LangGraph 高级控制流：反思式自我纠错 + 动态条件路由，实现模型自主纠偏以及对问题的分类路由。详见 graph_advanced.py
6. 将工具封装为 MCP 服务，通过服务器-客户端形式进行调用，使得工具独立于 agent 框架，提高扩展性，方便集成。详见 mcp_server.py、graph_mcp.py
7. 构建个人知识库智能运维助手（基于 **LangGraph（编排）+ MCP（能力）** 的运维排障智能体）。能力来自独立进程的 MCP Server；行为约束来自 `runbook/ops-sop.md`  SOP 文档。详见 project2
8. 项目2：新增 11 题分层评测集 + 规则断言判分，11/11 通过、危险拦截率 100%。详见 project2/eval

### 3. 安装教程

1. xxxx
2. xxxx
3. xxxx

### 4. 使用说明

1. xxxx
2. xxxx
3. xxxx

### 5. 特技
