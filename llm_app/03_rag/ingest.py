import json
import os
os.environ["GRPC_VERBOSITY"] = "ERROR" # 屏蔽gRPC提示信息
import re
import pickle
import random
from typing import Any
from collections import defaultdict
from rank_bm25 import BM25Okapi
from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
from openai import OpenAI

# ================================ 对单个文档分块 ================================
# 提取文档中的元数据以及内容文本（去除元数据）
def extract_metadata_and_body(md_text:str, file_path:str)->tuple[dict, str]:
    """ 解析 markdown， 返回元数据以及文本内容（剔除元数据）
        
    Args:
        md_text: markdown 原文
        file_path: 文档路径
    """
    file_name = os.path.basename(file_path)
    base_name = os.path.splitext(file_name)[0]

    meta = {
        "doc_id":base_name,
        "title":"",
        "summary":"",
        "file_path":file_path        
    }
    clean_body = md_text

    # 匹配 Frontmatter(---...---)
    fm_match = re.search(r"^---\s*\n(.*?)\n---\s*\n", md_text, re.DOTALL)
    if fm_match:
        fm_text = fm_match.group(1)
        clean_body = md_text[fm_match.end():]

        # 提取 title
        title_match = re.search(r"^title:\s*[\"']?(.*?)[\"']?$", fm_text, re.MULTILINE)
        if title_match:
            meta["title"] = title_match.group(1).strip()

        # 提取 summary
        summary_match = re.search(r"^summary:\s*[\"']?(.*?)[\"']?$", fm_text, re.MULTILINE)
        if summary_match:
            meta["summary"] = summary_match.group(1).strip()

    # 如果 meta_data 中没有 title，从正文中找第一个标题
    if not meta["title"]:
        h1_match = re.search(r"^#\s+(.+)$", clean_body, re.MULTILINE)
        if h1_match:
            meta["title"] = h1_match.group(1).strip()
        else:
            # 如果还没有，就用文件名
            meta["title"] = base_name.replace("_", " ").title()
    
    return meta, clean_body



# 分层解析markdown文档，包括：
# ① 提取原数据 ② 保证代码块完整 ③ 保留标题层级路径 ④ 生成唯一标识符（doc_id#chunk_id）
def parse_markdown_with_hierarchy(md_text:str, file_path:str)->list[dict[str, Any]]:
    """ 分层解析 markdown， 返回带元数据的文本块列表
    
    Args:
        md_text: markdown 原文
        file_path: 文档路径
    """

    # 1. 先提取元数据以及文本内容块（content）
    doc_meta, body_text = extract_metadata_and_body(md_text, file_path)

    # 2. 初始化各记录变量

    # 当前所处标题，后续读取到标题后更新
    current_headers = {1:doc_meta.get("title", ""), 2:"", 3:""}
    # 当前累积的 chunk 文本缓冲
    chunks = []
    current_chunk_lines = []
    current_length = 0
    MAX_CHUNK_SIZE = 600
    MIN_MERGE_SIZE = 200
    in_code_block = False
    chunk_counter = 0

    # 对每个 chunk 进行封装
    def emit_chunk(lines_buffer, headers_snapshot):
        nonlocal chunk_counter
        content = "\n".join(lines_buffer).strip()
        if not content:
            return None

        # 构建面包屑路径：title > first_head > second_head
        breadcrumb = " > ".join([h for h in headers_snapshot.values() if h])

        # 将面包屑前缀注入内容头部，赋予该 Chunk 上下文信息
        full_content = f"[{breadcrumb}]\n{content}"

        chunk_data = {
            "chunk_id":f"{doc_meta['doc_id']}#c{chunk_counter:03d}",
            "doc_id":doc_meta["doc_id"],
            "title":doc_meta.get("title", ""),
            "breadcrumb":breadcrumb,
            "content":full_content,
            "raw_content":content,
            "length":len(full_content)
        }
        chunk_counter += 1
        return chunk_data
    
    # 3. 遍历文本行，做文本切分
    lines = body_text.splitlines()
    for line in lines:
        stripped = line.strip()

        # (A) 状态判断：是否进入/离开代码块
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            current_chunk_lines.append(line)
            current_length += len(line)
            continue

        # (B) 如果在代码块内部：不切断，无脑追加
        if in_code_block:
            current_chunk_lines.append(line)
            current_length += len(line)
            continue

        # (C) 状态判断：是否是标题行（如#，##，###）
        header_match = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if header_match:
            level = len(header_match.group(1))
            header_title = header_match.group(2).strip()

            # 如果遇到新标题，并且当前缓冲区已有一些内容，即使长度小于 MAX_CHUNK_SIZE，可直接切分
            if current_length >= MIN_MERGE_SIZE:
                chunk = emit_chunk(current_chunk_lines, current_headers)
                if chunk:
                    chunks.append(chunk)
                current_chunk_lines = []
                current_length = 0

            # 更新标题层级
            current_headers[level] = header_title
            # 清理比当前级别更深的子标题
            for l in range(level+1, 4):
                current_headers[l] = ""

            current_chunk_lines.append(line)
            current_length += len(line)
            continue

        # (D) 普通正文行，按长度与自然段落累积
        current_chunk_lines.append(line)
        current_length += len(line)

        # 超过最大长度，且遇到空行（自然段落结束），进行优雅切分
        if current_length >= MAX_CHUNK_SIZE and stripped == "":
            chunk = emit_chunk(current_chunk_lines, current_headers)
            if chunk:
                chunks.append(chunk)
            current_chunk_lines = []
            current_length = 0

    # 4. 收尾最后一个 chunk
    if current_chunk_lines:
        chunk = emit_chunk(current_chunk_lines, current_headers)
        if chunk:
            chunks.append(chunk)

    return chunks

# ================================ 创建稠密索引、稀疏索引库 ================================
# 创建向量数据库的构建、加载
COLLECTION_NAME = "professional_collection"
DB_FILENAME = "milvus_rag.db"
VECTOR_DIM = 384
def build_and_save_milvus(chunks:list[dict], output_dir:str):
    # 初始化客户端
    db_filename = os.path.join(output_dir, DB_FILENAME)
    client = MilvusClient(db_filename)

    # 创建collection
    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    schema = CollectionSchema([
        FieldSchema("id", DataType.VARCHAR, max_length=128, is_primary=True),
        FieldSchema("vector", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)],
        enable_dynamic_field=True)
    client.create_collection(COLLECTION_NAME, schema=schema, metric_type="COSINE")

    # 生成向量：此处用的 content，带面包屑上下文信息
    contents = [chunk["content"] for chunk in chunks]
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectors = model.encode(contents)

    # 插入数据
    data = [{"id": chunk["chunk_id"], "vector": vector, "text":chunk["content"], "meta":chunk} 
        for vector, chunk in zip(vectors, chunks)]
    client.insert(COLLECTION_NAME, data)

# 英文分词：用基础正则提取单词、下划线、字母数字，全部转小写
def tokenize_en(text:str)->list[str]:
    return re.findall(r"\b[a-zA-Z0-9_\-\.]+\b", text.lower())

# 创建稀疏索引落盘
def build_and_save_bm25(chunks:list[dict], output_dir:str):
    print("开始构建 BM25 稀疏索引")

    # 1. 批量对所有 chunk 文本进行分词
    tokenized_corpus = [tokenize_en(chunk["content"]) for chunk in chunks]

    # 构建 BM25 模型
    bm25 = BM25Okapi(tokenized_corpus)

    # 如果输入目录不存在，则创建
    os.makedirs(output_dir, exist_ok=True)

    # 将模型存入磁盘文件
    bm25_path = os.path.join(output_dir, "bm25_model.pkl")
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    
    # 将元数据以及文本数据存入文件
    meta_path = os.path.join(output_dir, "chunks_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    
    print(f"BM25 索引已持久化保存至：{bm25_path}")
    print(f"chunks 元数据已持久化保存至：{meta_path}")

# 分别执行稠密向量入库与稀疏向量落盘
def process_data_ingest():
    # 读取目录下所有文档
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    directory = os.path.join(cur_dir, "data/milvus_docs")
    doc_list = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".md"):
                doc_list.append(os.path.join(root, file))

    # 划分所有文本块
    all_chunks = []
    for doc_path in doc_list:
        with open(doc_path, 'r', encoding="utf-8") as f:
            text = f.read()
        chunks = parse_markdown_with_hierarchy(text, doc_path)
        all_chunks.extend(chunks)

    # # 输出统计数据
    # print("数据总文档数： ", len(doc_list))
    # print("总文本块(chunk)数： ", len(all_chunks))
    # all_length = 0
    # for chunk in all_chunks:
    #     all_length += chunk["length"]
    # print("文本块(chunk)平均长度： ", float(all_length)/len(all_chunks))
    # indices = random.sample(range(0, len(all_chunks)), 3)
    # for index in indices:
    #     print(f"文本块chunk({index})内容： ", all_chunks[index])

    # 稠密向量入库
    build_and_save_milvus(all_chunks, cur_dir)

    # 稀疏向量落盘
    build_and_save_bm25(all_chunks, os.path.join(cur_dir, "data"))



# ================================ 构建双路查询管道 ================================
# 创建稀疏索引加载器，用于快速加载离线稀疏落盘文件
class SparseIndexManager:
    _instance = None

    def __new__(cls, *args, **kwargs)->"SparseIndexManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, data_dir:str) -> None:
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        with open(os.path.join(data_dir, "bm25_model.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        with open(os.path.join(data_dir, "chunks_metadata.json"), "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(self, query:str, top_k=10):
        tokens = tokenize_en(query)
        scores = self.bm25.get_scores(tokens)

        # 挑选top_k
        top_indices = sorted(range(len(scores)), key=lambda i:scores[i], reverse=True)[:top_k]

        # 组织文本块
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "id":self.chunks[idx]["chunk_id"],
                    "score":scores[idx],
                    "text":self.chunks[idx]["content"],
                    "metadata":self.chunks[idx]
                })
        return results
        
        
# 创建 Advanced RAG Pipeline
class AdvancedRAGPipeline:
    def __init__(self, milvus_client, bm25_manager, emb_model, rerank_model, llm_client) -> None:
        self.milvus = milvus_client
        self.bm25 = bm25_manager
        self.emb = emb_model
        self.reranker = rerank_model
        self.llm = llm_client
        self.milvus.load_collection(COLLECTION_NAME)
    
    # 统一查询接口
    def query(self, 
        query:str, 
        enable_rewrite:bool = True,
        use_hybrid:bool = True,
        enable_rerank:bool = True,
        top_k:int=3)->dict:

        # 1. 查询重写
        queries = [query]
        if enable_rewrite:
            queries.extend(self.rewrite_query(query))

        # 2. 检索阶段（单向量检索/混合检索）
        if use_hybrid:
            retrieve_k = 20
            candidates = self.hybrid_search(queries, top_k = retrieve_k)
        else:
            candidates = self.dense_search(queries, top_k=10)

        # 3. 重排
        if enable_rerank:
            final_chunks = self.rerank(query, candidates, top_k)
        else:
            final_chunks = candidates[:top_k]

        # 4. 生成回答（带引用溯源）
        response = self.generate_with_citations(query, final_chunks)
        citations = self.extract_citations(response, final_chunks)

        # 5. 根据大模型回答，整合溯源信息，组织最终输出
        citation_lines = []
        for i,c in enumerate(citations):
            citation_lines.append(
                    f"[{i}] Chunk ID: {c['chunk_id']}\n"
                    f"    路径: {c['breadcrumb']}\n"
                    f"    摘要: {c['snippet']}")
        citation_text = f"提取出的引用数量： {len(citations)}\n\n" + \
            "\n\n".join(citation_lines)

        return {
            "query":query,
            "answer":response,
            "citations":citation_text,
            # "used_chunks":final_chunks
        }
    
    def rewrite_query(self, query):
        prompt = f""" 提示词重写格式如下 
        【输入】：
        {query}
        
        【输出】：
        严格输出3行不同角度但语义一致的查询语句"""
        response = self.llm.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {"role": "system", "content":"You are a helpful assistant"},
                {"role": "user", "content":prompt},
            ],
            # temperature=0.7,
            extra_body={"thinking": {"type": "disabled"}}
        )
        content = response.choices[0].message.content
        queries = []
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            # 剥离 LLM 可能添加的行首编号，如 "1. "、"2、"
            line = re.sub(r"^\d+[.、)）]\s*", "", line)
            queries.append(line)
        return queries

    def dense_search(self, queries, top_k=10):
        emb_queries = self.emb.encode(queries).tolist()
        # 将检索结果去重合并：同一id保留最高相似度，最后按照相似度降序排序
        best = {}
        for emb_q in emb_queries:
            results = self.milvus.search(
                COLLECTION_NAME,
                data=[emb_q],
                limit=top_k * 2,
                output_fields = ["text", "meta"]
            )[0]
            for result in results:
                chunk_id = result["id"]
                if chunk_id not in best or result["distance"] > best[chunk_id]["distance"]:
                    best[chunk_id] = result
        candidates = sorted(best.values(), key=lambda r:r['distance'], reverse=True)[:top_k]
        candidates = [{"id": r["id"], "score":r["distance"], "text":r["entity"]["text"], "metadata":r["entity"]["meta"]}
            for r in candidates]
        return candidates
    
    def sparse_search(self, queries, top_k=10):        
        # 将检索结果去重合并：同一id保留最高相关性分，最后按照相似度降序排序
        best = {}
        for query in queries:
            results = self.bm25.search(query, top_k * 2)
            for result in results:
                chunk_id = result["id"]
                if chunk_id not in best or result["score"] > best[chunk_id]["score"]:
                    best[chunk_id] = result
        
        candidates = sorted(best.values(), key=lambda r:r["score"], reverse=True)[:top_k]
        return candidates
    
    def hybrid_search(self, queries, top_k=10, k=60):
        s_candidates = self.sparse_search(queries, top_k)
        d_candidates = self.dense_search(queries, top_k)

        # 使用rrf计算两路得分
        rrf_scores = defaultdict(float)
        merged = {}
        for results in (s_candidates, d_candidates):
            for rank, result in enumerate(results, start=1):
                rrf_scores[result["id"]] += 1 / (rank + k)
                merged.setdefault(result["id"], result)
        
        # 按照降序排序，更新得分组织输出
        sorted_scores = sorted(rrf_scores.items(), key=lambda s:s[1], reverse=True)[:top_k]
        candidates = [dict(merged[chunk_id], score=float(s)) for chunk_id,s in sorted_scores]
        return candidates

    def rerank(self, user_query, candidates, top_k = 3):
        # 组织query-doc对，计算相关性分
        pairs = [[user_query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)

        # 更新字典内得分
        scored = [dict(c, score=float(s)) for c,s in zip(candidates, scores)]

        # 排序截断输出
        results = sorted(scored, key=lambda c:c["score"], reverse=True)[:top_k]
        return results

    # 生成带引用信息的回复
    def generate_with_citations(self, query, final_chunks):
        # 将问题与查询结果均送入LLM，进行最终结果生成
        context = ""
        for index, chunk in enumerate(final_chunks):
            meta = chunk["metadata"]
            ref_text = f"【参考文档 {index}】[ID： {chunk['id']} | 路径： {meta['breadcrumb']}]\n{meta['raw_content']}\n\n"
            context += ref_text

        # 组织最终查询内容：① 限定角色与预期 ② 注入结构化的检索上下文 ③ 明确引用规则 ④ 严禁自由发挥或推测，防幻觉
        q_context = f"""基于以下参考资料回答问题。如果提供的上下文中未包含答案所需的信息，请明确回答‘知识库中未找到相关信息’，严禁自由发挥或推测。
        在回答的每一个关键陈述或结论句末，必须标注所参考的文档ID，如 ...需调大 efConstruction 参数... from [reference_index#c005]

        【参考资料】：
        {context}

        【用户问题】：
        {query}

        【回答】："""

        # 送入大模型查询
        response = self.llm.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {"role": "system", "content":"你是一个专业、严谨的 Milvus 技术架构专家"},
                {"role": "user", "content":q_context},
            ],
            extra_body={"thinking":{"type":"disabled"}}
        )
        
        return response.choices[0].message.content

    # 引用解析、溯源提取
    def extract_citations(self, answer:str, chunks:list[dict]):
        # 构建映射（id-chunk）
        mapid_chunk = {chunk["id"]: chunk for chunk in chunks if "id" in chunk}

        # 提取所有 chunk_id
        pattern = r"\[\s*([a-zA-Z0-9_\-.]+#c\d+)\s*\]"
        raw_citations = re.findall(pattern, answer)
        if not raw_citations:
            fall_back_pattern = r"\b([a-zA-Z0-9_\-.]+#c\d+)\b"
            raw_citations = re.findall(fall_back_pattern, answer)
        
        # 去重
        unique_ids = list(dict.fromkeys(raw_citations))

        # 根据id，组建citation详细信息
        citations = []
        for chunk_id in unique_ids:
            if chunk_id in mapid_chunk:
                chunk = mapid_chunk[chunk_id]
                meta = chunk["metadata"]
                citations.append({
                    "chunk_id":chunk_id,
                    "doc_id":meta.get("doc_id", ""),
                    "title":meta.get("title", ""),
                    "breadcrumb":meta.get("breadcrumb", ""),
                    # 截取一段原文摘要供展示
                    "snippet": meta.get("raw_content", meta.get("content", ""))[:150].strip() + "..."
                })
            else:
                # 出现幻觉，编造了一个不存在的id
                print("non-existent id is cited by llm!")
                pass
        
        return citations

# ================================ 测试查询 ================================
def test_advanced_rag(query, top_k=3):
    # milvus_client, bm25_manager, emb_model, rerank_model, llm_client
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    db_filename = os.path.join(cur_dir, DB_FILENAME)
    milvus = MilvusClient(db_filename)

    # bm25
    bm25 = SparseIndexManager(os.path.join(cur_dir, "data"))
    # emb
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5")
    # reranker
    reranker = CrossEncoder("BAAI/bge-reranker-base")
    # llm
    load_dotenv()
    llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY", "ollama"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "http://localhost:11434/v1"))

    # 构建 Advanced RAG 管道
    arag = AdvancedRAGPipeline(milvus, bm25, emb, reranker, llm)
    result = arag.query(query,top_k=top_k)
    
    # 打印
    line = "=" * 60
    print(f"\n{line}")
    print(f"【用户问题】 {result['query']}")
    print(line)
    print(f"\n【回答】 \n{result['answer']}")
    print(f"\n{line}")
    print(f"【引用溯源】 \n{result['citations']}")
    print(f"{line}\n")

# ================================ 指定执行 ================================
if __name__=="__main__":
    # process_data_ingest()
    test_advanced_rag(query="Milvus 如何与 Unreal Engine 5 物理引擎做跨进程绑定")