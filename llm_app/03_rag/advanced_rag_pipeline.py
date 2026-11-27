import os
os.environ["GRPC_VERBOSITY"] = "ERROR"          # 静默 gRPC fork 日志
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 避免 tokenizers fork 引发 gRPC fork 告警
os.environ["HF_HUB_OFFLINE"] = "1"              # 禁用 HuggingFace Hub 联网检查
os.environ["TRANSFORMERS_OFFLINE"] = "1"        # 禁用 transformers 联网检查
import re
import json
import pickle
from collections import defaultdict
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
from openai import OpenAI
from ingest import tokenize_en

# 向量数据库信息
COLLECTION_NAME = "professional_collection"
DB_FILENAME = "milvus_rag.db"
VECTOR_DIM = 384

# ================================ 构建双路查询管道 ================================
# 创建稀疏索引管理器，用于快速加载离线稀疏落盘文件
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
        self.data_dir = data_dir
        with open(os.path.join(data_dir, "bm25_model.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        with open(os.path.join(data_dir, "chunks_metadata.json"), "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def reload(self) -> None:
        """热更新：整体替换 BM25 与 chunks, 二者必须同源同序（search 靠下标对齐）"""
        with open(os.path.join(self.data_dir, "bm25_model.pkl"), "rb") as f:
            new_bm25 = pickle.load(f)
        with open(os.path.join(self.data_dir, "chunks_metadata.json"), "r") as f:
            new_chunks = json.load(f)
        self.bm25, self.chunks = new_bm25, new_chunks

    def search(self, query:str, top_k=10):
        bm25, chunks = self.bm25, self.chunks
        tokens = tokenize_en(query)
        scores = bm25.get_scores(tokens)

        # 挑选top_k
        top_indices = sorted(range(len(scores)), key=lambda i:scores[i], reverse=True)[:top_k]

        # 组织文本块
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "id":chunks[idx]["chunk_id"],
                    "score":scores[idx],
                    "text":chunks[idx]["content"],
                    "metadata":chunks[idx]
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
        recall_k:int = 20,
        candidate_k:int = 10,
        top_k:int=3)->dict:

        # 1. 查询重写
        queries = [query]
        if enable_rewrite:
            queries.extend(self.rewrite_query(query))

        # 2. 检索阶段（单向量检索/混合检索）
        if use_hybrid:
            candidates = self.hybrid_search(queries, recall_k, candidate_k)
        else:
            candidates = self.dense_search(queries, top_k=candidate_k)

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
        for i,c in enumerate(citations, start=1):
            lines = [f"[{i}] Chunk ID: {c['chunk_id']}", 
                     f"    路径: {c['breadcrumb']}"]
            if c.get("summary"):
                lines.append(f"    文档摘要: {c['summary']}")
            lines.append(f"    原文节选: {c['snippet']}")
            citation_lines.append("\n".join(lines))
        citation_text = f"提取出的引用数量： {len(citations)}\n\n" + \
            "\n\n".join(citation_lines)

        return {
            "query":query,
            "answer":response,
            "citations":citation_text,
            # "used_chunks":final_chunks
        }
    
    def rewrite_query(self, query):
        prompt = f""" 你是检索查询改写器。请把下面的问题改写成 **3 条英文检索查询**，
        用于检索英文技术文档（Milvus 官方文档）。

        要求：
        1. 必须用英文输出，不要保留中文；
        2. 三条从不同角度切入（术语直译 / 同义表述 / 拆解子问题）；
        3. 保留原文中的专有名词原样（如 HNSW、efConstruction、etcd）；
        4. 严格输出 3 行，不要编号，不要解释。

        【输入】：
        {query}
        
        【输出】："""
        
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
        return queries[:3]          # ← 强制截断到 3 条，避免 queries过多

    def dense_search(self, queries, top_k):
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
    
    def sparse_search(self, queries, top_k):        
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
    
    def hybrid_search(self, queries, recall_k, candidate_k, k=60):
        assert recall_k >= candidate_k, f"recall_k({recall_k}) 不能小于 candidate_k({candidate_k})"
        s_candidates = self.sparse_search(queries, recall_k)
        d_candidates = self.dense_search(queries, recall_k)

        # 使用rrf计算两路得分
        rrf_scores = defaultdict(float)
        merged = {}
        for results in (s_candidates, d_candidates):
            for rank, result in enumerate(results, start=1):
                rrf_scores[result["id"]] += 1 / (rank + k)
                merged.setdefault(result["id"], result)
        
        # 按照降序排序，更新得分组织输出
        sorted_scores = sorted(rrf_scores.items(), key=lambda s:s[1], reverse=True)[:candidate_k]
        candidates = [dict(merged[chunk_id], score=float(s)) for chunk_id,s in sorted_scores]
        return candidates

    def rerank(self, user_query, candidates, top_k):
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
            ref_text = f"【参考文档 {index+1}】[ID： {chunk['id']} | 路径： {meta['breadcrumb']}]\n{meta['raw_content']}\n\n"
            context += ref_text

        # 组织最终查询内容：① 限定角色与语气 ② 注入结构化的检索上下文 ③ 明确引用规则 ④ 严禁自由发挥或推测，防幻觉
        q_context = f"""基于以下参考资料回答问题。如果提供的上下文中未包含答案所需的信息，请明确回答‘知识库中未找到相关信息’，严禁自由发挥或推测。
        在回答的每一个关键陈述或结论句末，必须标注所参考的文档ID，格式为在句号前加 [chunk_id]，例如：需调大 efConstruction 参数 [reference_index#c005]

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
            extra_body={"thinking":{"type":"disabled"}},
            max_tokens = 800,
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
                    "summary":meta.get("summary", ""),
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
    query = "HNSW efConstruction 的默认值与作用"
    test_advanced_rag(query="Milvus 如何与 Unreal Engine 5 物理引擎做跨进程绑定")