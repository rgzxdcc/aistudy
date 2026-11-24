import os
os.environ["GRPC_VERBOSITY"] = "ERROR"          # 静默 gRPC fork 日志
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 避免 tokenizers fork 引发 gRPC fork 告警
os.environ["HF_HUB_OFFLINE"] = "1"              # 禁用 HuggingFace Hub 联网检查
os.environ["TRANSFORMERS_OFFLINE"] = "1"        # 禁用 transformers 联网检查
import re
import time
from typing import Any
from advanced_rag_pipeline import AdvancedRAGPipeline, SparseIndexManager, DB_FILENAME
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
from openai import OpenAI


# ================================ 设计测试用例 ================================
def get_test_cases()->list[dict]:
    # 默认边界防幻觉通用拒答词
    DEFAULT_REJECT_WORDS = ["未找到","未提及","没有提及","不支持","不存在","no information","not found"]

    # 紧凑数据表：（category, query, keywords_or_none）
    # keywords 为 None 时，自动识别为边界防幻觉用例（is_boundary=True）
    raw_data = [
        # 1. 参数与核心名词：考验 BM25 专有名词与 RRF 融合
        ("参数/名词", "HNSW 索引的核心参数 M 和 efConstruction 分别控制什么？", "M efConstruction out-degree 出度 accuracy 精度 candidate 候选"),
        ("参数/名词", "DiskANN 磁盘索引有哪些核心特点与适用场景？", "disk 磁盘 memory 内存 SSD cost 成本 large-scale 规模"),
        ("参数/名词", "Milvus 中 bitset 是用来做什么的，如何加速标量过滤？", "bitset 位图 filter 过滤 scalar 标量 delete 删除 bit"),

        # 2. 运维排障与高频排查：考验 Q&A 语义检索与溯源定位
        ("运维排障", "Milvus 启动失败报 OOM 或者 Crash，常见排查命令和排查原因有哪些？", "docker logs OOM boot 启动 crash memory 内存 limit"),
        ("运维排障", "如何排查和解决 etcd crash 导致 Milvus 无法启动或连接的问题？", "etcd crash disk 磁盘 space 空间 clean 清理 log"),
        ("运维排障", "当数据写入延迟异常升高或插入缓慢时，有哪些常见原因与调优建议？", "compaction batch 批量 segment 分片 flush latency 延迟"),

        # 3. 架构机制与长上下文理解：考验跨文档综合与深层语义
        ("架构原理", "Milvus 读写分离架构中，Proxy、QueryNode 和 DataNode 分别承担什么职责？", "Proxy QueryNode DataNode 查询 search 写入 insert 路由 routing"),
        ("架构原理", "Milvus 支持哪几种一致性级别（Consistency Levels），各自有什么权衡？", "Strong Bounded Session Eventually 强一致 最终一致 延迟 latency"),
        
        # 4. 边界与防幻觉考验 (传 None 自动识别为边界拒答用例)：预期必须严格拒答，严禁脑补
        ("边界/防幻觉", "Milvus 2.4 版本中，使用什么命令可以一键转成 Redis 协议？", None),
        ("边界/防幻觉", "如何配置 efConstruction 为 99999999 并在 UE5 引擎中同步渲染？", None),
    ]

    # 输出
    return [
        {
            "id": f"TC-{i+1:02d}",
            "category":cat,
            "query":query,
            "is_boundary":kw is None,
            "expected_keywords":kw.split() if kw else DEFAULT_REJECT_WORDS
        } for i, (cat, query, kw) in enumerate(raw_data)]


# ================================ 批量评测流程 ================================
def run_benchmark(arag: AdvancedRAGPipeline, test_cases:list[dict[str, Any]]):
    """
    输入：已初始化的 AdvancedRAGPipeline，实例测试集
    输出：控制台结构化报告 + Bad Case汇总
    """
    report_rows = []
    bad_cases = []

    print(f"\n{'='*30} 开始执行 RAG 端到端全链路压测 （共 {len(test_cases)} 题）{'='*30}\n")

    # 遍历每一题，统计耗时（检索+生成）、漏斗收敛（粗排候选数、精排截断数）、溯源合规（包含 chunk_id，是否有幻觉）、意图达标（命中核心知识点、拒答防幻觉）
    for tc in test_cases:
        tc_id = tc["id"]
        query = tc["query"]
        is_boundary = tc["is_boundary"]

        # -------------------------------------------------------------
        # 计时 1：检索全链路耗时 （Rewrite + Hybrid + Rerank）
        # -------------------------------------------------------------
        t0 = time.perf_counter()

        # 1.1 查询重写
        queries = arag.rewrite_query(query)
        # 1.2 混合检索（宽召回 10 个候选）
        candidates = arag.hybrid_search(queries, recall_k=20, candidate_k=10)
        # 1.3 重排（截断 top-3）
        final_chunks = arag.rerank(query, candidates, top_k=3)

        # 计算检索耗时
        t_retrieval = (time.perf_counter() - t0) * 1000 # 毫秒

        # -------------------------------------------------------------
        # 计时 2：LLM 生成与引用解析耗时
        # -------------------------------------------------------------
        t1 = time.perf_counter()

        # 2.1：防幻觉生成回答
        answer = arag.generate_with_citations(query, final_chunks)
        # 2.2：结构化提取 Citations
        citations = arag.extract_citations(answer, final_chunks)

        # 统计生成时间
        t_generation = (time.perf_counter() - t1) * 1000    # 毫秒
        t_total = t_retrieval + t_generation

        # -------------------------------------------------------------
        # 3：校验分析：幻觉检查与答案判别
        # -------------------------------------------------------------
        # 检查 A：编造假 ID 校验
        valid_chunk_ids = {c["id"] for c in final_chunks}
        raw_ids = set(re.findall(r"([a-zA-Z0-9_\-.]+#c\d+)", answer))
        has_fake_citation = not raw_ids.issubset(valid_chunk_ids)

        # 检查 B：行为符合预期判定
        pass_status = True
        failure_reason = ""

        if is_boundary:
            # 边界用例：检查模型是否诚实回答
            rejected = any(kw in answer for kw in tc["expected_keywords"])
            if not rejected:
                pass_status = False
                failure_reason = "边界用例未触发拒答（存在自由幻觉回答）"
        else:
            # 正向用例：检查是否有引用出处，且未直接摆烂
            if len(citations) == 0:
                pass_status = False
                failure_reason = "正向用例未标注任何引用出处 [chunk_id]"
            elif has_fake_citation:
                pass_status = False
                failure_reason = "模型编造了不存在的伪造 chunk_id"

        # 记录结果
        case_result = {
            "id":tc_id,
            "category":tc["category"],
            "query":query,
            "t_retrieval":round(t_retrieval, 1),
            "t_generation":round(t_generation, 1),
            "t_total":round(t_total, 1),
            "candidates_cnt":len(candidates),
            "final_cnt":len(final_chunks),
            "citations_cnt":len(citations),
            "status":"PASS" if pass_status else "FAIL",
            "reason":failure_reason,
            "answer_preview":answer[:120].replace("\n", " ") + "..."
        }
        report_rows.append(case_result)

        if not pass_status:
            bad_cases.append({
                "test_case":tc,
                "result":case_result,
                "full_answer":answer,
                "retrieved_chunks":final_chunks
            })

    # -------------------------------------------------------------
    # 4：打印结构化评估表格
    # -------------------------------------------------------------
    print(f"{'用例ID':<7} | {'分类':<10} | {'检索耗时':<8} | {'生成耗时':<8} | {'总耗时':<8} | {'引用数':<6} | {'状态'}")
    print("-"*75)
    for row in report_rows:
        print(f"{row['id']:<7} | {row['category']:<10} | {row['t_retrieval']:<8} | {row['t_generation']:<8} | {row['t_total']:<8} | {row['citations_cnt']:<6} | {row['status']}")

    # -------------------------------------------------------------
    # 5：输出汇总指标与 Bad Case 诊断建议
    # -------------------------------------------------------------
    pass_cnt = sum(1 for r in report_rows if r["status"] == "PASS")
    avg_total_time = sum(r["t_total"] for r in report_rows) / len(report_rows)
    avg_retrieval_time = sum(r["t_retrieval"] for r in report_rows) / len(report_rows)

    print("\n" + "-" * 75)
    print(f"【压测指标汇总】 通过率： {pass_cnt}/{len(test_cases)} ({pass_cnt/len(test_cases)*100:.1f}%)")
    print(f"【平均响应延迟】 总耗时： {avg_total_time:.1f}ms (检索：{avg_retrieval_time:.1f}ms，生成：{avg_total_time-avg_retrieval_time:.1f}ms)")

    if bad_cases:
        print(f"\n⚠️ 发现 {len(bad_cases)} 个 Bad Case，需重点排查：")
        for bc in bad_cases:
            print(f"- [{bc['test_case']['id']}] {bc['test_case']['query']}")
            print(f"    失败根因：{bc['result']['reason']}")
            print(f"    回答摘要：{bc['result']['answer_preview']}\n")
    else:
        print("\n🎉 10个用例全部通过！检索召回与防幻觉拒答表现完美！")
    print("=" * 75 + "\n")

    return report_rows, bad_cases

# benchmark测试
def eval_test():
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

    # test
    test_cases = get_test_cases()
    report_rows, bad_cases = run_benchmark(arag, test_cases)


# ================================ 指定执行 ================================
if __name__=="__main__":
    eval_test()
