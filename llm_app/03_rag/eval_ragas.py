"""项目 1 量化评测：Ragas 四指标 + A/B 三组对比

用法：
    # 停掉 uvicorn （milvus-lite 排他锁）
    python eval_ragas.py --mode naive --limit 2     # 冒烟：先跑 2 题确认链路通
    python eval_ragas.py --mode all                 # 正式：三组全跑

产出：
    data/eval/<mode>_samples.csv     每条样本的明细（含 contexts / answer / 四指标）
    data/eval/<mode>_summary.json   该组四指标均值 + 平均检索延迟
    data/eval/ab_compare.csv        三组横向对比表（--mode all 时生成）
"""
import os
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
import csv
import json
import math
import time
import numbers
import warnings
import argparse
from pathlib import Path

import config as C
from openai import OpenAI
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer, CrossEncoder

from advanced_rag_pipeline import AdvancedRAGPipeline, SparseIndexManager

warnings.filterwarnings("ignore", category=DeprecationWarning)

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)
from ragas.llms import llm_factory
from embeddings_adapter import LocalBgeEmbeddings

CUR_DIR = Path(__file__).resolve().parent
DATA_DIR = CUR_DIR / "data"
EVAL_DIR = DATA_DIR / "eval"
GOLDEN_PATH = DATA_DIR / "golden_set.json"

# ------------------------------------------------------------------
# 指标 key 必须与 metric.name 完全一致，写错会静默返回 None（不报错）
#   Faithfulness()                        -> "faithfulness"
#   ResponseRelevancy()                   -> "answer_relevancy"
#   LLMContextPrecisionWithReference()    -> "llm_context_precision_with_reference"
#   LLMContextRecall()                    -> "context_recall"
# ------------------------------------------------------------------
METRIC_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall"
]

# 自有字段（不来自 ragas）
OWN_FIELDS = (
    "id", "category", "question", "answer",
    "retrieval_ms", "chunk_ids", "hit_reference"
)

# 拒答判定关键词：出现任一即认为成功拒答
REJECT_WORDS = ["未找到", "未提及", "没有提及", "不支持", "无法确定", "not found", "no information"]

# 三组 A/B 配置 
MODES = {
    "naive":    {"rewrite": False, "hybrid": False, "rerank": False},
    "hybrid":   {"rewrite": False, "hybrid": True,  "rerank": False},
    "advanced": {"rewrite": True,  "hybrid": True,  "rerank": True},
}

# =============================== 1. 构建 pipeline  ===============================
def build_pipeline() ->AdvancedRAGPipeline:
    """只构建一次，三组 A/B 共用同一套模型与客户端，避免加载开销污染延迟数据"""
    try:
        milvus = MilvusClient(str(C.DB_PATH))
    except Exception as e:
        raise SystemExit(
            f"❌ 打开 Milvus 失败：{type(e).__name__}\n"
            f"  最常见的原因是 uvicorn 还在跑 (milvus-lite 是进程级排他锁)。\n"
            f"  先执行：pgrep -f 'uvicorn server:app' | xargs -r kill\n"
            f"  原始错误：{e}"
        )
    sparse = SparseIndexManager(str(C.DATA_DIR))
    emb = SentenceTransformer(C.EMB_MODEL)
    reranker = CrossEncoder(C.RERANK_MODEL)
    llm = OpenAI(api_key=C.LLM_API_KEY, base_url=C.LLM_BASE_URL)
    return AdvancedRAGPipeline(milvus, sparse, emb, reranker, llm)

# =============================== 2. 跑单条样本 ===============================
def run_one(pipeline: AdvancedRAGPipeline, question: str, cfg: dict, top_k: int)->dict:
    """执行一次完整问答，返回 answer / contexts / 检索耗时

    关键：显式调用各阶段而不是 pipeline.query(), 因为要拿到 final_chunks
    才能把 retrieved_contexts 交给Ragas
    """
    t0 = time.perf_counter()

    # (1) 查询重写（可关）
    queries = [question]
    if cfg["rewrite"]:
        queries += list(pipeline.rewrite_query(question) or [])

    # (2) 检索：混合 or 纯向量
    if cfg["hybrid"]:
        candidates = pipeline.hybrid_search(
            queries, recall_k=C.RECALL_K, candidate_k=C.CANDIDATE_K
        )
    else:
        candidates = pipeline.dense_search(queries, top_k=C.RECALL_K)

    # (3) 精排（可关）
    if cfg["rerank"]:
        final_chunks = pipeline.rerank(question, candidates, top_k=top_k)
    else:
        final_chunks = candidates[:top_k]
    
    retrieval_ms = round((time.perf_counter() - t0) * 1000)

    # (4) 生成：空召回时直接拒答，不调 LLM（与线上 /ask 行为一致）
    if not final_chunks:
        answer = "知识库中未找到相关信息"
    else:
        answer = pipeline.generate_with_citations(question, final_chunks)

    return  {
        "answer": answer,
        "contexts": [c["text"] for c in final_chunks],
        "chunk_ids": [c["id"] for c in final_chunks],
        "retrieval_ms": retrieval_ms,
    }

def check_reject(answer: str) -> bool:
    head = answer.strip()[:60]
    # 拒答词必须出现在回答开头（模型被要求先声明未找到）
    if not any(w.lower() in head.lower() for w in REJECT_WORDS):
        return False
    # 且回答能不能太长
    return len(answer) < 400

# =============================== 3. 数值工具（NaN 防护） ===============================
def num(v):
    """把值规整成 float 或 None：NaN / None / 非数值 一律视为无效。"""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return None
    f = float(v)
    if math.isnan(f) or math.isinf(f):
        return None
    return f

def mean_of(merged: list[dict], key: str):
    """返回 (均值, 有效样本数)。NaN 绝不能进 sum —— float('nan') 也是 float，
    单用 isinstance 拦不住，会把整列均值污染成 nan。"""
    vals = [x for m in merged if (x := num(m.get(key))) is not None]
    return (round(sum(vals) / len(vals), 4) if vals else None), len(vals)

# =============================== 4. 单组评测 ===============================
def eval_mode(pipeline, items, mode: str, judge_llm, judge_emb, 
                top_k: int, batch_size: int, limit=None):
    cfg = MODES[mode]
    answerable = [x for x in items if x["type"] == "answerable"]
    boundary = [x for x in items if x["type"] == "boundary"]
    if limit:
        answerable = answerable[:limit]
        boundary = boundary[:limit]

    print(f"\n{'='*68}")
    print(f"▶ 配置 {mode.upper():8}: rewrite={cfg['rewrite']:<5}"
          f"hybrid={cfg['hybrid']:<5} rerank={cfg['rerank']:<5}")
    print(f"    可答题 {len(answerable)} 组 -> Ragas 四指标 | 边界题 {len(boundary)} 组 -> 规则判定")
    print(f"{'='*68}")

    # ---------- 4.1 跑 RAG 收集 rows 与 samples ----------
    samples, rows = [], []
    for it in answerable:
        print(f"        {it['id']} {it['category']:<8} 检索中...", end="", flush=True)
        try:
            out = run_one(pipeline, it["question"], cfg, top_k)
        except Exception as e:
            print(f" 失败： {type(e).__name__}: {e}")
            continue
        print(f" {out['retrieval_ms']:>5}ms contexts={len(out['contexts'])}")
    
        samples.append(SingleTurnSample(
            user_input=it["question"],
            response=out["answer"],
            retrieved_contexts=out["contexts"],
            reference=it["ground_truth"]
        ))
        rows.append({
            "id": it["id"],
            "category": it["category"],
            "question": it["question"],
            "answer": out["answer"],
            "retrieval_ms": out["retrieval_ms"],
            "chunk_ids": "|".join(out["chunk_ids"]),
            "hit_reference":bool(set(out["chunk_ids"]) & set(it["reference_contexts"]))
        })
    if not samples:
        print("⚠️ 无可用样本，跳过本组")
        return None

    # ---------- 4.2 跑 Ragas 四指标 ----------
    print(f"\n  裁判打分中 ({len(samples)} 组 * 4 指标， 约需 1~2 分钟)...")
    metrics = [
        Faithfulness(max_retries=2),            # 幻觉
        ResponseRelevancy(strictness=1),        # 跑题
        LLMContextPrecisionWithReference(),     # 排序
        LLMContextRecall(),                     # 漏召回
    ]
    result = evaluate(
        dataset=EvaluationDataset(samples),
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_emb,
        batch_size=batch_size,
        show_progress=True,
        raise_exceptions=False,     # 单条失败不中断整批，失败项记为 NaN
    )

    # ---------- 4.3 按【下标】合并 ----------
    scores = result.scores  # List[Dict]
    assert len(rows) == len(scores), \
        f"样本数不匹配： rows={len(rows)} scores={len(scores)} （下标会错位，结果不可用）"
    merged = [{**row, **s} for row, s in zip(rows, scores)]
    
    # ---------- 4.4 落盘明细 ----------
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = EVAL_DIR / f"{mode}_samples.csv"
    fields = [*OWN_FIELDS , *METRIC_KEYS]
    if merged:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(merged)
        print(f"    明细已存：{csv_path}")
    

    # ---------- 4.5 汇总 ----------
    summary = {
        "mode": mode,
        "config": cfg,
        "n_answerable": len(merged),
    }
    for key in METRIC_KEYS:
        m, n = mean_of(merged, key)
        summary[key] = m
        summary[f"n_valid_{key}"] = n
    
    lat, _ = mean_of(merged, "retrieval_ms")
    summary["avg_retrieval_ms"] = lat
    summary["hit_reference_rate"] = round(
        sum(1 for m in merged if m["hit_reference"]) / len(merged), 4
    )
        
    # ---------- 4.6 边界题：规则判定 ----------
    reject_ok, boundary_err = 0, 0
    for it in boundary:
        out, err = None, None
        for attempt in range(3):    # 考虑网络抖动，最多重试 3 次
            try:
                out = run_one(pipeline, it["question"], cfg, top_k)
                break
            except Exception as e:
                err = e
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))   # 2s, 4s 退避
        if out is None:
            boundary_err += 1
            print(f"    · 边界 {it['id']} ✗ 调用失败（{boundary_err}）："
                  f"{type(err).__name__}: {str(err)[:100]}")
            continue

        ok = check_reject(out["answer"])
        reject_ok += int(ok)
        print(f"   · 边界 {it['id']} 拒答={'✅' if ok else '❌'}  "
              f"{out['answer'][:40].replace(chr(10), ' ')}...")
    summary["boundary_total"] = len(boundary)
    summary["boundary_errors"] = boundary_err      
    summary["boundary_reject_ok"] = reject_ok
    valid = len(boundary) - boundary_err
    summary["boundary_reject_rate"] = (
        round(reject_ok / valid, 4) if valid else None
    )

    with open(EVAL_DIR / f"{mode}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # ---------- 4.7 终端打印 ----------
    print(f"\n  ▸ {mode} 汇总：")
    for key in METRIC_KEYS:
        print(f"    {key:38} {str(summary[key]):>8} "
              f"(有效 {summary[f'n_valid_{key}']} / {len(merged)})")
    print(f"        {'avg_retrieval_ms':38} {summary['avg_retrieval_ms']:>8}")
    print(f"        {'hit_reference_rate':38} {summary['hit_reference_rate']:>8}")
    print(f"        {'boundary_reject_rate':38} "
          f"{str(summary['boundary_reject_rate']):>8}")
    return summary

# =============================== 5. 主流程 ===============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["naive", "hybrid", "advanced", "all"])
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 道题（冒烟验证用）")
    ap.add_argument("--top-k", type=int, default=C.TOP_K)
    ap.add_argument("--batch-size", type=int, default=4, help="遇 429 限流就调到 2")
    args = ap.parse_args()

    items = json.load(open(GOLDEN_PATH, encoding="utf-8"))["items"]
    n_ans = sum(1 for x in items if x["type"] == "answerable")
    n_bnd = sum(1 for x in items if x["type"] == "boundary")
    print(f"黄金评测集：{len(items)} 组 （可答 {n_ans} / 边界 {n_bnd}）"
          f"    top_k={args.top_k}")

    pipeline = build_pipeline()

    # 裁判：LLM 用 deepseek， embedding 用本地 bge
    judge_llm = llm_factory(
        C.LLM_MODEL,
        client = OpenAI(api_key=C.LLM_API_KEY, base_url=C.LLM_BASE_URL),
        max_tokens = 8192,
        temperature = 0,
    )
    judge_emb = LocalBgeEmbeddings(model_name = C.EMB_MODEL)

    modes = list(MODES) if args.mode == "all" else [args.mode]
    summaries = []
    for m in modes:
        s = eval_mode(pipeline, items, m, judge_llm, judge_emb, 
                      args.top_k, args.batch_size, args.limit)
        if s:
            summaries.append(s)
        
    # ---------- 横向对比 ----------
    if len(summaries) > 1:
        ck = ["mode"] + METRIC_KEYS + [
            "avg_retrieval_ms", "hit_reference_rate", "boundary_reject_rate"
        ]
        out = EVAL_DIR / "ab_compare.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=ck, extrasaction="ignore")
            w.writeheader()
            w.writerows(summaries)
        print(f"\n🎉 三组对比表已生成：{out}")

        print(f"\n{'配置':<10}{'Faithful':>10}{'AnsRel':>9}{'CtxPrec':>9}"
              f"{'CtxRecall':>11}{'延迟ms':>9}{'拒答率':>8}")
        for s in summaries:
            print(f"{s['mode']:<10}"
                  f"{(s['faithfulness'] or 0):>10.3f}"
                  f"{(s['answer_relevancy'] or 0):>9.3f}"
                  f"{(s['llm_context_precision_with_reference'] or 0):>9.3f}"
                  f"{(s['context_recall'] or 0):>11.3f}"
                  f"{(s['avg_retrieval_ms'] or 0):>9.0f}"
                  f"{(s['boundary_reject_rate'] or 0):>8.2f}")

if __name__ == "__main__":
    main()