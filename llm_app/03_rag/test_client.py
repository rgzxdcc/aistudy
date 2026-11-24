import json
import time
import requests

def ask(query, session_id="s1"):
    url = "http://127.0.0.1:8000/ask"
    try:
        resp = requests.post(url, json={"query":query, "session_id":session_id}, stream=True, timeout=120)
    except requests.exceptions.RequestException as e:
        print(f"[连接失败] {type(e).__name__}: {e}")
        return

    if resp.status_code != 200:
        print(f"[HTTP {resp.status_code}] {resp.text[:300]}")
        resp.close()
        return

    event = None
    for line in resp.iter_lines(decode_unicode=True):
        line = line.strip()
        if not line:
            event = None
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = json.loads(line[5:].strip())
            if event == "token":
                print(data.get("t", ""), end="", flush=True)
            elif event == "retrieval":
                print(f"\n[检索] {data.get('chunks', 0)} 块，{data.get('retrieval_ms', 0)}ms\n")
            elif event == "citations":
                print(f"\n\n[引用 {len(data)} 条]")
                for c in data:
                    flag = "" if c.get("summary") else "（无摘要）"
                    print(f"    -{c.get('chunk_id', '?')} {c.get('breadcrumb', '')}{flag}")
            elif event == "error":
                print(f"\n[错误] {data.get('msg', '')}")
            elif event == "done":
                print(f"\n[完成] 总耗时 {data.get('total_ms', 0)}ms，"
                      f"{data.get('chars', 0)} 字，引用 {data.get('citations', 0)} 条")

    resp.close()
    print()

session_id = f"t{int(time.time())}"
ask("HNSW 的 efConstruction 有什么作用", session_id)
ask("那它的默认值是多少", session_id)