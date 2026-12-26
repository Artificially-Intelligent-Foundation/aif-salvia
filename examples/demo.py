"""Streaming client for the AIF reasoning gateway (port 8097)."""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8097/v1/chat/completions"


def run(question, reasoning_mode="summary", stream=True):
    body = {
        "model": "spark",
        "messages": [{"role": "user", "content": question}],
        "stream": stream,
        "reasoning_mode": reasoning_mode,
        "max_tokens": 400,
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    if not stream:
        out = json.loads(urllib.request.urlopen(req, timeout=600).read())
        m = out["choices"][0]["message"]
        print("[title]", m.get("reasoning_title"))
        print("[summary]", m.get("reasoning_content"))
        print("[content]", m.get("content"))
        return
    resp = urllib.request.urlopen(req, timeout=600)
    title, summary, content = "", "", ""
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            ev = json.loads(data)
        except Exception:
            continue
        ch = ev["choices"][0]
        d = ch.get("delta") or {}
        if d.get("reasoning_title"):
            title += d["reasoning_title"]
            print(f"\n[{time.time()-t0:5.2f}s TITLE] {d['reasoning_title']!r}", flush=True)
        if d.get("reasoning_content"):
            summary += d["reasoning_content"]
            print(f"[{time.time()-t0:5.2f}s SUM+] {d['reasoning_content']!r}", flush=True)
        if d.get("content"):
            content += d["content"]
            print(f"[{time.time()-t0:5.2f}s ANS+] {d['content']!r}", flush=True)
        if ch.get("finish_reason"):
            print(f"[{time.time()-t0:5.2f}s finish={ch['finish_reason']}]", flush=True)
    print("\n=== title:", title)
    print("=== summary:", summary)
    print("=== content:", content[:400])


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "A store sells 12 apples at $3 each and 7 oranges at $2 each. What is the total cost?"
    mode = sys.argv[2] if len(sys.argv) > 2 else "summary"
    run(q, mode)
