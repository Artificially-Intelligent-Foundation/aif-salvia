"""OpenAI-compatible gateway: replaces a reasoning model's reasoning_content with a live summary.

Upstream: any OpenAI-compatible reasoning model (DeepSeek, or a local llama-server).
The upstream's raw `reasoning_content` stream is fed into the Spark-1.7B streaming summarizer;
the client receives:
  - delta.reasoning_title   (short title, once, early)
  - delta.reasoning_content (summary deltas, streaming while the model is still thinking)
  - delta.content           (the answer, passed through)

Env: UPSTREAM_BASE_URL, UPSTREAM_API_KEY, UPSTREAM_MODEL, PORT (8097), SUMMARY_CHUNK_CHARS (120)
Request extra field: "reasoning_mode": "summary" (default) | "off"
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarizer import SummarizerSession, load_summarizer  # noqa: E402

UPSTREAM_BASE = os.environ.get("UPSTREAM_BASE_URL", "http://127.0.0.1:8091/v1").rstrip("/")
UPSTREAM_KEY = os.environ.get("UPSTREAM_API_KEY", "")
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL", "spark")
CHUNK_CHARS = int(os.environ.get("SUMMARY_CHUNK_CHARS", "120"))
PORT = int(os.environ.get("PORT", "8097"))

_model = _tok = _device = None


def get_model():
    global _model, _tok, _device
    if _model is None:
        _model, _tok, _device = load_summarizer()
    return _model, _tok, _device


def parse_target(text, first):
    """Extract title (first turn only) and summary from generated text."""
    title = ""
    m = re.search(r"<title>(.*?)(?:</title>|$)", text, re.S)
    if m:
        title = m.group(1).strip()
    m = re.search(r"<summary>(.*?)(?:</summary>|$)", text, re.S)
    summ = m.group(1).strip() if m else ""
    return title, summ


class SummaryStream:
    """Wraps a SummarizerSession and turns rolling summaries into client deltas."""

    def __init__(self, question):
        model, tok, device = get_model()
        self.s = SummarizerSession(question, model, tok, device).start()
        self.emitted = ""
        self.title = ""
        self.first = True
        self.seen = set()

    def feed(self, chunk):
        out = self.s.feed(chunk)
        title, summ = parse_target(out, self.first)
        self.first = False
        events = []
        if title and title != self.title:
            self.title = title
            events.append(("reasoning_title", title))
        if summ:
            if self.first:
                delta = summ
                self.emitted = summ
            elif summ.startswith(self.emitted):
                delta = summ[len(self.emitted):]
                self.emitted = summ
            else:
                delta = summ
                self.emitted += summ
            if delta and delta.strip() and delta.strip() not in self.seen:
                self.seen.add(delta.strip())
                events.append(("reasoning_content", delta))
        return events


def upstream_request(body, stream):
    payload = {
        "model": UPSTREAM_MODEL or body.get("model"),
        "messages": body.get("messages", []),
        "temperature": body.get("temperature", 0.6),
        "stream": stream,
    }
    if body.get("max_tokens"):
        payload["max_tokens"] = body["max_tokens"]
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    req = urllib.request.Request(
        UPSTREAM_BASE + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {UPSTREAM_KEY}"} if UPSTREAM_KEY else {})},
    )
    return urllib.request.urlopen(req, timeout=300)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok", "upstream": UPSTREAM_BASE})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": UPSTREAM_MODEL, "object": "model"}]})
        return self._json(404, {"error": "not found"})

    # ---- SSE helpers
    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())
        self.wfile.flush()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": "not found"})
        mode = body.get("reasoning_mode", "summary")
        stream = bool(body.get("stream", False))
        msgs = body.get("messages", [])
        question = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                question = m.get("content") if isinstance(m.get("content"), str) else str(m.get("content"))
                break
        model_name = UPSTREAM_MODEL or body.get("model")

        try:
            if not stream:
                resp = upstream_request(body, False)
                out = json.loads(resp.read())
                ch = out["choices"][0]
                msg = ch.get("message", {})
                raw = msg.get("reasoning_content") or msg.get("reasoning") or ""
                if mode == "summary" and raw:
                    ss = SummaryStream(question)
                    summ = ""
                    for i in range(0, len(raw), CHUNK_CHARS):
                        for k, v in ss.feed(raw[i:i + CHUNK_CHARS]):
                            if k == "reasoning_content":
                                summ = ss.emitted
                    msg.pop("reasoning", None)
                    msg["reasoning_content"] = summ
                    msg["reasoning_title"] = ss.title
                else:
                    msg.pop("reasoning_content", None)
                    msg.pop("reasoning", None)
                out["model"] = model_name
                return self._json(200, out)

            # ---- streaming
            resp = upstream_request(body, True)
            self._sse_start()
            cid = "chatcmpl-" + str(int(time.time() * 1000))
            created = int(time.time())

            def chunk(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": model_name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            ss = SummaryStream(question) if mode == "summary" else None
            buf = ""
            reasoning_seen = False
            flushed = False

            def flush_buffer():
                nonlocal buf
                if not buf or ss is None:
                    buf = ""
                    return
                for k, v in ss.feed(buf):
                    self._sse(chunk({k: v}))
                buf = ""

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                ch = ev["choices"][0] if ev.get("choices") else {}
                d = ch.get("delta") or {}
                rc = d.get("reasoning_content")
                if rc is None:
                    rc = d.get("reasoning")
                if rc:
                    reasoning_seen = True
                    if mode == "summary":
                        buf += rc
                        # flush at sentence-ish boundaries or size threshold
                        if len(buf) >= CHUNK_CHARS or buf.rstrip().endswith((".", "!", "?", "\n")):
                            flush_buffer()
                c = d.get("content")
                if c:
                    if mode == "summary" and not flushed:
                        flush_buffer()
                        flushed = True
                    self._sse(chunk({"content": c}))
                if ch.get("finish_reason"):
                    if mode == "summary" and not flushed:
                        flush_buffer()
                        flushed = True
                    self._sse(chunk({}, ch.get("finish_reason")))
                    break
            if mode == "summary" and not flushed:
                flush_buffer()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:400]
            return self._json(e.code, {"error": {"message": f"upstream HTTP {e.code}: {detail}"}})
        except Exception as e:
            return self._json(500, {"error": {"message": f"{type(e).__name__}: {e}"}})


if __name__ == "__main__":
    get_model()
    print(f"gateway http://127.0.0.1:{PORT} -> upstream {UPSTREAM_BASE}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
