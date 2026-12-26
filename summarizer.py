"""Streaming reasoning summarizer: Spark-1.7B + LoRA (title + rolling summary).

A session takes a question and then raw reasoning chunks as they arrive (from another
model's stream), and yields summary text increments. One persistent KV cache per session.

    s = SummarizerSession("What is 17*23?")
    for piece in s.feed("First, 17 * 20 = 340. "):
        ...
    for piece in s.finish():
        ...
"""
import glob
import os
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Spark chat template (thinking off), replicated from the model's chat_template.jinja
BOS = "<｜start▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
BOT = "<|Bot|>"
USER = "<|User|>"
TOOL = "<|Tool|>"
SYS_TAG = "<|System|>"
THINK_CLOSE = "</think>"


def render_segments(messages):
    segs = []
    first = messages[0] if messages else None
    system = first["content"] if first and first["role"] == "system" else ""
    sys_text = BOS + SYS_TAG + "\n" + "you are a helpful assistant."
    if system:
        sys_text += "\n\n" + system
    sys_text += EOS
    segs.append(("system", sys_text, False))
    for i, m in enumerate(messages):
        if m["role"] == "system":
            if i == 0:
                continue
            segs.append(("system", BOS + SYS_TAG + "\n" + m["content"] + EOS, False))
        elif m["role"] == "user":
            segs.append(("user", BOS + USER + m["content"] + EOS, False))
        elif m["role"] == "assistant":
            segs.append(("assistant", BOS + BOT + THINK_CLOSE + m["content"] + EOS, True))
        elif m["role"] == "tool":
            segs.append(("tool", BOS + TOOL + "<tool_response>" + m["content"] + "</tool_response>" + EOS, False))
    return segs


def render_prompt(messages):
    return "".join(t for _, t, _ in render_segments(messages)) + BOS + BOT + THINK_CLOSE

SYS = (
    "You summarize the reasoning of another model as it streams in. Keep decisions, numbers and conclusions. "
    "Never answer the question yourself. First update: reply with <title>a short title</title><summary>a compact summary</summary>. "
    "Later updates: reply with only <summary>the updated compact summary</summary>."
)

GEN_PROMPT = BOS + BOT + THINK_CLOSE


def latest_adapter(base="compactor/lora"):
    if os.path.isdir(base) and os.path.exists(os.path.join(base, "adapter_config.json")):
        return base
    steps = sorted(glob.glob(os.path.join(base, "step_*")), key=lambda p: int(p.rsplit("_", 1)[-1]))
    return steps[-1] if steps else None


class SummarizerSession:
    def __init__(self, question, model=None, tok=None, device=None, max_new=64, temperature=0.0, max_len=1024):
        self.model = model
        self.tok = tok
        self.device = device
        self.question = question
        self.max_new = max_new
        self.temperature = temperature
        self.max_len = max_len
        self.past = None
        self.pos = 0
        self.messages = [{"role": "system", "content": SYS}]
        self.turn = 0
        self.last_summary = ""
        self.title = ""

    # -- model plumbing
    def _forward(self, ids):
        t = torch.tensor([ids], device=self.device)
        out = self.model(input_ids=t, past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        self.pos += len(ids)
        return out.logits[:, -1, :].float()

    @torch.no_grad()
    def _generate(self):
        gen = torch.Generator(device="cpu").manual_seed(0)
        logits = self._last_logits
        out_ids = []
        for _ in range(self.max_new):
            if self.temperature <= 0:
                nxt = int(torch.argmax(logits, dim=-1).item())
            else:
                probs = torch.softmax(logits / self.temperature, dim=-1).cpu()
                nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            if nxt == 1:  # EOS
                out_ids.append(1)
                self._last_logits = self._forward([1])
                break
            out_ids.append(nxt)
            logits = self._last_logits = self._forward([nxt])
            text = self.tok.decode(out_ids, skip_special_tokens=True)
            if "</summary>" in text:
                break
        else:
            pass
        if out_ids and out_ids[-1] != 1:
            self._last_logits = self._forward([1])  # close the assistant turn with EOS
        text = self.tok.decode(out_ids, skip_special_tokens=True)
        return text

    def _ensure_capacity(self, extra):
        if self.pos + extra <= self.max_len:
            return
        # simple context guard: stop feeding (session effectively frozen)
        raise RuntimeError("summarizer context full")

    def start(self):
        """No prefill; the first feed() sends system + user turn."""
        return self

    def feed(self, chunk_text):
        """Feed a new raw reasoning chunk; return the generated text (title+summary on turn 0,
        summary update afterwards)."""
        chunk_text = chunk_text.strip()
        if not chunk_text:
            return ""
        if self.turn == 0:
            self.messages.append({"role": "user", "content": f"Question: {self.question}\n\nReasoning so far:\n{chunk_text}"})
            prompt = render_prompt(self.messages)
            ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        else:
            user_text = (f"Question: {self.question}\n\nPrevious summary:\n{self.last_summary}\n\n"
                         f"New reasoning:\n{chunk_text}")
            turn = BOS + USER + user_text + EOS + GEN_PROMPT
            ids = self.tok(turn, add_special_tokens=False)["input_ids"]
        self._ensure_capacity(len(ids) + self.max_new + 8)
        self._last_logits = self._forward(ids)
        text = self._generate()
        self.turn += 1
        m = re.search(r"<summary>(.*?)(?:</summary>|$)", text, re.S)
        if m:
            self.last_summary = m.group(1).strip()
        t = re.search(r"<title>(.*?)(?:</title>|$)", text, re.S)
        if t:
            self.title = t.group(1).strip()
        return text

    def finish(self):
        """Optional final flush (no extra generation by default)."""
        return ""


def load_summarizer(model_dir=None, adapter=None, device=None):
    model_dir = model_dir or os.environ.get("COMPACTOR_MODEL_DIR") or os.path.join(HERE, "model")
    if adapter is None:
        adapter = os.environ.get("COMPACTOR_ADAPTER") or ""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model = model.to(device).eval()
    return model, tok, device


if __name__ == "__main__":
    import time
    t0 = time.time()
    model, tok, device = load_summarizer()
    print("loaded in", round(time.time() - t0, 1), "s", device, flush=True)
    q = "A store sells 12 apples at $3 each and 7 oranges at $2 each. What is the total cost?"
    s = SummarizerSession(q, model, tok, device).start()
    chunks = ["First, the apples: 12 apples at $3 each, so 12 times 3 equals 36 dollars.",
              "Next, the oranges: 7 oranges at $2 each, so 7 times 2 equals 14 dollars.",
              "Now add the two costs: 36 plus 14 equals 50. So the total cost is $50."]
    for c in chunks:
        t = time.time()
        out = s.feed(c)
        print(f"[feed {time.time()-t:.2f}s] ->", repr(out[:300]), flush=True)
    print("title:", s.title, "| last summary:", s.last_summary)
