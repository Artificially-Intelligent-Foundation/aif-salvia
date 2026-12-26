"""Charts for the AIF Salvia model card (white bg, Plus Jakarta Sans, flat colours)."""
from PIL import Image, ImageDraw, ImageFont

FONT = "safety/fonts/PlusJakartaSans.ttf"
S = 2
BG, INK, MUTED, SUB, LINE = "#ffffff", "#0b1220", "#64748b", "#94a3b8", "#e2e8f0"
ACCENT = "#6ea8ff"


def F(size, weight):
    f = ImageFont.truetype(FONT, size * S)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    return f


def new(w, h):
    img = Image.new("RGB", (w * S, h * S), BG)
    return img, ImageDraw.Draw(img)


def T(d, x, y, s, size, weight, color, anchor="ls"):
    d.text((x * S, y * S), s, font=F(size, weight), fill=color, anchor=anchor)


def R(d, x0, y0, x1, y1, fill, outline=None, r=0, w=2):
    d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=r * S, fill=fill, outline=outline, width=w * S)


def arrow(d, x0, y0, x1, y1, color=INK, w=3, head=14):
    import math
    d.line([(x0 * S, y0 * S), (x1 * S, y1 * S)], fill=color, width=w * S)
    ang = math.atan2(y1 - y0, x1 - x0)
    for da in (2.6, -2.6):
        d.line([(x1 * S, y1 * S), ((x1 + head * math.cos(ang + da)) * S, (y1 + head * math.sin(ang + da)) * S)], fill=color, width=w * S)


def save(img, w, h, path):
    img.resize((w, h), Image.LANCZOS).save(path)
    print("wrote", path)


def banner():
    img, d = new(1600, 420)
    T(d, 90, 200, "AIF Salvia", 76, 800, INK)
    T(d, 90, 262, "Streaming reasoning summarizer", 28, 500, MUTED)
    save(img, 1600, 420, "aif_salvia/charts/banner.png")


def pipeline():
    W, H = 1600, 700
    img, d = new(W, H)

    def box(x, y, w, h, title, sub):
        R(d, x, y, x + w, y + h, "#ffffff", LINE, r=20, w=2)
        T(d, x + 24, y + 46, title, 26, 700, INK)
        T(d, x + 24, y + 78, sub, 18, 500, MUTED)

    # grid layout: client | gateway | upstream ; summarizer below gateway
    box(60, 270, 240, 120, "Client", "OpenAI SDK")
    box(430, 270, 340, 120, "Gateway", "/v1/chat/completions")
    box(940, 270, 560, 120, "Upstream reasoning model", "DeepSeek · stream=true")
    box(430, 520, 340, 120, "AIF Salvia", "Spark-X2.6-1.7B · persistent KV")

    # client <-> gateway
    arrow(d, 300, 310, 430, 310)
    T(d, 365, 298, "prompt", 15, 500, SUB, anchor="ms")
    arrow(d, 430, 360, 300, 360)
    T(d, 365, 386, "title · summary · answer", 15, 500, SUB, anchor="ms")
    # gateway <-> upstream
    arrow(d, 770, 310, 940, 310)
    T(d, 855, 298, "stream=true", 15, 500, SUB, anchor="ms")
    arrow(d, 940, 360, 770, 360)
    T(d, 855, 386, "reasoning_content (raw)", 15, 500, SUB, anchor="ms")
    # gateway <-> summarizer (vertical)
    arrow(d, 520, 390, 520, 520)
    T(d, 508, 455, "reasoning chunks", 15, 500, SUB, anchor="rm")
    arrow(d, 680, 520, 680, 390)
    T(d, 692, 455, "title + summary deltas", 15, 500, SUB, anchor="lm")

    save(img, W, H, "aif_salvia/charts/pipeline.png")


def timeline():
    W, H = 1600, 700
    img, d = new(W, H)
    T(d, 90, 96, "Streaming timeline", 34, 700, INK)
    T(d, 1510, 96, "DeepSeek v4.1 flash + AIF Salvia", 20, 500, MUTED, anchor="rs")

    x0, x1 = 300, 1510
    tmax = 6.0
    y_axis = 560

    def X(t):
        return x0 + (t / tmax) * (x1 - x0)

    for t in range(0, 7):
        gx = X(t)
        d.line([(gx * S, 160 * S), (gx * S, y_axis * S)], fill="#f1f5f9", width=1 * S)
        T(d, gx, y_axis + 30, f"{t}s", 16, 500, SUB, anchor="ms")
    T(d, (x0 + x1) / 2, y_axis + 70, "time since request", 18, 500, MUTED, anchor="ms")

    rows = [
        ("reasoning_title", 210, [(3.50, "Who is the oldest", 14, 34, "ls")]),
        ("reasoning_content", 340, [(3.50, "I'm following the age comparisons…", 14, 34, "ls"),
                                     (5.13, "The chain leads to Alice as the oldest.", -14, 72, "rs")]),
        ("content", 470, [(5.46, "The oldest is Alice.", -14, 34, "rs")]),
    ]
    for name, y, pts in rows:
        T(d, 90, y + 6, name, 20, 600, INK, anchor="lm")
        d.line([(x0 * S, y * S), (x1 * S, y * S)], fill=LINE, width=2 * S)
        for t, label, dx, dy, anchor in pts:
            gx = X(t)
            r = 9
            d.ellipse([(gx - r) * S, (y - r) * S, (gx + r) * S, (y + r) * S], fill=ACCENT)
            T(d, gx, y - 26, f"{t:.2f}s", 15, 600, MUTED, anchor="ms")
            T(d, gx + dx, y + dy, label, 15, 500, SUB, anchor=anchor)
    save(img, W, H, "aif_salvia/charts/timeline.png")


if __name__ == "__main__":
    banner()
    pipeline()
    timeline()
