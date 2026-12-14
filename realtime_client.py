"""NewsPulse: real-time news topic classifier (RoBERTa-base).

Local:  pip install torch transformers gradio pandas
        python frontend/realtime_client.py
Model folder: MODEL_DIR env var, else Google Drive (Colab), else models/roberta.
"""
import html
import os
import tempfile
import time

import gradio as gr
import pandas as pd
import torch
from transformers import pipeline

DRIVE_DIR = "/content/drive/MyDrive/AG_News_models/roberta"
MODEL_DIR = os.environ.get("MODEL_DIR") or (DRIVE_DIR if os.path.isdir(DRIVE_DIR) else "models/roberta")

clf = pipeline("text-classification", model=MODEL_DIR, device=0 if torch.cuda.is_available() else -1)

STYLE = {  # label: (icon, color)
    "World": ("🌍", "#38bdf8"),
    "Sports": ("⚽", "#4ade80"),
    "Business": ("💼", "#fbbf24"),
    "Sci/Tech": ("🚀", "#c084fc"),
}
EXAMPLES = [
    "Manchester United beat Chelsea 2-1 in the Premier League",
    "Apple unveils a new chip that makes laptops faster",
    "Oil prices surge as company profits fall on Wall Street",
    "UN leaders meet to discuss a ceasefire in the Middle East",
]
COLUMNS = ["Headline", "Topic", "Confidence"]

CSS = """
.gradio-container {width:100% !important; max-width:1100px !important; margin: auto !important}
#hero {text-align:center; padding:28px; border-radius:20px; color:#fff;
  background:linear-gradient(120deg,#0ea5e9,#8b5cf6,#ec4899,#0ea5e9); background-size:300% 300%;
  animation:flow 8s ease infinite}
#hero h1 {color:#fff; font-size:2.4rem; margin:0}
#hero p {color:#fff; margin:6px 0 0}
@keyframes flow {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.card {width:100%; box-sizing:border-box; border-radius:18px; padding:20px; border:2px solid var(--c); box-shadow:0 0 26px -8px var(--c)}
.top {text-align:center; animation:pop .4s ease}
.top .icon {font-size:4rem; display:inline-block; animation:float 2.4s ease-in-out infinite}
.top .name {font-size:1.8rem; font-weight:800; color:var(--c)}
.np-bar {display:grid; grid-template-columns:110px 1fr 60px; gap:10px; align-items:center; margin-top:10px}
.track {height:12px; border-radius:9px; background:rgba(128,128,128,.22); overflow:hidden}
.fill {height:100%; border-radius:9px; animation:grow .5s ease-out}
.note {text-align:center; opacity:.65; margin-top:12px; font-size:.85rem}
@keyframes grow {from{width:0}}
@keyframes pop {from{transform:scale(.9);opacity:.3}}
@keyframes float {50%{transform:translateY(-8px)}}
"""

IDLE = ('<div class="card" style="--c:#64748b"><div class="top"><div class="icon">📰</div>'
        '<div>Start typing a headline…</div></div></div>')


def predict(text):
    """Return ({label: probability}, latency in ms)."""
    start = time.perf_counter()
    scores = clf(text, top_k=None, truncation=True, max_length=128)
    return {s["label"]: float(s["score"]) for s in scores}, (time.perf_counter() - start) * 1000


def render(text):
    if not text or not text.strip():
        return IDLE
    probs, ms = predict(text)
    best = max(probs, key=probs.get)
    icon, color = STYLE[best]
    sure = "High confidence" if probs[best] >= 0.8 else "⚠️ Not sure, keep typing"
    bars = "".join(
        f'<div class="np-bar"><span>{STYLE[n][0]} {n}</span><div class="track">'
        f'<div class="fill" style="width:{p * 100:.1f}%;background:{STYLE[n][1]}"></div></div>'
        f'<span>{p:.1%}</span></div>'
        for n, p in sorted(probs.items(), key=lambda kv: -kv[1]))
    return (f'<div class="card" style="--c:{color}"><div class="top"><div class="icon">{icon}</div>'
            f'<div class="name">{html.escape(best)}</div></div>{bars}'
            f'<div class="note">{sure} · {ms:.0f} ms · {len(text.split())} words</div></div>')


def save(text, history):
    """Add the current headline to the session history."""
    history = history or []
    if text and text.strip():
        probs, _ = predict(text)
        best = max(probs, key=probs.get)
        history = [[text.strip(), f"{STYLE[best][0]} {best}", f"{probs[best]:.1%}"]] + history
    return history, pd.DataFrame(history, columns=COLUMNS)


def auto_demo(history):
    """Type the example headlines by itself and classify them while typing."""
    history = history or []
    for sentence in EXAMPLES:
        words = sentence.split()
        for i in range(1, len(words) + 1):
            partial = " ".join(words[:i])
            yield partial, render(partial), history, pd.DataFrame(history, columns=COLUMNS)
            time.sleep(0.25)
        history, table = save(sentence, history)
        yield sentence, render(sentence), history, table
        time.sleep(1.5)


def classify_file(path):
    """Classify every row of a CSV file that has a 'text' column."""
    if path is None:
        return None, None
    df = pd.read_csv(path)
    if "text" not in df.columns:
        raise gr.Error("The CSV file needs a column named 'text'.")
    texts = df["text"].fillna("").astype(str).tolist()
    preds = clf(texts, truncation=True, max_length=128, batch_size=32)
    df["predicted_topic"] = [p["label"] for p in preds]
    df["confidence"] = [round(float(p["score"]), 4) for p in preds]
    out = os.path.join(tempfile.mkdtemp(), "predictions.csv")
    df.to_csv(out, index=False)
    return df.head(50), out


with gr.Blocks(title="NewsPulse") as demo:
    gr.HTML('<div id="hero"><h1>⚡ NewsPulse</h1><p>Real-time news topic classification · RoBERTa-base</p></div>')
    history = gr.State([])
    with gr.Tab("🔴 Live"):
        with gr.Row():
            with gr.Column(scale=1, min_width=380):
                box = gr.Textbox(lines=5, label="News headline", placeholder="Type in English…")
                with gr.Row():
                    keep = gr.Button("💾 Save to history", variant="primary")
                    clear = gr.Button("🧹 Clear")
                with gr.Row():
                    play = gr.Button("▶️ Auto demo")
                    stop = gr.Button("⏹ Stop")
                gr.Examples(EXAMPLES, inputs=box)
            with gr.Column(scale=1, min_width=380):
                result = gr.HTML(IDLE)
        table = gr.Dataframe(headers=COLUMNS, label="History", interactive=False)
    with gr.Tab("📂 Batch (CSV)"):
        upload = gr.File(label="CSV with a 'text' column", file_types=[".csv"], type="filepath")
        preview = gr.Dataframe(label="First 50 predictions", interactive=False)
        download = gr.File(label="Download all predictions")

    box.change(render, box, result, show_progress="hidden", trigger_mode="always_last")
    keep.click(save, [box, history], [history, table])
    running = play.click(auto_demo, history, [box, result, history, table], show_progress="hidden")
    stop.click(None, cancels=[running])
    clear.click(lambda: ("", IDLE), None, [box, result], cancels=[running])
    upload.change(classify_file, upload, [preview, download])

if __name__ == "__main__":
    in_colab = os.path.isdir("/content")
    demo.queue().launch(share=in_colab, css=CSS, theme=gr.themes.Soft())
