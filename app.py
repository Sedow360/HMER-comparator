"""
app.py - Gradio UI: upload -> auto-detect regions -> correct -> compare models.

Regions are kept in gr.State as a list of [x, y, w, h] in image coordinates.
"""

import cv2
import gradio as gr
import numpy as np

from engine import ENGINE, MODELS
from layout import detect_layout
from preprocess import crop_with_padding, load_image
import subprocess, re, threading, shutil

def start_tunnel(port=7860):
    try:
        exe = shutil.which("cloudflared") or r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
        proc = subprocess.Popen(
            [exe, "tunnel", "--url", f"http://localhost:{port}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    except FileNotFoundError:
        print("cloudflared not found - running locally only.")
        return None
    for line in proc.stdout:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m:
            print(f"\nPublic URL: {m.group(0)}\n")
            break
    # keep reading its logs so the pipe never fills up and blocks it
    threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
    return proc


# ---------- region helpers ----------

def auto_detect(img: np.ndarray) -> list:
    """Run layout.py and flatten to a list of boxes."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)  # Gradio gives RGB
    result = detect_layout(gray)
    return [list(map(int, e.bbox)) for e in result.expressions]


def reading_order(boxes: list) -> list:
    """Top-to-bottom rows, left-to-right inside a row (re-sorts after edits)."""
    boxes = sorted(boxes, key=lambda b: b[1])
    rows, row_end = [], -1
    for b in boxes:
        cy = b[1] + b[3] / 2
        if rows and cy < row_end:
            rows[-1].append(b)
            row_end = max(row_end, b[1] + b[3])
        else:
            rows.append([b])
            row_end = b[1] + b[3]
    return [b for row in rows for b in sorted(row, key=lambda b: b[0])]


def draw(img: np.ndarray, boxes: list, selected: list) -> np.ndarray:
    out = img.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        color = (255, 0, 0) if i in selected else (0, 180, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, str(i + 1), (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def checkbox_update(boxes: list):
    return gr.update(choices=[(f"Region {i + 1}", i) for i in range(len(boxes))], value=[])


def refresh(img, boxes, selected=()):
    return draw(img, boxes, list(selected)), checkbox_update(boxes), boxes

def shrink(img, max_side=1000):
    if img is None:
        return None
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

# ---------- event handlers ----------

def on_upload(img):
    if img is None:
        return None, gr.update(choices=[], value=[]), []
    return refresh(img, reading_order(auto_detect(img)))


def on_select(img, boxes, selected):
    if img is None:
        return None
    return draw(img, boxes, selected or [])


def on_merge(img, boxes, selected):
    if img is None or not selected or len(selected) < 2:
        return refresh(img, boxes) if img is not None else (None, gr.update(), boxes)
    picked = [boxes[i] for i in selected]
    x0 = min(b[0] for b in picked)
    y0 = min(b[1] for b in picked)
    x1 = max(b[0] + b[2] for b in picked)
    y1 = max(b[1] + b[3] for b in picked)
    rest = [b for i, b in enumerate(boxes) if i not in selected]
    boxes = reading_order(rest + [[x0, y0, x1 - x0, y1 - y0]])
    return refresh(img, boxes)


def on_delete(img, boxes, selected):
    if img is None or not selected:
        return refresh(img, boxes) if img is not None else (None, gr.update(), boxes)
    boxes = [b for i, b in enumerate(boxes) if i not in selected]
    return refresh(img, boxes)


def on_rerun(img):
    if img is None:
        return None, gr.update(), []
    return refresh(img, reading_order(auto_detect(img)))

def clean_latex(s):
    s = str(s).strip()

    # Remove accidental surrounding delimiters
    if s.startswith("$$") and s.endswith("$$"):
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()

    # HME models sometimes return token-spacing
    s = re.sub(r"\s+", " ", s)

    # Fix common malformed spacing around braces
    s = re.sub(r"\\frac\s*\{\s*", r"\\frac{", s)
    s = re.sub(r"\s*\}\s*\{\s*", "}{", s)

    return s

def on_run(img, boxes):
    if img is None or not boxes:
        return ""
    
    if img.mean() < 127:   # dark background -> invert
        img = 255 - img

    pil = load_image(img)
    output = []

    for i, bbox in enumerate(boxes):
        crop = crop_with_padding(pil, bbox)
        preds = ENGINE.predict_all(crop)

        output.append(f"### Region {i + 1}")

        for name in MODELS:
            latex = clean_latex(preds[name])
            output.append(f"**{name}:**\n\n$$\n{latex}\n$$")

        output.append("\n---\n")

    return "\n".join(output)

def on_click(img, boxes, pending, evt: gr.SelectData):
    if img is None:
        return None, gr.update(), boxes, None
    x, y = int(evt.index[0]), int(evt.index[1])
    if pending is None:                      # first click: top-left corner
        out = draw(img, boxes, [])
        cv2.circle(out, (x, y), 6, (255, 0, 255), -1)
        return out, gr.update(), boxes, [x, y]
    x0, x1 = sorted([pending[0], x])         # second click: bottom-right corner
    y0, y1 = sorted([pending[1], y])
    if x1 - x0 >= 10 and y1 - y0 >= 10:
        boxes = reading_order(boxes + [[x0, y0, x1 - x0, y1 - y0]])
    return (*refresh(img, boxes), None)

def on_rotate(img):
    if img is None:
        return None, None, gr.update(), []
    img = np.ascontiguousarray(np.rot90(img, k=-1))   # clockwise
    return (img, *refresh(img, reading_order(auto_detect(img))))

# ---------- UI ----------

with gr.Blocks(title="HMER Comparator") as demo:
    gr.Markdown("# HMER Comparator\nUpload -> check detected regions -> fix if needed -> compare models.")
    gr.Markdown("To add a region, tap the top-left corner, then the bottom-right corner.")

    boxes_state = gr.State([])
    pending = gr.State(None)

    with gr.Row():
        with gr.Column():
            inp = gr.Image(
                label="Upload",
                type="numpy",
                sources=["upload", "webcam"],
                webcam_options=gr.WebcamOptions(
                    mirror=False,
                    constraints={"video": {"facingMode": {"ideal": "environment"}}},
                ),
            )
        with gr.Column():
            preview = gr.Image(label="Detected regions (red = selected)", interactive=False)

    selector = gr.CheckboxGroup(label="Select regions", choices=[])

    with gr.Row():
        merge_btn = gr.Button("Merge selected")
        delete_btn = gr.Button("Delete selected")
        rerun_btn = gr.Button("Re-run detection")
        rotate_btn = gr.Button("Rotate 90° ↻")

    run_btn = gr.Button("Recognize", variant="primary")
    table = gr.Markdown(label="Predictions")

    region_outputs = [preview, selector, boxes_state]

    inp.input(shrink, inp, inp).then(on_upload, inp, region_outputs)
    selector.change(on_select, [inp, boxes_state, selector], preview)
    rotate_btn.click(on_rotate, inp, [inp] + region_outputs)
    merge_btn.click(on_merge, [inp, boxes_state, selector], region_outputs)
    delete_btn.click(on_delete, [inp, boxes_state, selector], region_outputs)
    rerun_btn.click(on_rerun, inp, region_outputs)
    preview.select(on_click, [inp, boxes_state, pending], region_outputs + [pending])
    run_btn.click(on_run, [inp, boxes_state], table)

if __name__ == "__main__":
    demo.launch(server_port=7860, prevent_thread_lock=True)
    tunnel = start_tunnel(7860)
    try:
        demo.block_thread()
    finally:
        if tunnel:
            tunnel.terminate()