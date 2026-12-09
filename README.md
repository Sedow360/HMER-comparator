# HMER Comparator

A final-year BTech project featuring a Gradio web application for **Handwritten Mathematical Expression Recognition (HMER)** that compares predictions from different HMER architectures side-by-side on the same handwritten math problem.

## Features
* **Multi-Model Comparison:** Run inference across **GRU** and **BTTR** (Bidirectional Trained Transformer) models simultaneously to compare multiple candidate outputs for the same expression.
* **Interactive Gradio Interface:** Upload or draw handwritten mathematical expressions and inspect decoded LaTeX outputs instantly.
* **End-to-End Pipeline:** Includes image preprocessing (`preprocess.py`), vocabulary decoding (`vocab.json`), and modular inference (`engine.py`).

## Model Performance & Comparison

Evaluated across **24,607 test samples** using beam search decoding (`width=5` for BTTR):

| Model Architecture | Exact-Match Accuracy | Token Error Rate (TER) | Checkpoint Location |
| :--- | :---: | :---: | :--- |
| **BTTR** (Bidirectional Transformer) | **56.26%** (13,844 / 24,607) | **8.25%** | `models/bttr/hmer_bttr_best.pth` |
| **GRU** (Encoder-Decoder) | **32.53%** | **21.50%** | `models/baseline/hmer_attention.pth` |

## Project Structure
```text
hmer-comparator/
├── models/             # Pre-trained PyTorch (.pth) checkpoints (BTTR & GRU)
├── app.py              # Main Gradio application entry point
├── engine.py           # Model loading and inference logic
├── layout.py           # Gradio UI layout and components
├── preprocess.py       # Image preprocessing utilities
├── vocab.json          # Token-to-symbol vocabulary mapping
└── requirements.txt    # Python dependencies
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sedow360/HMER-comparator
   cd HMER-comparator
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the Gradio application:**
   ```bash
   python app.py
   ```

2. **Open the interface:**
   * **Local URL:** Visit `http://127.0.0.1:7860` in your browser.
   * **Public URL:** On startup, the app automatically generates a temporary public Cloudflare link (e.g., `https://<random-words>.trycloudflare.com`) in the terminal for sharing live sessions.

*(Note: Both URLs stay active only while `python app.py` is running. Press `Ctrl + C` in the terminal to stop the server.)*
