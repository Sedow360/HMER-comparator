# HMER Comparator

A final-year BTech project featuring a Gradio web application for **Handwritten Mathematical Expression Recognition (HMER)** that compares predictions from different HMER models side-by-side on the same handwritten math problem.

## Features
* **Multi-Model Comparison:** Run inference across different HMER architectures (including **BTTR**) to generate and compare multiple answers for the same expression.
* **Interactive Gradio Interface:** Upload or draw handwritten mathematical expressions and inspect decoded outputs instantly.
* **End-to-End Pipeline:** Includes image preprocessing (`preprocess.py`), vocabulary decoding (`vocab.json`), and modular inference (`engine.py`).

## Project Structure
```text
hmer-comparator/
├── models/             # Pre-trained PyTorch (.pth) model checkpoints (e.g., BTTR)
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
   git clone https://github.com/Sedow360/HMER-comparator.git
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
