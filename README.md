# OCR + LLM Processor

A desktop application that extracts structured audit data from scanned PDFs and images using local Tesseract OCR and a locally-running LLM (LM Studio or any OpenAI-compatible endpoint).

---

## What it does

1. **OCR** — Converts each page of a PDF (or a standalone image) to text using Tesseract, with image preprocessing to improve accuracy on low-quality scans.
2. **LLM analysis** — Sends the extracted text to your local LLM with one of six prompt modes.
3. **Structured output** — Displays a formatted report with field-level confidence scores, a human-readable summary, and prioritised recommendations.
4. **Session history** — Every run is saved to `~/.pdfreader/sessions/` as a JSONL file for later review.

---

## Six analysis modes

| Mode | Output |
|------|--------|
| **Vendor audit** | 28-field structured extraction — encryption, SLA, GDPR, right-to-audit, risk level, and more |
| **Summary** | Executive summary + five key findings + identified gaps |
| **Questions** | Five multiple-choice questions based on document content |
| **Checklist** | Tabular/list content extracted as CSV |
| **Approvals** | Reviewers, approvers, and signatories as a markdown table |
| **Extract text** | Cleaned, OCR-corrected full text |

---

## Prerequisites

### Python
Python 3.10 or newer.

### Tesseract OCR
- **Windows**: Download from https://github.com/UB-Mannheim/tesseract/wiki
  Install to `C:\Program Files\Tesseract-OCR\` (default path is auto-detected).
- **macOS**: `brew install tesseract`
- **Linux**: `sudo apt install tesseract-ocr`

### Poppler (PDF rendering)
Required for PDF files. Not needed for images.
- **Windows**: Download from https://github.com/oschwartz10612/poppler-windows/releases
  Extract anywhere; set the bin path in Advanced Settings if not auto-detected.
- **macOS**: `brew install poppler`
- **Linux**: `sudo apt install poppler-utils`

### LM Studio (or any OpenAI-compatible LLM server)
Download from https://lmstudio.ai — load any model and start the local server.
Default endpoint: `http://localhost:1234/v1/chat/completions`

---

## Installation

```bash
git clone https://github.com/yourname/pdfreader.git
cd pdfreader
pip install -r requirements.txt
python reader.py
```

`tkinterdnd2` enables drag-and-drop. If it fails to install on your platform, the app still works — use the Browse button instead.

---

## Usage

1. **Load a file** — drag and drop a PDF/image onto the drop zone, or click it to browse.
2. **Pick a mode** — click one of the six mode buttons in the sidebar.
3. **Run** — click **Run analysis** or press `Ctrl+Enter`.
4. **Review output** — switch between the **Report**, **Raw JSON**, **OCR text**, and **History** tabs.
5. **Export** — click Export in the toolbar (saves as `.json` for vendor audit, `.csv` for checklist, `.txt` otherwise).

### Keyboard shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+O` | Open file browser |
| `Ctrl+Enter` | Run analysis |
| `Ctrl+S` | Export output |
| `Ctrl+Tab` | Cycle through tabs |

---

## OCR quality tips

- **DPI 300** is a good default. Use **400–600** for very small text or poor-quality scans.
- **Enhance OCR** runs Otsu binarisation and upscaling — leave it on unless your document has dark backgrounds.
- The **OCR text tab** shows per-page confidence scores. Pages marked ⚠ had mean Tesseract confidence below 60% — the LLM output for those sections may be unreliable.
- For non-English documents, set the **Language** field to the appropriate Tesseract language code (e.g. `fra`, `deu`, `swa`). Install additional language packs via your Tesseract installer.

---

## Project structure

```
pdfreader/
├── reader.py          # Entry point
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── ocr.py         # Tesseract pipeline (no GUI imports)
│   ├── llm.py         # LLM client, prompts, response parser (no GUI imports)
│   └── history.py     # Session persistence (~/.pdfreader/sessions/)
└── gui/
    ├── __init__.py
    └── app.py         # tkinter UI — calls core, never the reverse
```

The `core/` modules have zero GUI imports and can be used standalone or tested with pytest.

---

## Advanced settings

| Setting | Default | Description |
|---------|---------|-------------|
| Timeout (s) | 600 | LLM request timeout. Increase for slow models or long documents. |
| Max context chars | 12,000 | Text sent to LLM. ~3,000 tokens. Increase if your model supports a large context window. |
| Tesseract config | `--psm 3` | PSM 3 = fully automatic page segmentation. Use PSM 6 for single-column documents, PSM 11 for sparse text. |
| Tesseract path | auto | Override if Tesseract is in a non-standard location. |
| Poppler path | auto | Override if Poppler is in a non-standard location. |

---

## Session history

Every run is appended to `~/.pdfreader/sessions/YYYY-MM-DD.jsonl`. Each entry includes:
- Timestamp, file path, mode, model
- Page count, mean OCR confidence
- Number of fields extracted
- Summary (first 400 chars)
- Raw LLM response (first 2,000 chars)

The **History** tab in the app shows the 20 most recent runs.

---

## LLM temperature by mode

The app automatically sets the LLM temperature based on the analysis mode to balance accuracy and creativity:

| Mode | Temperature | Rationale |
|------|-------------|-----------|
| Extract text | 0.0 | Deterministic — no invention |
| Vendor audit | 0.1 | Structured extraction — minimise hallucination |
| Summary / Approvals | 0.2 | Factual synthesis |
| Checklist | 0.3 | Slight flexibility for formatting |
| Questions | 0.7 | Creative but grounded |

---

## Building a standalone executable

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name "OCR-LLM-Processor" reader.py
```

The executable will be in `dist/`. Note: Tesseract and Poppler must still be installed separately on the target machine — they cannot be bundled.

---

## Roadmap

- [ ] Batch processing (folder of PDFs)
- [ ] Page range selector
- [ ] Streaming LLM response (show partial output live)
- [ ] OpenAI / Anthropic / Ollama API support
- [ ] Export to DOCX/XLSX
- [ ] Multi-language auto-detection

---

## License

MIT
