"""
gui/app.py
----------
Redesigned OCR + LLM Processor GUI.

Layout
------
┌─ titlebar ──────────────────────────────────┐
│ sidebar (220px) │ main (tabs: Report / Raw / OCR / History) │
│                 │                                            │
│ • drop zone     │                                            │
│ • mode picker   │                                            │
│ • OCR settings  │                                            │
│ • model picker  │                                            │
│ • advanced ▾    │                                            │
│ • [Run]         │                                            │
└─ statusbar ─────────────────────────────────────────────────┘

Key improvements over v1
------------------------
- Drag-and-drop via tkinterdnd2 (graceful fallback if missing)
- Sidebar replaces overflowed single toolbar row
- Advanced settings collapsed by default
- Tabbed output: Report | Raw JSON | OCR Text | History
- Per-page OCR confidence shown in OCR Text tab
- Live model list fetched from /v1/models
- Startup health check (Tesseract + LLM)
- Temperature auto-set per prompt mode
- Session history persisted to ~/.pdfreader/sessions/
- Keyboard shortcuts: Ctrl+O, Ctrl+Enter, Ctrl+S, Ctrl+Tab
- Export as TXT / JSON / CSV (context-aware)
- Copy to clipboard button
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from pathlib import Path
from typing import Callable

# Core modules (same package)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.ocr import OCRConfig, PageResult, extract, find_tesseract
from core.llm import LLMConfig, LLMResponse, build_prompt, call_llm, fetch_models
from core.history import save_run, load_recent

# ---------------------------------------------------------------------------
# Optional drag-and-drop
# ---------------------------------------------------------------------------
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _DND_AVAILABLE = True
except ImportError:
    _DND_AVAILABLE = False


# ---------------------------------------------------------------------------
# Palette (matches redesign mockup)
# ---------------------------------------------------------------------------
BLUE_DARK   = "#0C447C"
BLUE_MID    = "#378ADD"
BLUE_LIGHT  = "#E6F1FB"
GREEN_OK    = "#1D9E75"
AMBER_WARN  = "#BA7517"
RED_ERR     = "#E24B4A"
GRAY_BG     = "#F5F5F3"
GRAY_BORDER = "#D3D1C7"
GRAY_TEXT   = "#5F5E5A"
WHITE       = "#FFFFFF"


# ---------------------------------------------------------------------------
# Reusable widget helpers
# ---------------------------------------------------------------------------

def _label(parent, text, size=11, weight="normal", color=GRAY_TEXT, **kw):
    return tk.Label(parent, text=text, font=("Segoe UI", size, weight),
                    fg=color, bg=parent["bg"] if "bg" not in kw else kw.pop("bg"),
                    **kw)


def _btn(parent, text, command, width=None, bg=WHITE, fg=GRAY_TEXT,
         active_bg=GRAY_BG, relief="flat", bd=1, padx=10, pady=4, **kw):
    b = tk.Button(parent, text=text, command=command,
                  font=("Segoe UI", 11), fg=fg, bg=bg,
                  activebackground=active_bg, activeforeground=fg,
                  relief=relief, bd=bd, padx=padx, pady=pady,
                  cursor="hand2", **kw)
    if width:
        b.config(width=width)
    return b


def _separator(parent, orient="horizontal", **kw):
    return ttk.Separator(parent, orient=orient, **kw)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class App:

    # ── construction ──────────────────────────────────────────────────────

    def __init__(self):
        if _DND_AVAILABLE:
            self.root = TkinterDnD.Tk()
        else:
            self.root = tk.Tk()

        self.root.title("OCR + LLM Processor")
        self.root.geometry("1100x720")
        self.root.minsize(860, 580)
        self.root.configure(bg=GRAY_BG)
        self.root.option_add("*Font", "\"Segoe UI\" 11")

        # State
        self.file_path: str = ""
        self.pages: list[PageResult] = []
        self.last_response: LLMResponse | None = None
        self.running = False
        self.adv_open = False

        # Tkinter variables
        self.var_mode      = tk.StringVar(value="vendor_audit")
        self.var_lang      = tk.StringVar(value="eng")
        self.var_enhance   = tk.BooleanVar(value=True)
        self.var_dpi       = tk.StringVar(value="300")
        self.var_model     = tk.StringVar(value="")
        self.var_url       = tk.StringVar(value="http://localhost:1234/v1/chat/completions")
        self.var_timeout   = tk.StringVar(value="600")
        self.var_ctx       = tk.StringVar(value="12000")
        self.var_tess_path = tk.StringVar(value="")
        self.var_pop_path  = tk.StringVar(value="")
        self.var_tess_cfg  = tk.StringVar(value="--psm 3")

        self._build_ui()
        self._bind_shortcuts()
        self._startup_health_check()

    # ── UI construction ───────────────────────────────────────────────────

    def _build_ui(self):
        # ── title bar
        tb = tk.Frame(self.root, bg=WHITE, height=44)
        tb.pack(fill="x", side="top")
        tb.pack_propagate(False)
        tk.Label(tb, text="OCR + LLM Processor", font=("Segoe UI", 13, "bold"),
                 fg="#1a1a1a", bg=WHITE).pack(side="left", padx=16, pady=10)
        self._lbl_file_tb = tk.Label(tb, text="No file loaded",
                                     font=("Segoe UI", 11), fg=GRAY_TEXT, bg=WHITE)
        self._lbl_file_tb.pack(side="left", padx=4, pady=10)
        _separator(tb, "vertical").pack(side="left", fill="y", pady=8, padx=8)
        # Health indicators
        self._dot_tess = tk.Label(tb, text="● Tesseract", font=("Segoe UI", 10),
                                  fg=GRAY_TEXT, bg=WHITE)
        self._dot_tess.pack(side="right", padx=(4, 16), pady=10)
        self._dot_llm = tk.Label(tb, text="● LLM", font=("Segoe UI", 10),
                                 fg=GRAY_TEXT, bg=WHITE)
        self._dot_llm.pack(side="right", padx=4, pady=10)
        _separator(self.root, "horizontal").pack(fill="x")

        # ── body (sidebar + main)
        body = tk.Frame(self.root, bg=GRAY_BG)
        body.pack(fill="both", expand=True)

        self._build_sidebar(body)
        self._build_main(body)

        # ── status bar
        _separator(self.root, "horizontal").pack(fill="x")
        self._build_statusbar()

    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, bg=WHITE, width=224)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)

        # Thin border on right
        tk.Frame(parent, bg=GRAY_BORDER, width=1).pack(side="left", fill="y")

        # ── Drop zone
        self._build_sidebar_section(sb, "Document")
        drop = tk.Frame(sb, bg=BLUE_LIGHT, cursor="hand2",
                        relief="flat", bd=0, padx=10, pady=14)
        drop.pack(fill="x", padx=12, pady=(0, 8))
        tk.Label(drop, text="↑", font=("Segoe UI", 20), bg=BLUE_LIGHT,
                 fg=BLUE_DARK).pack()
        tk.Label(drop, text="Drop PDF or image", font=("Segoe UI", 11, "bold"),
                 bg=BLUE_LIGHT, fg=BLUE_DARK).pack()
        tk.Label(drop, text="or click to browse", font=("Segoe UI", 10),
                 bg=BLUE_LIGHT, fg=BLUE_MID).pack()
        drop.bind("<Button-1>", lambda e: self._choose_file())
        for w in drop.winfo_children():
            w.bind("<Button-1>", lambda e: self._choose_file())

        if _DND_AVAILABLE:
            drop.drop_target_register(DND_FILES)
            drop.dnd_bind("<<Drop>>", self._on_drop)

        self._drop_frame = drop

        # File chip (hidden until file loaded)
        self._chip = tk.Frame(sb, bg=GRAY_BG, padx=8, pady=6, relief="flat")
        self._chip_name = tk.Label(self._chip, text="", font=("Segoe UI", 10, "bold"),
                                   bg=GRAY_BG, fg="#1a1a1a", anchor="w")
        self._chip_name.pack(side="left", fill="x", expand=True)
        self._chip_pages = tk.Label(self._chip, text="", font=("Segoe UI", 10),
                                    bg=GRAY_BG, fg=GRAY_TEXT)
        self._chip_pages.pack(side="right")

        _separator(sb, "horizontal").pack(fill="x", pady=4)

        # ── Mode picker
        self._build_sidebar_section(sb, "Analysis mode")
        modes = [
            ("Vendor audit",  "vendor_audit"),
            ("Summary",       "summary"),
            ("Questions",     "questions"),
            ("Checklist",     "checklist"),
            ("Approvals",     "approvals"),
            ("Extract text",  "extract"),
            ("project_vendor_governance_audit", "project_vendor_governance_audit"),
        ]
        mode_grid = tk.Frame(sb, bg=WHITE)
        mode_grid.pack(fill="x", padx=12, pady=(0, 6))
        self._mode_btns: dict[str, tk.Button] = {}
        for i, (label, key) in enumerate(modes):
            btn = tk.Button(
                mode_grid, text=label, font=("Segoe UI", 10),
                fg=GRAY_TEXT, bg=WHITE, activebackground=BLUE_LIGHT,
                relief="flat", bd=1, padx=4, pady=4, cursor="hand2",
                command=lambda k=key: self._set_mode(k),
            )
            btn.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
            self._mode_btns[key] = btn
        mode_grid.columnconfigure(0, weight=1)
        mode_grid.columnconfigure(1, weight=1)
        self._set_mode("vendor_audit")

        _separator(sb, "horizontal").pack(fill="x", pady=4)

        # ── OCR settings
        self._build_sidebar_section(sb, "OCR settings")
        self._build_field(sb, "Language", self.var_lang, width=8)
        self._build_field(sb, "DPI", self.var_dpi,
                          choices=["150", "200", "300", "400", "600"])
        self._build_checkbox(sb, "Enhance (contrast + upscale)", self.var_enhance)

        _separator(sb, "horizontal").pack(fill="x", pady=4)

        # ── Model
        self._build_sidebar_section(sb, "LLM model")
        model_row = tk.Frame(sb, bg=WHITE)
        model_row.pack(fill="x", padx=12, pady=(0, 4))
        self._model_cb = ttk.Combobox(model_row, textvariable=self.var_model,
                                      width=20, state="readonly")
        self._model_cb.pack(side="left", fill="x", expand=True)
        tk.Button(model_row, text="↺", font=("Segoe UI", 11), fg=GRAY_TEXT,
                  bg=WHITE, relief="flat", cursor="hand2",
                  command=self._refresh_models).pack(side="left", padx=(4, 0))

        self._build_field(sb, "LLM endpoint", self.var_url)

        _separator(sb, "horizontal").pack(fill="x", pady=4)

        # ── Advanced (collapsible)
        adv_toggle = tk.Button(
            sb, text="▸ Advanced settings", font=("Segoe UI", 10),
            fg=GRAY_TEXT, bg=WHITE, relief="flat", bd=0, cursor="hand2",
            anchor="w", command=self._toggle_advanced,
        )
        adv_toggle.pack(fill="x", padx=12, pady=2)
        self._adv_toggle_btn = adv_toggle
        self._adv_panel = tk.Frame(sb, bg=WHITE)
        self._build_field(self._adv_panel, "Timeout (s)", self.var_timeout, width=8)
        self._build_field(self._adv_panel, "Max context chars", self.var_ctx, width=8)
        self._build_field(self._adv_panel, "Tesseract config", self.var_tess_cfg)
        self._build_field(self._adv_panel, "Tesseract path (optional)", self.var_tess_path)
        self._build_field(self._adv_panel, "Poppler path (optional)", self.var_pop_path)

        # Spacer
        tk.Frame(sb, bg=WHITE).pack(fill="both", expand=True)

        # ── Run button
        self._run_btn = tk.Button(
            sb, text="▶  Run analysis",
            font=("Segoe UI", 12, "bold"),
            fg=WHITE, bg=BLUE_DARK,
            activebackground=BLUE_MID, activeforeground=WHITE,
            relief="flat", bd=0, padx=16, pady=10, cursor="hand2",
            command=self._run,
        )
        self._run_btn.pack(fill="x", padx=12, pady=12)

    def _build_sidebar_section(self, parent, title):
        tk.Label(parent, text=title.upper(), font=("Segoe UI", 9, "bold"),
                 fg=GRAY_TEXT, bg=WHITE).pack(anchor="w", padx=12, pady=(10, 4))

    def _build_field(self, parent, label, var, choices=None, width=None):
        tk.Label(parent, text=label, font=("Segoe UI", 10),
                 fg=GRAY_TEXT, bg=WHITE).pack(anchor="w", padx=12, pady=(2, 0))
        if choices:
            w = ttk.Combobox(parent, textvariable=var, values=choices,
                             state="readonly", width=width or 16)
        else:
            w = ttk.Entry(parent, textvariable=var, width=width or 22)
        w.pack(anchor="w", padx=12, pady=(0, 4))

    def _build_checkbox(self, parent, label, var):
        tk.Checkbutton(parent, text=label, variable=var,
                       font=("Segoe UI", 10), fg=GRAY_TEXT, bg=WHITE,
                       activebackground=WHITE, cursor="hand2").pack(
            anchor="w", padx=12, pady=(0, 4))

    def _build_main(self, parent):
        main = tk.Frame(parent, bg=GRAY_BG)
        main.pack(side="left", fill="both", expand=True)

        # Tab bar
        tab_bar = tk.Frame(main, bg=WHITE, height=38)
        tab_bar.pack(fill="x")
        tab_bar.pack_propagate(False)
        _separator(main, "horizontal").pack(fill="x")

        self._tabs: dict[str, tk.Frame] = {}
        self._tab_btns: dict[str, tk.Button] = {}
        tab_names = [
            ("report",  "Report"),
            ("raw",     "Raw JSON"),
            ("ocr",     "OCR text"),
            ("history", "History"),
        ]
        for key, label in tab_names:
            btn = tk.Button(
                tab_bar, text=label, font=("Segoe UI", 11),
                fg=GRAY_TEXT, bg=WHITE, relief="flat", bd=0,
                padx=14, pady=6, cursor="hand2",
                command=lambda k=key: self._switch_tab(k),
            )
            btn.pack(side="left")
            self._tab_btns[key] = btn

        # Tab badge labels (beside tab buttons)
        self._lbl_report_badge = tk.Label(tab_bar, text="", font=("Segoe UI", 9),
                                          fg=GRAY_TEXT, bg=WHITE)
        self._lbl_report_badge.pack(side="left")

        # Action buttons (top-right of main)
        actions = tk.Frame(main if False else tab_bar, bg=WHITE)
        actions.pack(side="right", padx=8)
        _btn(actions, "Copy", self._copy_output, padx=8, pady=3,
             bg=WHITE, fg=GRAY_TEXT).pack(side="left", padx=2)
        _btn(actions, "Export", self._export_output, padx=8, pady=3,
             bg=WHITE, fg=GRAY_TEXT).pack(side="left", padx=2)

        # Content frames
        content = tk.Frame(main, bg=GRAY_BG)
        content.pack(fill="both", expand=True)

        # Report tab
        rf = tk.Frame(content, bg=GRAY_BG)
        self._tabs["report"] = rf
        self._output_text = scrolledtext.ScrolledText(
            rf, wrap="word", font=("Segoe UI", 11),
            bg=WHITE, fg="#1a1a1a", relief="flat",
            padx=16, pady=16, state="disabled",
        )
        self._output_text.pack(fill="both", expand=True, padx=8, pady=8)

        # Raw JSON tab
        rawf = tk.Frame(content, bg=GRAY_BG)
        self._tabs["raw"] = rawf
        self._raw_text = scrolledtext.ScrolledText(
            rawf, wrap="word", font=("Courier New", 10),
            bg=WHITE, fg="#1a1a1a", relief="flat",
            padx=16, pady=16, state="disabled",
        )
        self._raw_text.pack(fill="both", expand=True, padx=8, pady=8)

        # OCR text tab
        ocrf = tk.Frame(content, bg=GRAY_BG)
        self._tabs["ocr"] = ocrf
        self._ocr_text = scrolledtext.ScrolledText(
            ocrf, wrap="word", font=("Courier New", 10),
            bg=WHITE, fg="#1a1a1a", relief="flat",
            padx=16, pady=16, state="disabled",
        )
        self._ocr_text.pack(fill="both", expand=True, padx=8, pady=8)

        # History tab
        histf = tk.Frame(content, bg=GRAY_BG)
        self._tabs["history"] = histf
        self._history_text = scrolledtext.ScrolledText(
            histf, wrap="word", font=("Segoe UI", 11),
            bg=WHITE, fg="#1a1a1a", relief="flat",
            padx=16, pady=16, state="disabled",
        )
        self._history_text.pack(fill="both", expand=True, padx=8, pady=8)

        self._switch_tab("report")

    def _build_statusbar(self):
        sb = tk.Frame(self.root, bg=WHITE, height=30)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        self._status_dot = tk.Label(sb, text="●", font=("Segoe UI", 10),
                                    fg=GRAY_TEXT, bg=WHITE)
        self._status_dot.pack(side="left", padx=(12, 4), pady=5)
        self._status_msg = tk.Label(sb, text="Ready", font=("Segoe UI", 10),
                                    fg=GRAY_TEXT, bg=WHITE, anchor="w")
        self._status_msg.pack(side="left", fill="x", expand=True, pady=5)
        self._progress = ttk.Progressbar(sb, mode="determinate", length=180)
        self._progress.pack(side="right", padx=12, pady=6)

    # ── Tab switching ──────────────────────────────────────────────────────

    def _switch_tab(self, key: str):
        for k, frame in self._tabs.items():
            frame.pack_forget()
        self._tabs[key].pack(fill="both", expand=True)
        for k, btn in self._tab_btns.items():
            btn.config(
                fg="#1a1a1a" if k == key else GRAY_TEXT,
                font=("Segoe UI", 11, "bold" if k == key else "normal"),
            )
        if key == "history":
            self._refresh_history()

    # ── Mode selection ─────────────────────────────────────────────────────

    def _set_mode(self, key: str):
        self.var_mode.set(key)
        for k, btn in self._mode_btns.items():
            btn.config(
                bg=BLUE_LIGHT if k == key else WHITE,
                fg=BLUE_DARK  if k == key else GRAY_TEXT,
                font=("Segoe UI", 10, "bold" if k == key else "normal"),
            )

    # ── File handling ─────────────────────────────────────────────────────

    def _choose_file(self):
        path = filedialog.askopenfilename(
            title="Choose file",
            filetypes=[("PDF or Images", "*.pdf *.png *.jpg *.jpeg *.tif *.bmp")]
        )
        if path:
            self._load_file(path)

    def _on_drop(self, event):
        path = event.data.strip().strip("{}")
        self._load_file(path)

    def _load_file(self, path: str):
        self.file_path = path
        name = Path(path).name
        self._lbl_file_tb.config(text=f"— {name}", fg="#1a1a1a")
        self._chip_name.config(text=name)
        self._chip.pack(fill="x", padx=12, pady=(0, 4))
        self.pages = []
        self._set_status("File loaded — press Run or Ctrl+Enter", GRAY_TEXT)
        self._clear_outputs()

    # ── Advanced panel ────────────────────────────────────────────────────

    def _toggle_advanced(self):
        self.adv_open = not self.adv_open
        if self.adv_open:
            self._adv_panel.pack(fill="x", before=self._run_btn)
            self._adv_toggle_btn.config(text="▾ Advanced settings")
        else:
            self._adv_panel.pack_forget()
            self._adv_toggle_btn.config(text="▸ Advanced settings")

    # ── Keyboard shortcuts ────────────────────────────────────────────────

    def _bind_shortcuts(self):
        self.root.bind("<Control-o>", lambda e: self._choose_file())
        self.root.bind("<Control-Return>", lambda e: self._run())
        self.root.bind("<Control-s>", lambda e: self._export_output())
        self.root.bind("<Control-Tab>", lambda e: self._cycle_tab())

    def _cycle_tab(self):
        keys = list(self._tabs.keys())
        current = next((k for k, f in self._tabs.items()
                        if f.winfo_ismapped()), keys[0])
        nxt = keys[(keys.index(current) + 1) % len(keys)]
        self._switch_tab(nxt)

    # ── Health check ──────────────────────────────────────────────────────

    def _startup_health_check(self):
        def check():
            # Tesseract
            try:
                find_tesseract(self.var_tess_path.get())
                self.root.after(0, lambda: self._dot_tess.config(
                    text="● Tesseract", fg=GREEN_OK))
            except FileNotFoundError:
                self.root.after(0, lambda: self._dot_tess.config(
                    text="● Tesseract not found", fg=RED_ERR))

            # LLM + model list
            models = fetch_models(self.var_url.get())
            if models:
                self.root.after(0, lambda: self._dot_llm.config(
                    text="● LLM", fg=GREEN_OK))
                self.root.after(0, lambda: self._apply_models(models))
            else:
                self.root.after(0, lambda: self._dot_llm.config(
                    text="● LLM offline", fg=AMBER_WARN))

        threading.Thread(target=check, daemon=True).start()

    def _refresh_models(self):
        self._set_status("Fetching models…", GRAY_TEXT)
        def go():
            models = fetch_models(self.var_url.get())
            if models:
                self.root.after(0, lambda: self._apply_models(models))
                self.root.after(0, lambda: self._dot_llm.config(
                    text="● LLM", fg=GREEN_OK))
                self.root.after(0, lambda: self._set_status(
                    f"{len(models)} model(s) found", GREEN_OK))
            else:
                self.root.after(0, lambda: self._dot_llm.config(
                    text="● LLM offline", fg=AMBER_WARN))
                self.root.after(0, lambda: self._set_status(
                    "Could not reach LLM — check endpoint", RED_ERR))
        threading.Thread(target=go, daemon=True).start()

    def _apply_models(self, models: list[str]):
        self._model_cb["values"] = models
        if models and not self.var_model.get():
            self.var_model.set(models[0])

    # ── Run pipeline ──────────────────────────────────────────────────────

    def _run(self):
        if self.running:
            return
        if not self.file_path or not Path(self.file_path).exists():
            messagebox.showerror("No file", "Please load a PDF or image first.")
            return
        self.running = True
        self._run_btn.config(text="⏳  Running…", state="disabled",
                             bg=GRAY_BG, fg=GRAY_TEXT)
        self._clear_outputs()
        self._progress.config(value=0)
        threading.Thread(target=self._pipeline, daemon=True).start()

    def _pipeline(self):
        mode = self.var_mode.get()
        try:
            # ── OCR
            ocr_cfg = OCRConfig(
                language=self.var_lang.get(),
                enhance=self.var_enhance.get(),
                dpi=int(self.var_dpi.get()),
                tesseract_config=self.var_tess_cfg.get(),
                tesseract_path=self.var_tess_path.get(),
                poppler_path=self.var_pop_path.get(),
            )
            total_pages = [0]

            def ocr_progress(current, total):
                total_pages[0] = total
                pct = int(current / total * 40)
                self.root.after(0, lambda p=pct: self._progress.config(value=p))
                self.root.after(0, lambda c=current, t=total:
                    self._set_status(f"OCR — page {c} of {t}…", GRAY_TEXT))

            self.pages = extract(self.file_path, ocr_cfg, ocr_progress)

            # Show OCR text tab
            self.root.after(0, self._populate_ocr_tab)

            # ── LLM
            self.root.after(0, lambda: self._progress.config(value=50))
            self.root.after(0, lambda: self._set_status("Sending to LLM…", GRAY_TEXT))

            llm_cfg = LLMConfig(
                url=self.var_url.get(),
                model=self.var_model.get(),
                timeout=int(self.var_timeout.get()),
                max_context_chars=int(self.var_ctx.get()),
            )
            # patch max_context_chars onto build_prompt
            import core.llm as _llm_mod
            _llm_mod.LLMConfig.max_context_chars = int(self.var_ctx.get())

            prompt = build_prompt(self.pages, mode)

            def status_cb(msg):
                self.root.after(0, lambda m=msg: self._set_status(m, GRAY_TEXT))

            self.last_response = call_llm(prompt, llm_cfg, mode, status_cb)

            self.root.after(0, lambda: self._progress.config(value=85))

            if not self.last_response.ok:
                self.root.after(0, lambda: self._set_status(
                    f"LLM error: {self.last_response.error}", RED_ERR))
                self.root.after(0, self._done)
                return

            # ── Populate outputs
            self.root.after(0, self._populate_report_tab)
            self.root.after(0, self._populate_raw_tab)

            # ── Persist history
            mean_conf = (
                sum(p.confidence for p in self.pages) / len(self.pages)
                if self.pages else 0
            )
            fields_found = (
                len(self.last_response.parsed_json)
                if self.last_response.parsed_json else 0
            )
            save_run(
                file_path=self.file_path,
                mode=mode,
                model=self.var_model.get(),
                pages=len(self.pages),
                mean_confidence=mean_conf,
                fields_found=fields_found,
                summary=self.last_response.summary,
                raw_result=self.last_response.raw,
            )

            self.root.after(0, lambda: self._progress.config(value=100))
            n = fields_found or "—"
            self.root.after(0, lambda: self._set_status(
                f"Done — {fields_found} fields extracted", GREEN_OK))
            self.root.after(0, lambda: self._lbl_report_badge.config(
                text=f" ({fields_found} fields)" if fields_found else ""))

        except Exception as e:
            self.root.after(0, lambda: self._set_status(f"Error: {e}", RED_ERR))
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))

        finally:
            self.root.after(0, self._done)

    def _done(self):
        self.running = False
        self._run_btn.config(text="▶  Run analysis", state="normal",
                             bg=BLUE_DARK, fg=WHITE)

    # ── Output population ─────────────────────────────────────────────────

    def _write(self, widget, text):
        widget.config(state="normal")
        widget.delete(1.0, "end")
        widget.insert("end", text)
        widget.config(state="disabled")

    def _clear_outputs(self):
        for w in (self._output_text, self._raw_text,
                  self._ocr_text, self._history_text):
            self._write(w, "")

    def _populate_ocr_tab(self):
        if not self.pages:
            return
        lines = []
        for p in self.pages:
            conf_str = f"{p.confidence:.0f}%"
            flag = " ⚠ Low confidence" if p.low_confidence else ""
            lines.append(f"── Page {p.page_number}  [{conf_str}]{flag} ──")
            lines.append(p.text.strip() or "(no text extracted)")
            lines.append("")
        self._write(self._ocr_text, "\n".join(lines))

    def _populate_report_tab(self):
        r = self.last_response
        if not r:
            return
        lines = []
        mode = self.var_mode.get()

        if r.parsed_json and mode == "vendor_audit":
            lines.append("═" * 60)
            lines.append("  VENDOR & CONTRACT AUDIT REPORT")
            lines.append("═" * 60)
            lines.append("")
            for key, val in r.parsed_json.items():
                if isinstance(val, dict):
                    value   = val.get("value") or val.get("text") or ""
                    snippet = val.get("snippet", "")
                    conf    = val.get("confidence", "")
                    status  = val.get("status", "")
                    lines.append(f"  {key}")
                    if value:
                        lines.append(f"    Value      : {value}")
                    if status:
                        lines.append(f"    Status     : {status}")
                    if conf:
                        lines.append(f"    Confidence : {conf}")
                    if snippet:
                        preview = snippet[:200].replace("\n", " ")
                        lines.append(f"    Snippet    : …{preview}…")
                elif isinstance(val, list):
                    lines.append(f"  {key}")
                    for item in val:
                        lines.append(f"    • {item}")
                else:
                    lines.append(f"  {key}: {val}")
                lines.append("")

            if r.summary:
                lines.append("─" * 60)
                lines.append("  SUMMARY")
                lines.append("─" * 60)
                lines.append(r.summary)
                lines.append("")

            if r.recommendations:
                lines.append("─" * 60)
                lines.append("  RECOMMENDATIONS")
                lines.append("─" * 60)
                for i, rec in enumerate(r.recommendations, 1):
                    lines.append(f"  {i}. {rec}")
                lines.append("")
        else:
            lines.append(r.raw or "(no output)")

        self._write(self._output_text, "\n".join(lines))

    def _populate_raw_tab(self):
        r = self.last_response
        if not r:
            return
        if r.parsed_json:
            text = json.dumps(r.parsed_json, indent=2, ensure_ascii=False)
        else:
            text = r.raw
        self._write(self._raw_text, text)

    def _refresh_history(self):
        runs = load_recent(20)
        if not runs:
            self._write(self._history_text, "No history yet. Run an analysis to start.")
            return
        lines = []
        for run in runs:
            lines.append(
                f"[{run['ts']}]  {Path(run['file']).name}  "
                f"({run['mode']})  {run['model']}"
            )
            lines.append(
                f"  Pages: {run['pages']}  |  "
                f"OCR confidence: {run['mean_confidence']}%  |  "
                f"Fields: {run['fields_found']}"
            )
            if run.get("summary"):
                lines.append(f"  {run['summary'][:120]}…")
            lines.append("")
        self._write(self._history_text, "\n".join(lines))

    # ── Export / copy ─────────────────────────────────────────────────────

    def _copy_output(self):
        text = self._output_text.get(1.0, "end").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self._set_status("Copied to clipboard", GREEN_OK)

    def _export_output(self):
        mode = self.var_mode.get()
        r = self.last_response

        if mode == "checklist" and r:
            # Try CSV export
            default_ext = ".csv"
            filetypes = [("CSV", "*.csv"), ("Text", "*.txt")]
        elif r and r.parsed_json:
            default_ext = ".json"
            filetypes = [("JSON", "*.json"), ("Text", "*.txt")]
        else:
            default_ext = ".txt"
            filetypes = [("Text", "*.txt")]

        path = filedialog.asksaveasfilename(
            defaultextension=default_ext, filetypes=filetypes)
        if not path:
            return

        path = Path(path)
        if path.suffix == ".json" and r and r.parsed_json:
            path.write_text(
                json.dumps(r.parsed_json, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
        else:
            content = self._output_text.get(1.0, "end").strip()
            path.write_text(content, encoding="utf-8")

        self._set_status(f"Saved to {path.name}", GREEN_OK)

    # ── Status helpers ────────────────────────────────────────────────────

    def _set_status(self, msg: str, color: str = GRAY_TEXT):
        self._status_msg.config(text=msg, fg=color)
        dot_color = (
            GREEN_OK  if color == GREEN_OK else
            RED_ERR   if color == RED_ERR  else
            AMBER_WARN if color == AMBER_WARN else
            GRAY_TEXT
        )
        self._status_dot.config(fg=dot_color)

    # ── Main loop ─────────────────────────────────────────────────────────

    def run(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    App().run()
