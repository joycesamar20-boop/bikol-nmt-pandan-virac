"""
Bikol Translator API  (Phase 3)
FastAPI middleware around NLLB-200-distilled-600M + the Pandan->Virac LoRA adapter.

Run:   uvicorn main:app --host 0.0.0.0 --port 8000
Open:  http://localhost:8000          (web UI)
       http://localhost:8000/docs     (interactive API docs)

Environment variables (all optional):
    ADAPTER_DIR   folder with the saved LoRA adapter + tokenizer   (default ./pandan_virac_lora_adapter)
    BASE_MODEL    Hugging Face base model                          (default facebook/nllb-200-distilled-600M)
    NUM_BEAMS     beam size used for decoding                      (default 4)
    FEEDBACK_DB   SQLite file for "Report Inaccurate Translation"  (default ./feedback.db)
"""
import math
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, closing, nullcontext
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL = os.getenv("BASE_MODEL", "facebook/nllb-200-distilled-600M")
ADAPTER_DIR = os.getenv("ADAPTER_DIR", "./pandan_virac_lora_adapter")
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "4"))
DB_PATH = os.getenv("FEEDBACK_DB", str(BASE_DIR / "feedback.db"))

MAX_INPUT_TOKENS = 128
CARRIER_LANG = "tgl_Latn"          # NLLB has no Bikol code; training used the Tagalog code as the carrier
PANDAN_MARKER = "<PANDAN_BIKOL> "  # custom marker learned during LoRA training

# ---------------------------------------------------------------- languages
SOURCE_LANGS = {"pandan_bikol": "Pandan Bikol (Northern Catanduanes)"}
SOURCE_ALIASES = {"bcl_North": "pandan_bikol"}  # name used in the project instructions

TARGET_LANGS = {
    "virac_bikol": {"label": "Virac Bikol (Southern Catanduanes)", "fine_tuned": True},
    "eng_Latn": {"label": "English (zero-shot NLLB, experimental)", "fine_tuned": False},
    "tgl_Latn": {"label": "Tagalog (zero-shot NLLB, experimental)", "fine_tuned": False},
}


# ---------------------------------------------------------------- model wrapper
def _load_base(dtype):
    try:  # transformers >= 4.56 / 5.x
        return AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, dtype=dtype)
    except TypeError:  # older transformers
        return AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)


class Translator:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(ADAPTER_DIR, src_lang=CARRIER_LANG)
        base = _load_base(dtype)
        base.resize_token_embeddings(len(self.tok))  # room for <PANDAN_BIKOL> / <VIRAC_BIKOL>
        base.tie_weights()
        self.model = PeftModel.from_pretrained(base, ADAPTER_DIR).to(self.device)
        self.model.eval()
        self.lock = threading.Lock()  # one generation at a time on the GPU

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _generate(self, text, forced_lang, prefix="", use_adapter=True):
        enc = self.tok(prefix + text, return_tensors="pt")
        truncated = enc["input_ids"].shape[1] > MAX_INPUT_TOKENS
        if truncated:
            enc = self.tok(prefix + text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
        n_tokens = int(enc["input_ids"].shape[1])
        enc = enc.to(self.device)
        forced_id = self.tok.convert_tokens_to_ids(forced_lang)

        with self.lock, torch.no_grad():
            ctx = nullcontext() if use_adapter else self.model.disable_adapter()
            self._sync()
            t0 = time.perf_counter()
            with ctx:
                out = self.model.generate(
                    **enc,
                    forced_bos_token_id=forced_id,
                    num_beams=NUM_BEAMS,
                    max_new_tokens=MAX_INPUT_TOKENS,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            self._sync()
            latency_ms = (time.perf_counter() - t0) * 1000

        text_out = self.tok.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()

        # confidence = geometric-mean token probability of the chosen beam, in (0, 1]
        confidence = None
        seq_scores = getattr(out, "sequences_scores", None)
        if seq_scores is not None:
            confidence = round(min(1.0, max(0.0, math.exp(float(seq_scores[0])))), 3)

        return {
            "translated_text": text_out,
            "confidence_score": confidence,
            "inference_latency_ms": int(round(latency_ms)),
            "input_tokens": n_tokens,
            "truncated": truncated,
        }

    def translate(self, text, target_lang, compare_baseline=False):
        if TARGET_LANGS[target_lang]["fine_tuned"]:
            result = self._generate(text, CARRIER_LANG, prefix=PANDAN_MARKER, use_adapter=True)
            result["model"] = "Fine-tuned NLLB-200 + LoRA (Pandan -> Virac)"
            if compare_baseline:
                base = self._generate(text, CARRIER_LANG, use_adapter=False)  # un-tuned, no markers
                base["model"] = "Zero-shot NLLB-200 (not fine-tuned)"
                result["baseline"] = base
        else:
            result = self._generate(text, target_lang, use_adapter=False)
            result["model"] = "Zero-shot NLLB-200 (not fine-tuned)"
        return result


# ---------------------------------------------------------------- feedback database
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(get_db()) as conn, conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   created_at TEXT NOT NULL DEFAULT (datetime('now')),
                   source_lang TEXT, target_lang TEXT,
                   source_text TEXT NOT NULL,
                   model_output TEXT,
                   suggested_translation TEXT,
                   comment TEXT
               )"""
        )


# ---------------------------------------------------------------- API schemas
class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=500)
    source_lang: str = "pandan_bikol"
    target_lang: str = "virac_bikol"
    compare_baseline: bool = False


class FeedbackRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=500)
    source_lang: str = "pandan_bikol"
    target_lang: str = "virac_bikol"
    model_output: str = Field("", max_length=2000)
    suggested_translation: str = Field("", max_length=1000)
    comment: str = Field("", max_length=1000)


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.translator = Translator()
    app.state.translator.translate("Magandang aldaw", "virac_bikol")  # warm-up (CUDA kernels, caches)
    yield


app = FastAPI(title="Bikol Translator API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/v1/health")
def health():
    t = app.state.translator
    return {"status": "ok", "device": t.device, "base_model": BASE_MODEL, "adapter": ADAPTER_DIR, "num_beams": NUM_BEAMS}


@app.get("/api/v1/languages")
def languages():
    return {
        "source_languages": [{"code": c, "label": l} for c, l in SOURCE_LANGS.items()],
        "target_languages": [
            {"code": c, "label": m["label"], "fine_tuned": m["fine_tuned"]} for c, m in TARGET_LANGS.items()
        ],
    }


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    source = SOURCE_ALIASES.get(req.source_lang, req.source_lang)
    if source not in SOURCE_LANGS:
        raise HTTPException(400, f"Unsupported source_lang '{req.source_lang}'. Use one of: "
                                 f"{list(SOURCE_LANGS) + list(SOURCE_ALIASES)}")
    if req.target_lang not in TARGET_LANGS:
        raise HTTPException(400, f"Unsupported target_lang '{req.target_lang}'. Use one of: {list(TARGET_LANGS)}")
    text = " ".join(req.source_text.split())
    if not text:
        raise HTTPException(400, "source_text is empty.")
    try:
        result = app.state.translator.translate(text, req.target_lang, req.compare_baseline)
    except Exception as exc:  # e.g. CUDA out-of-memory
        raise HTTPException(500, f"Translation failed: {exc}")
    return {"status": "success", **result}


@app.post("/api/v1/feedback")
def submit_feedback(req: FeedbackRequest):
    with closing(get_db()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO feedback (source_lang, target_lang, source_text, model_output, "
            "suggested_translation, comment) VALUES (?, ?, ?, ?, ?, ?)",
            (req.source_lang, req.target_lang, req.source_text, req.model_output,
             req.suggested_translation, req.comment),
        )
        new_id = cur.lastrowid
    return {"status": "success", "id": new_id}


@app.get("/api/v1/feedback")
def list_feedback(limit: int = 100):
    limit = max(1, min(limit, 1000))
    with closing(get_db()) as conn:
        rows = conn.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"status": "success", "count": len(rows), "items": [dict(r) for r in rows]}


# ---------------------------------------------------------------- web UI
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")
