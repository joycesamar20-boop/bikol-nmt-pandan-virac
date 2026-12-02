# Bikol Translator: Pandan to Virac (Phase 3)

FastAPI middleware plus a Bootstrap 5 web interface around **NLLB-200-distilled-600M**
fine-tuned with a **LoRA adapter** (see the Phase 2 notebook).

```
Browser (static/index.html)
   | REST (JSON)
   v
FastAPI  main.py   /api/v1/translate  /api/v1/feedback  /api/v1/languages  /api/v1/health
   |
   v
NLLB-200 + LoRA adapter (pandan_virac_lora_adapter/)      feedback.db (SQLite)
```

## Folder layout

```
bikol_translator/
  main.py                      API + model wrapper
  static/index.html            web UI
  requirements.txt
  pandan_virac_lora_adapter/   saved adapter + tokenizer (output of Phase 2)
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000> for the UI or <http://localhost:8000/docs> for the API docs.
The first start downloads the base model (about 2.5 GB) and loads it. A GPU is optional but much faster.

Optional environment variables: `ADAPTER_DIR`, `BASE_MODEL`, `NUM_BEAMS` (default 4), `FEEDBACK_DB`.

## API

### `POST /api/v1/translate`

```json
{
  "source_text": "Mahapdos an taringa ko",
  "source_lang": "pandan_bikol",
  "target_lang": "virac_bikol",
  "compare_baseline": true
}
```

```json
{
  "status": "success",
  "translated_text": "...",
  "confidence_score": 0.89,
  "inference_latency_ms": 142,
  "input_tokens": 9,
  "truncated": false,
  "model": "Fine-tuned NLLB-200 + LoRA (Pandan -> Virac)",
  "baseline": { "translated_text": "...", "confidence_score": 0.71, "inference_latency_ms": 130 }
}
```

* `source_lang`: `pandan_bikol` (alias `bcl_North`).
* `target_lang`: `virac_bikol` (**fine-tuned**), `eng_Latn` and `tgl_Latn` (**zero-shot base NLLB, experimental**,
  the adapter is switched off for these).
* `confidence_score`: geometric-mean probability of the generated tokens (0 to 1). It is a heuristic, not a calibrated probability.
* `inference_latency_ms`: time spent inside `model.generate` only.
* `baseline` is returned only when `compare_baseline` is true and the target is `virac_bikol`.

### `POST /api/v1/feedback` ("Report Inaccurate Translation")

Stores `source_text`, `model_output`, optional `suggested_translation` and `comment` in `feedback.db` (SQLite).
`GET /api/v1/feedback?limit=100` lists the saved reports so they can be reviewed and added to the next training set.

### Other endpoints

`GET /api/v1/languages`, `GET /api/v1/health`.

## Notes and limitations

* Only **Pandan to Virac** is fine-tuned. Reverse direction is not supported.
* NLLB-200 has no Bikol language code, so training used the Tagalog code (`tgl_Latn`) as a carrier plus two custom
  markers (`<PANDAN_BIKOL>`, `<VIRAC_BIKOL>`). The API adds them automatically.
* Inputs are limited to 500 characters / 128 tokens (longer inputs are truncated and flagged).
* `GET /api/v1/feedback` and CORS (`*`) are open for the class demo. Add authentication before any public deployment.
