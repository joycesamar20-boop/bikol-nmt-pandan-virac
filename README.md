# Low-Resource NMT for Pandan → Virac Bikol (NLLB-200 + LoRA)

Group 03 capstone: machine translation from **Pandan Bikol** (Northern Catanduanes) to **Virac Bikol**
(Southern Catanduanes). `facebook/nllb-200-distilled-600M` is fine-tuned with a LoRA adapter and served
through a FastAPI service with a Bootstrap 5 web interface.

## Results (225 held-out test sentences)

| System | BLEU | chrF++ | TER |
|---|---|---|---|
| Copy source (sanity baseline) | 23.42 | 51.01 | 50.77 |
| Zero-shot NLLB-200 | 1.16 | 20.96 | 112.44 |
| **Fine-tuned LoRA** | **27.50** | **55.32** | **46.76** |

Mean inference latency of the fine-tuned model is about 427 ms per sentence on a Colab T4 GPU
(beam size 4), above the 300 ms target. See `results/` and the project report for the latency table,
the error analysis and the limitations.

## Repository layout

```
bikol_translator/     FastAPI app (main.py), web UI (static/index.html), requirements.txt, README.md
  pandan_virac_lora_adapter/   trained LoRA adapter (4.5 MB) + tokenizer
notebooks/            executed Colab notebook: Phase 2 training, Phase 3 API/UI, Phase 4 evaluation
data/                 train / validation / test CSVs (1,055 / 226 / 225 sentence pairs)
results/              benchmark table, latency by length, test predictions, error analysis
```

## Run the web app locally

```bash
cd bikol_translator
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000> (UI) or <http://localhost:8000/docs> (API docs).
The first start downloads the NLLB-200 base model (about 2.5 GB). A GPU is optional but much faster.
More details and the API description are in `bikol_translator/README.md`.

## Reproduce training and evaluation

Open `notebooks/Pandan_Virac_Bikol_NMT_Phases_2_4.ipynb` in Google Colab (Runtime: T4 GPU), upload the three
CSV files from `data/`, and run all cells in order. Training uses LoRA r=8, alpha=16, dropout 0.05 on
`q_proj`/`v_proj`, learning rate 3e-4, 15 epochs.

## Limitations

Only Pandan → Virac is fine-tuned (English/Tagalog targets in the UI are zero-shot and experimental); the corpus is
small (1,055 training pairs); the model often copies words it has not learned; latency is above the 300 ms target.
