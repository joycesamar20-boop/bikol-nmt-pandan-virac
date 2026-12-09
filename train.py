"""
train.py  -  Phase 2: fine-tune NLLB-200-distilled-600M with LoRA for Pandan Bikol -> Virac Bikol.

Script form of the training code in notebooks/Pandan_Virac_Bikol_NMT_Phases_2_4.ipynb
(same model, LoRA settings, training arguments and marker tokens).

Run (Google Colab, GPU runtime, e.g. T4):
    !pip -q install transformers peft datasets accelerate
    !python train.py --data_dir /content --out_dir ./pandan_virac_lora_adapter

Inputs : Phase2_input_train.csv, Phase2_input_validation.csv  (columns: id, pandan_text, virac_text)
Outputs: LoRA adapter + tokenizer (with <PANDAN_BIKOL> and <VIRAC_BIKOL>) saved to --out_dir
"""
import argparse
import os

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
CARRIER_LANG = "tgl_Latn"          # NLLB has no Bikol code, so the Tagalog code is the carrier
CUSTOM_TOKENS = ["<PANDAN_BIKOL>", "<VIRAC_BIKOL>"]
MAX_LENGTH = 128
SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=".", help="folder with the Phase2_input_*.csv files")
    p.add_argument("--out_dir", default="./pandan_virac_lora_adapter", help="where to save the adapter")
    p.add_argument("--epochs", type=int, default=15)
    return p.parse_args()


def main():
    args = parse_args()

    # ---- data ----
    train_df = pd.read_csv(os.path.join(args.data_dir, "Phase2_input_train.csv"))
    val_df = pd.read_csv(os.path.join(args.data_dir, "Phase2_input_validation.csv"))
    print("Train rows:", len(train_df), "| Validation rows:", len(val_df))
    train_hf = Dataset.from_pandas(train_df, preserve_index=False)
    val_hf = Dataset.from_pandas(val_df, preserve_index=False)

    # ---- tokenizer with the two language markers ----
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=CARRIER_LANG, tgt_lang=CARRIER_LANG)
    tokenizer.add_tokens(CUSTOM_TOKENS, special_tokens=True)
    pandan_id = tokenizer.convert_tokens_to_ids("<PANDAN_BIKOL>")
    virac_id = tokenizer.convert_tokens_to_ids("<VIRAC_BIKOL>")
    print("Marker IDs:", pandan_id, virac_id)

    # ---- base model (room for the new tokens) ----
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
    base_model.resize_token_embeddings(len(tokenizer))
    base_model.tie_weights()
    base_model = base_model.to("cuda")

    # ---- LoRA (Task 2.2) ----
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        trainable_token_indices=[pandan_id, virac_id],   # train the two marker embeddings too
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    # ---- preprocessing ----
    def preprocess(examples):
        sources = ["<PANDAN_BIKOL> " + t for t in examples["pandan_text"]]
        targets = ["<VIRAC_BIKOL> " + t for t in examples["virac_text"]]
        inputs = tokenizer(sources, max_length=MAX_LENGTH, truncation=True)
        labels = tokenizer(text_target=targets, max_length=MAX_LENGTH, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    drop = ["id", "pandan_text", "virac_text"]
    train_dataset = train_hf.map(preprocess, batched=True, remove_columns=drop)
    val_dataset = val_hf.map(preprocess, batched=True, remove_columns=drop)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model,
                                           label_pad_token_id=-100, pad_to_multiple_of=8)

    # ---- training arguments (Task 2.3) ----
    training_args = Seq2SeqTrainingArguments(
        output_dir="./pandan_virac_nllb_lora",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,          # effective batch size 8
        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_steps=100,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,            # keep the lowest validation-loss checkpoint
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Seq2SeqTrainer(model=model, args=training_args, train_dataset=train_dataset,
                             eval_dataset=val_dataset, data_collator=data_collator,
                             processing_class=tokenizer)

    # ---- train ----
    result = trainer.train()
    print("Training completed!", result.metrics)

    # ---- save the adapter and tokenizer (Task 2.4) ----
    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("Saved to:", args.out_dir)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Best validation loss:", trainer.state.best_metric)


if __name__ == "__main__":
    main()
