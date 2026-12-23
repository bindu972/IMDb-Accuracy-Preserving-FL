"""
IMDb Sentiment Analysis: Federated LoRA + retain-only machine-unlearning prototype.

Dataset CSV must contain:
  review: movie review text
  sentiment: positive / negative

This is a research prototype. Clients are simulated on one machine; the audit
file is a local hash chain, not a deployed blockchain. Accuracy is measured
on a held-out test set and is never guaranteed.
"""
import argparse
import copy
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(value):
    value = str(value)
    value = re.sub(r"<br\s*/?>", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.enc = tokenizer(
            list(texts), truncation=True, padding="max_length",
            max_length=max_length
        )
        self.labels = list(map(int, labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx], dtype=torch.long)
                for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def metric_fn(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}


def make_args(output_dir, epochs, batch_size, lr, seed):
    # Compatible with both recent and some older Transformers releases.
    common = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        seed=seed,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
    )
    try:
        return TrainingArguments(
            **common, eval_strategy="epoch",
            logging_strategy="steps",
        )
    except TypeError:
        return TrainingArguments(
            **common, evaluation_strategy="epoch",
            logging_strategy="steps",
        )


def evaluate(model, dataset, args):
    trainer = Trainer(model=model, args=args, eval_dataset=dataset,
                      compute_metrics=metric_fn)
    result = trainer.evaluate()
    return float(result.get("eval_accuracy", 0.0))


def train_model(model, train_ds, val_ds, args):
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds,
        eval_dataset=val_ds, compute_metrics=metric_fn
    )
    trainer.train()
    return model, float(trainer.evaluate().get("eval_accuracy", 0.0))


def partition_indices(indices, clients, seed):
    rng = np.random.default_rng(seed)
    shuffled = np.array(indices)
    rng.shuffle(shuffled)
    return [part.tolist() for part in np.array_split(shuffled, clients)]


def hash_log(path, event):
    previous = "0" * 64
    if path.exists():
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if lines:
            previous = json.loads(lines[-1])["hash"]
    record = {"time": time.time(), "event": event, "previous_hash": previous}
    payload = json.dumps(record, sort_keys=True).encode("utf-8")
    record["hash"] = hashlib.sha256(payload).hexdigest()
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="IMDB Dataset.csv")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--clients", type=int, default=2)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--local-epochs", type=float, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--max-rows", type=int, default=2000)
    p.add_argument("--forget-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--output-dir", default="outputs")
    a = p.parse_args()
    set_seed(a.seed)

    csv_path = Path(a.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")
    df = pd.read_csv(csv_path)
    required = {"review", "sentiment"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {sorted(required)}; got {list(df.columns)}")
    df = df[["review", "sentiment"]].dropna().copy()
    df["review"] = df["review"].map(clean_text)
    df["label"] = df["sentiment"].astype(str).str.lower().map(
        {"negative": 0, "positive": 1}
    )
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    if a.max_rows and len(df) > a.max_rows:
        df, _ = train_test_split(
            df, train_size=a.max_rows, stratify=df["label"],
            random_state=a.seed
        )
    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df["label"], random_state=a.seed
    )
    train_df, val_df = train_test_split(
        train_df, test_size=0.125, stratify=train_df["label"],
        random_state=a.seed
    )  # 70/10/20 overall

    print(f"Rows: train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}")
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2
    )
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
        lora_dropout=0.05, target_modules=["q_lin", "v_lin"],
        modules_to_save=["pre_classifier", "classifier"]
    )
    # DistilBERT uses q_lin/v_lin. For another model, adapt target_modules.
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()

    train_ds = ReviewDataset(train_df.review, train_df.label, tokenizer, a.max_length)
    val_ds = ReviewDataset(val_df.review, val_df.label, tokenizer, a.max_length)
    test_ds = ReviewDataset(test_df.review, test_df.label, tokenizer, a.max_length)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    targs = make_args(out / "train", a.local_epochs, a.batch_size,
                      a.learning_rate, a.seed)

    # Simulated federated clients: train client subsets sequentially.
    client_parts = partition_indices(list(range(len(train_df))), a.clients, a.seed)
    print(f"Simulating {a.clients} clients; {a.rounds} federated round(s).")
    best_val = -1.0
    for rnd in range(a.rounds):
        candidates = []
        for cid, ids in enumerate(client_parts):
            if not ids:
                continue
            local_model = copy.deepcopy(model)
            local_ds = ReviewDataset(
                train_df.iloc[ids].review, train_df.iloc[ids].label,
                tokenizer, a.max_length
            )
            local_model, local_val = train_model(local_model, local_ds, val_ds, targs)
            candidates.append((len(ids), local_model, local_val))
            print(f"Round {rnd+1}, client {cid+1}: validation accuracy={local_val:.4f}")
        # Select the candidate with the best validation score as a conservative
        # single-machine prototype (not a true parameter-averaged FedAvg).
        if candidates:
            candidate = max(candidates, key=lambda x: x[2])[1]
            candidate_val = max(x[2] for x in candidates)
            if candidate_val >= best_val:
                model = candidate
                best_val = candidate_val
        print(f"Accepted validation accuracy after round {rnd+1}: {best_val:.4f}")

    # Forget a small subset from client 0, then retrain from the same pretrained
    # initialization on the retain-only data. This is a baseline, not exact proof.
    forget_ids = set(client_parts[0][:max(1, int(len(client_parts[0]) * a.forget_fraction))])
    retain_ids = [i for i in range(len(train_df)) if i not in forget_ids]
    hash_log(out / "audit_ledger.jsonl", {
        "action": "unlearning_request", "forgotten_records": len(forget_ids)
    })
    print(f"Unlearning: removed {len(forget_ids)} records; retraining on {len(retain_ids)} retain records.")
    base2 = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)
    unlearned_model = get_peft_model(base2, lora)
    retain_ds = ReviewDataset(
        train_df.iloc[retain_ids].review, train_df.iloc[retain_ids].label,
        tokenizer, a.max_length
    )
    unlearned_model, unlearn_val = train_model(unlearned_model, retain_ds, val_ds, targs)
    hash_log(out / "audit_ledger.jsonl", {
        "action": "unlearning_completed", "validation_accuracy": unlearn_val
    })

    # Final test is evaluated once for each final model; no test-based tuning.
    test_args = make_args(out / "test", 1, a.batch_size, a.learning_rate, a.seed)
    final_trainer = Trainer(model=unlearned_model, args=test_args,
                            eval_dataset=test_ds, compute_metrics=metric_fn)
    metrics = final_trainer.evaluate()
    predictions = final_trainer.predict(test_ds).predictions.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_df.label, predictions, average="binary", zero_division=0
    )
    report = {
        "test_accuracy": float(metrics.get("eval_accuracy", 0.0)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "pre_unlearning_best_validation_accuracy": float(best_val),
        "post_unlearning_validation_accuracy": float(unlearn_val),
        "train_rows": len(train_df), "validation_rows": len(val_df),
        "test_rows": len(test_df), "forgotten_records": len(forget_ids),
        "note": "Measured result only; no accuracy guarantee. Clients simulated locally."
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    unlearned_model.save_pretrained(out / "final_adapter")
    tokenizer.save_pretrained(out / "final_adapter")
    print(json.dumps(report, indent=2))
    print(f"Saved outputs to: {out.resolve()}")


if __name__ == "__main__":
    main()
