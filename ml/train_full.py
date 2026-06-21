#!/usr/bin/env python3
"""ml/train_full.py
Training script that merges public toxicity datasets and fine-tunes DistilBERT.
Usage example:
  python ml/train_full.py --train_files data/jigsaw.csv data/founta.csv --model_name distilbert-base-uncased --output_dir models/distilbert_toxic --epochs 3
"""
import argparse, os, random, json
from pathlib import Path
import pandas as pd
from datasets import Dataset, DatasetDict, load_metric
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import torch

def load_csvs(paths):
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        if 'text' in df.columns and 'label' in df.columns:
            dfs.append(df[['text','label']])
        else:
            # try common column names
            txt_col = None
            lab_col = None
            for c in df.columns:
                if c.lower() in ('text','comment','comment_text'):
                    txt_col = c
                if c.lower() in ('label','toxic','target'):
                    lab_col = c
            if txt_col and lab_col:
                dfs.append(df[[txt_col, lab_col]].rename(columns={txt_col:'text', lab_col:'label'})[['text','label']])
    if not dfs:
        raise ValueError('No compatible CSVs provided. Each CSV must contain text and label columns.')
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.dropna().reset_index(drop=True)
    # map labels to binary 0/1 if not already
    if combined['label'].dtype == object:
        combined['label'] = combined['label'].apply(lambda x: 1 if str(x).lower() in ('1','true','toxic','abusive','hate','offensive') else 0)
    else:
        combined['label'] = combined['label'].astype(int).clip(0,1)
    return combined

def tokenize_fn(examples, tokenizer, max_length=128):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=max_length)

def main(args):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print('Loading CSVs...', args.train_files)
    df = load_csvs(args.train_files)
    print('Total messages:', len(df))
    # simple split
    train = df.sample(frac=0.9, random_state=42)
    val = df.drop(train.index)
    ds = DatasetDict({
        'train': Dataset.from_pandas(train.reset_index(drop=True)),
        'validation': Dataset.from_pandas(val.reset_index(drop=True))
    })
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    ds = ds.map(lambda x: tokenize_fn(x, tokenizer, args.max_length), batched=True)
    ds = ds.rename_column('label','labels')
    ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        learning_rate=args.lr,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss'
    )
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # if num_labels==1, logits shape (N,1)
        if isinstance(logits, tuple) or len(logits.shape)==1:
            logits = np.array(logits)
        probs = 1 / (1 + np.exp(-logits.squeeze()))
        preds = (probs >= 0.5).astype(int)
        acc = (preds == labels).mean()
        from sklearn.metrics import f1_score, precision_score, recall_score
        f1 = f1_score(labels, preds, zero_division=0)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        return {'accuracy': float(acc), 'f1': float(f1), 'precision': float(prec), 'recall': float(rec)}
    trainer = Trainer(model=model, args=training_args, train_dataset=ds['train'], eval_dataset=ds['validation'], compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(args.output_dir)
    print('Training complete. Model saved to', args.output_dir)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train_files', nargs='+', required=True)
    p.add_argument('--model_name', default='distilbert-base-uncased')
    p.add_argument('--output_dir', default='models/distilbert_toxic')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-5)
    args = p.parse_args()
    main(args)
