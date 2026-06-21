#!/usr/bin/env python3
# Inference script: score synthetic users using a HF model and aggregate per-user
import json, argparse
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from tqdm import tqdm
def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model
def predict_batch(tokenizer, model, texts, batch_size=32, device='cpu'):
    probs=[]
    for i in range(0,len(texts),batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors='pt')
        with torch.no_grad():
            out = model(**enc)
        logits = out.logits
        if logits.shape[1]==1:
            p = torch.sigmoid(logits).squeeze(-1).cpu().numpy().tolist()
        else:
            p = torch.softmax(logits, dim=-1)[:,1].cpu().numpy().tolist()
        probs.extend(p)
    return probs
def main(args):
    with open(args.synthetic_csv,'r',encoding='utf8') as fh:
        lines=[json.loads(l) for l in fh]
    tokenizer, model = load_model(args.hf_model)
    all_texts=[]
    user_map=[]
    for idx,rec in enumerate(lines):
        texts = rec.get('twitter_comments',[])+rec.get('discord_comments',[])
        for t in texts:
            all_texts.append(t)
            user_map.append(idx)
    probs = predict_batch(tokenizer, model, all_texts, batch_size=32)
    per_user = {}
    for i,p in enumerate(probs):
        uid = user_map[i]
        per_user.setdefault(uid,[]).append(p)
    out=[]
    for uid,plist in per_user.items():
        avg = sum(plist)/len(plist)
        out.append({'user_id': lines[uid]['user_id'], 'avg_prob': avg, 'n_messages': len(plist)})
    import csv
    with open(args.out_csv,'w',newline='',encoding='utf8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['user_id','avg_prob','n_messages'])
        writer.writeheader()
        writer.writerows(out)
    print('Wrote', args.out_csv)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--synthetic_csv', required=True)
    p.add_argument('--hf_model', default='distilbert-base-uncased')
    p.add_argument('--out_csv', default='synthetic_user_predictions.csv')
    args = p.parse_args()
    main(args)
