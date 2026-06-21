# Training skeleton using Hugging Face Trainer
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import torch
def main(args):
    print('This is a training skeleton. Replace dataset paths and customize training hyperparams.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train_csv', required=False)
    p.add_argument('--output_dir', default='models/distilbert_toxic_demo')
    args = p.parse_args()
    main(args)
