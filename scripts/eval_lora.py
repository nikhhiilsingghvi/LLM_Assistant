"""Held-out loss on the response tokens only, base model vs. LoRA adapter.

Usage: python scripts/eval_lora.py BASE_MODEL ADAPTER_DIR test.jsonl
"""
import json
import math
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetune_lora import format_alpaca


@torch.no_grad()
def response_loss(model, tokenizer, rows, max_len=512):
    total, count = 0.0, 0
    for row in rows:
        ids = tokenizer(format_alpaca(row)).input_ids[:max_len]
        start = len(tokenizer(format_alpaca({**row, "output": ""})).input_ids)
        if start >= len(ids):  # response cut off by truncation
            continue
        x = torch.tensor([ids], device=model.device)
        labels = x.clone()
        labels[0, :start] = -100  # do not score the prompt
        n = len(ids) - max(start, 1)
        total += model(x, labels=labels).loss.item() * n
        count += n
    return total / count, count


base, adapter, test_path = sys.argv[1:4]
with open(test_path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base).to("cuda" if torch.cuda.is_available() else "cpu").eval()
before, n = response_loss(model, tokenizer, rows)
model = PeftModel.from_pretrained(model, adapter).eval()
after, _ = response_loss(model, tokenizer, rows)
for name, loss in (("base", before), ("lora", after)):
    print(f"{name}: loss={loss:.4f} perplexity={math.exp(loss):.2f}")
print(f"examples={len(rows)} response_tokens={n}")
