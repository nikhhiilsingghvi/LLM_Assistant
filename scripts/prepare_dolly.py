"""Split databricks-dolly-15k into train/test JSONL in the format finetune_lora.py reads.

Usage: python scripts/prepare_dolly.py databricks-dolly-15k.jsonl out_dir
"""
import json
import random
import sys
from pathlib import Path

source, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
random.Random(42).shuffle(rows)
out.mkdir(parents=True, exist_ok=True)
for name, part in (("test", rows[:500]), ("train", rows[500:])):
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in part:
            # ASCII-escaped so the loader works whatever the OS default encoding is
            f.write(json.dumps({"instruction": r["instruction"], "input": r["context"], "output": r["response"]}) + "\n")
    print(name, len(part))
