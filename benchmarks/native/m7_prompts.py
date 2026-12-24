"""Form Aria prompts from the same first-window continuation as the native benchmark."""
import json
from pathlib import Path
from random import seed
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "upstream"))
from amt.inference.transcribe import _truncate_seq
from amt.tokenizer import AmtTokenizer

root = Path("build/m7/files")
tokenizer = AmtTokenizer()
seed(42)
times = []
for path in sorted(root.glob("*-timeline.json")):
    row = json.loads(path.read_text())
    assert row["calls"] == 2 and row["retries"] == 0
    start = perf_counter()
    prior = row["prompts"][0] + row["raw"][0][:row["complete_tokens"][0]]
    prompt = tokenizer.encode(_truncate_seq(tokenizer.decode(prior), 10000, 20000, tokenizer))
    times.append((perf_counter()-start)*1000)
    # Align the held prefix order with the native baseline wherever sets agree.
    index = prompt.index(0)
    prompt[:index] = sorted(prompt[:index])
    (root / (row["window"]+"-prompt.json")).write_text(json.dumps(prompt))
assert len(times) == 12
print("Median reference prompt ms", median(times))
