"""Evaluate native saved-window decoding on the 12 Experiment 6 recordings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from fetch3 import OUT as DATA, IDS
from file1 import Runner, tr
from run3 import audio, load, events
from score3 import aggregate, metrics, midi_events, write_csv
from verify3 import assignment

OUT = Path("build/m4-validation")


def check_sources():
    with Path("benchmarks/results3/sources.csv").open() as f:
        sources = {int(row["id"]): row for row in csv.DictReader(f)}
    for i in IDS:
        for ext, key in (("mid", "midi_sha256"), ("wav", "wav_sha256")):
            path = DATA / f"{i}.{ext}"
            if hashlib.sha256(path.read_bytes()).hexdigest() != sources[i][key]:
                raise ValueError(f"unexpected validation input {path}")


@torch.inference_mode()
def encode():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.backends.cuda.enable_cudnn_sdp(False)
    runner = Runner()
    prompt = torch.tensor(runner.tokenizer.encode([runner.tokenizer.bos_tok]), dtype=torch.float32)
    for i in IDS:
        pcm = audio(load(i), 30000)[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mel = runner.audio.log_mel(pcm)
            encoder = runner.model.encoder(xa=mel)[0]
        assert encoder.shape == (1500, 768) and encoder.dtype == torch.float32
        save_file({"encoder": encoder.cpu().contiguous(), "prompt": prompt}, OUT / f"{i}.safetensors")


def score():
    tokenizer = tr.AmtTokenizer()
    reference = json.loads(Path("build/experiment6/runs.json").read_text())
    results = []
    for mode in ("int8", "bf16"):
        lines = (OUT / f"{mode}.jsonl").read_text(encoding="utf-8-sig").splitlines()
        runs = {int(row["window"]): row for row in map(json.loads, lines)}
        assert len(lines) == len(IDS) and set(runs) == set(IDS)
        for i in IDS:
            row = runs[i]
            assert row["precision"] == mode and row["stop"] in ("window", "eos")
            assert row["complete"] == len(row["tokens"]) - (row["stop"] == "eos")
            ref = midi_events(DATA / f"{i}.mid")
            baseline = reference[mode]["validation"][str(i)]
            original = baseline["events"]
            native = events(tokenizer.decode(row["tokens"]))
            for source, output in (("experiment6", original), ("native", native)):
                values = metrics(ref, output, 0)
                for kind, labels in ref.items():
                    count, error = assignment(labels, output["off" if kind == "key" else kind])
                    assert count == values[kind + "_tp"]
                    if count:
                        assert abs(error / count - values[kind + "_mae_ms"]) < 1e-6
                if source == "experiment6":
                    assert not baseline["limit"]
                    base = values["on_f1"]
                results.append(dict(id=i, mode=mode, source=source,
                                    delta_stock_pp=100 * (values["on_f1"] - base), **values))
        for source in ("experiment6", "native"):
            pooled = aggregate([r for r in results if r["mode"] == mode and r["source"] == source])
            assert pooled["on_tp"] + pooled["on_fn"] == 1035
            print(mode, source, json.dumps(pooled))
    for r in results:
        r["delta_reference_pp"] = r.pop("delta_stock_pp")
    write_csv(OUT / "scores.csv", results)


def summarize_probes():
    """Compare selected eager replays with the compiled and native runs."""
    tokenizer = tr.AmtTokenizer()
    compiled = json.loads(Path("build/experiment6/runs.json").read_text())
    with (OUT / "probes.jsonl").open("w", newline="\n") as out:
        for mode in ("int8", "bf16"):
            native = {row["window"]: row["tokens"] for row in
                      map(json.loads, (OUT / f"{mode}.jsonl").read_text().splitlines())}
            for line in (OUT / f"{mode}-probes.jsonl").read_text().splitlines():
                row = json.loads(line)
                i = row["case"].split("-")[1]
                labels = midi_events(DATA / f"{i}.mid")
                assert row["native"] == native[i] and row["precision"] == mode
                counts = {}
                for source in ("reference", "native", "compiled"):
                    if source == "compiled":
                        output = compiled[mode]["validation"][i]["events"]
                    else:
                        output = events(tokenizer.decode(row.pop(source)))
                    scores = metrics(labels, output, 0)
                    counts[source] = {k: v for k, v in scores.items() if k.endswith(("_tp", "_fp", "_fn"))}
                row["validation"] = counts
                print(json.dumps(row, separators=(",", ":")), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"encode": encode, "score": score, "probes": summarize_probes}
    parser.add_argument("action", choices=actions)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    check_sources()
    actions[args.action]()
