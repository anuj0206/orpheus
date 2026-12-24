"""Summarize paired M5.6 traces without publishing performance tokens."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path

from decoder_validation import (DATA, IDS, OUT, assignment, check_sources, events,
                                metrics, midi_events, tr)


def read(path, key):
    rows = list(map(json.loads, path.read_text(encoding="utf-8-sig").splitlines()))
    indexed = {int(row[key].split("-")[-1]): row for row in rows}
    assert len(rows) == len(IDS) and set(indexed) == set(IDS)
    return indexed


def score(labels, tokenizer, tokens):
    output = events(tokenizer.decode(tokens))
    values = metrics(labels, output, 0)
    counts = {}
    for key in ("on", "off", "pedal"):
        matched, error = assignment(labels[key], output[key])
        assert values[key + "_tp"] == matched
        if matched:
            assert abs(error / matched - values[key + "_mae_ms"]) < 1e-6
        counts[key] = [int(values[key + "_" + metric]) for metric in ("tp", "fp", "fn")]
    counts["velocity_mae"] = round(values["velocity_mae"], 6)
    return counts


def summarize(directory, precision):
    tokenizer = tr.AmtTokenizer()
    baseline = read(OUT / f"{precision}.jsonl", "window")
    runs = {name: read(directory / name / f"{precision}-probes.jsonl", "case")
            for name in ("selector", "candidate")}
    for i in IDS:
        labels = midi_events(DATA / f"{i}.mid")
        ref = runs["selector"][i]["reference"]
        base = baseline[i]["tokens"]
        report = dict(precision=precision, recording=i, choices=runs["selector"][i]["reference_steps"],
                      aria=score(labels, tokenizer, ref), native=score(labels, tokenizer, base))
        for variant, rows in runs.items():
            row = rows[i]
            assert row["precision"] == precision and row["reference"] == ref
            assert report["choices"] == row["reference_steps"]
            tokens = row["native"]
            delta = [j for j, (a, b) in enumerate(zip_longest(base, tokens)) if a != b]
            if variant == "selector" and delta:
                assert precision == "int8" and i == 87 and delta == [518, 773, 775, 777]
                assert base[518] == 403 and tokens[518] == 404
            timing = row["events"]
            report[variant] = dict(
                **score(labels, tokenizer, tokens), changed_native_positions=len(delta),
                forced_differences=row["forced_differences"], exact=row["exact"],
                logit_max=round(row["logits"]["max_abs"], 8), logit_rmse=round(row["logits"]["rmse"], 8),
                missing=timing["missing"], extra=timing["extra"],
                shifted_over_50ms=sum(abs(c["delta_ms"]) > 50 for c in timing["changes"]))
        yield report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions to validate scores")
    check_sources()
    for mode in ("int8", "bf16"):
        for report in summarize(args.directory, mode):
            print(json.dumps(report, separators=(",", ":")))
