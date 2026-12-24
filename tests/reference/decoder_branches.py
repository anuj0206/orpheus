"""Score native forced-prefix interventions against the locked M4 labels."""
from collections import Counter
import json
from pathlib import Path

from decoder_validation import DATA, check_sources, events, metrics, midi_events, tr, assignment, write_csv
from score2 import match
from score3 import KINDS

OUT = Path("build/m5")


def summarize(record, baseline, tokenizer):
    case = record["case"]
    assert record["precision"] == baseline["precision"]
    assert record["forced_differences"] == len(record["branches"]) == baseline["forced_differences"]
    assert record["branches"][-1]["tokens"] == record["reference"]
    ref = midi_events(DATA / (case.split("-")[1] + ".mid"))
    rows = []
    previous = {}
    for branch in [{"tokens": record["native"]}, *record["branches"]]:
        pred = events(tokenizer.decode(branch["tokens"]))
        scores = metrics(ref, pred, 0)
        step = branch.get("step", -1)
        row = dict(case=case, through=step, reference=branch.get("reference"), native=branch.get("native"),
                   ref_margin=branch.get("ref_ranks", {}).get("margin"),
                   native_margin=branch.get("native_ranks", {}).get("margin"),
                   max_abs=branch.get("logits", {}).get("max_abs"), rmse=branch.get("logits", {}).get("rmse"))
        for kind in KINDS:
            tp, err = assignment(ref[kind], pred[kind])
            assert tp == scores[kind + "_tp"]
            if tp:
                assert abs(err / tp - scores[kind + "_mae_ms"]) < 1e-6
            for key in ("tp", "fp", "fn"):
                name = kind + "_" + key
                row[name] = scores[name]
                if not rows:
                    assert scores[name] == baseline["validation"]["native"][name]
                if branch is record["branches"][-1]:
                    assert scores[name] == baseline["validation"]["reference"][name]
            pairs = match(ref[kind], pred[kind])
            unmatched = Counter(pred[kind]) - Counter(b for _, b in pairs)
            missed = Counter(ref[kind]) - Counter(a for a, _ in pairs)
            if rows and (row[kind + "_tp"], row[kind + "_fp"]) != (
                    rows[-1][kind + "_tp"], rows[-1][kind + "_fp"]):
                for label, before, after in zip(("FP", "FN"), previous[kind], (unmatched, missed)):
                    print(case, step, kind, label, "removed", list((before - after).elements()),
                          "added", list((after - before).elements()))
            previous[kind] = unmatched, missed
        rows.append(row)
    return rows


if __name__ == "__main__":
    check_sources()
    tokenizer = tr.AmtTokenizer()
    baselines = {r["case"]: r for r in map(json.loads, Path("benchmarks/native/m4-probes.jsonl").read_text().splitlines())}
    results = []
    for mode in ("int8", "bf16"):
        for line in (OUT / f"{mode}.jsonl").read_text(encoding="utf-8-sig").splitlines():
            record = json.loads(line)
            results.extend(summarize(record, baselines.pop(record["case"]), tokenizer))
    assert not baselines
    write_csv(OUT / "branches.csv", results)
