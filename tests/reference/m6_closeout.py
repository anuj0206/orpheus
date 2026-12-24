"""Score the numerical controls and trace the changes to labeled pedal matches."""
from collections import Counter, defaultdict
import csv
import json
from statistics import mean

from decoder_parity import read, score
from decoder_validation import DATA, IDS, aggregate, check_sources, events, metrics, midi_events, tr
from m6_isolate import ROOT, VARIANTS
from m6_review import changes_in_matches
from score2 import match


def stages(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            grouped[row["stage"]].append(row)
    out = {}
    for name, rows in grouped.items():
        assert len(rows) == len(IDS) and {int(r["id"]) for r in rows} == set(IDS)
        out[name] = dict(changed=sum(int(r["changed"]) for r in rows),
                         count=sum(int(r["count"]) for r in rows),
                         mean_rmse=mean(float(r["rmse"]) for r in rows),
                         peak=max(float(r["max_abs"]) for r in rows))
    return out


def count_matches(labels, output):
    return Counter(x for x, _ in match(labels["pedal"], output["pedal"]))


def evaluate(mode, tokenizer, labels, original):
    for variant in (*VARIANTS, "position"):
        rows = read(ROOT / variant / f"{mode}-generate.jsonl", "window")
        cases = []
        totals = []
        for i in IDS:
            row = rows[i]
            tokens = row["tokens"]
            base = original[i]
            assert row["precision"] == mode and row["stop"] == base["stop"] == "window"
            assert row["complete"] == len(tokens)
            if variant == "native":
                assert tokens == base["tokens"] and row["steps"] == base["steps"]
            output = events(tokenizer.decode(tokens))
            values = metrics(labels[i], output, 0)
            reference = events(tokenizer.decode(base["aria"]))
            delta = values["on_f1"] - metrics(labels[i], reference, 0)["on_f1"]
            totals.append(dict(delta_stock_pp=delta * 100, **values))
            diff = changes_in_matches(labels[i], events(tokenizer.decode(base["tokens"])), output)
            swapped = {k: [len(c["lost"]), len(c["gained"])] for k, c in diff.items()}
            cases.append(dict(id=i, exact_aria=tokens == base["aria"], exact_native=tokens == base["tokens"],
                              match_changes=swapped, **score(labels[i], tokenizer, tokens)))
        pool = aggregate(totals)
        assert pool["on_tp"] + pool["on_fn"] == 1035
        summary = {k: round(v, 7) for k, v in pool.items()
                   if k.startswith(("on_", "off_", "pedal_", "velocity"))}
        print(mode, variant, sum(c["exact_aria"] for c in cases),
              *(summary[k] for k in ("on_f1", "off_f1", "pedal_f1", "velocity_mae")))
        yield dict(mode=mode, variant=variant, totals=summary, cases=cases)


def interventions(mode, tokenizer, labels, original):
    path = ROOT / "native" / f"{mode}-diagnose.jsonl"
    runs = list(map(json.loads, path.read_text(encoding="utf-8-sig").splitlines()))
    assert len(runs) == 3 and {int(r["case"]) for r in runs} == {534, 939, 1159}
    for run in runs:
        i = int(run["case"])
        base = original[i]
        assert run["precision"] == mode and run["native"] == base["tokens"] and run["reference"] == base["aria"]
        changes = [(r["step"], r["aria"], r["pcm"]) for r in base["changes"] if r["aria"] != r["pcm"]]
        assert [(b["step"], b["reference"], b["native"]) for b in run["branches"]] == changes
        previous = run["native"]
        before = count_matches(labels[i], events(tokenizer.decode(previous)))
        for branch in run["branches"]:
            after = count_matches(labels[i], events(tokenizer.decode(branch["tokens"])))
            step = branch["step"]
            assert previous[:step] == branch["tokens"][:step] == run["reference"][:step]
            assert previous[step] == branch["native"] and branch["tokens"][step] == branch["reference"]
            ref, native = branch["ref_ranks"], branch["native_ranks"]
            kind = tokenizer.decode([branch["reference"]])[0][0]
            native_kind = tokenizer.decode([branch["native"]])[0][0]
            shift = branch["native"] - branch["reference"]
            # Preserve only relative numerical changes, never the raw performance.
            yield dict(mode=mode, id=i, step=step, reference_kind=kind, native_kind=native_kind,
                       bin_delta=shift if kind == native_kind and kind in ("vel", "onset") else None,
                       same_argmax=ref["top"] == native["top"],
                       saved_also_differs=any(c["step"] == step and c["aria"] != c["saved"]
                                             for c in base["changes"]),
                       aria_margin=ref["margin"], native_margin=native["margin"],
                       logit_rmse=round(branch["logits"]["rmse"], 7),
                       logit_max=branch["logits"]["max_abs"],
                       pedal_lost=sum((before - after).values()), pedal_gained=sum((after - before).values()))
            before, previous = after, branch["tokens"]
        assert previous == run["reference"]


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    check_sources()
    tokenizer = tr.AmtTokenizer()
    labels = {i: midi_events(DATA / f"{i}.mid") for i in IDS}
    result = dict(stages=stages(ROOT / "stages.csv"), propagation=stages(ROOT / "propagation.csv"),
                  controls=[], interventions=[])
    assert result["stages"]["mel"]["changed"] == 0
    assert result["stages"]["position"]["changed"] == result["propagation"]["position"]["changed"]
    for mode in ("int8", "bf16"):
        rows = read(ROOT.parent / "results" / f"{mode}.jsonl", "window")
        result["controls"].extend(evaluate(mode, tokenizer, labels, rows))
        result["interventions"].extend(interventions(mode, tokenizer, labels, rows))
    with (ROOT / "review.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for name, group in result.items():
            for item in (group if isinstance(group, list) else [group]):
                print(json.dumps({"type": name, **item}, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
