"""Review forced choices and free event regressions. Raw traces stay under build/."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path

from decoder_parity import read, score
from decoder_validation import DATA, IDS, aggregate, check_sources, events, metrics, midi_events, tr
from score2 import match


def edits(before, after):
    return [dict(op=op, before=i, after=j, removed=before[i:k], added=after[j:l])
            for op, i, k, j, l in SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
            if op != "equal"]


def changes_in_matches(labels, before, after):
    # Preserve multiplicity when the recording has simultaneous events.
    result = {}
    for kind in ("on", "off", "pedal"):
        a = Counter(x for x, _ in match(labels[kind], before[kind]))
        b = Counter(x for x, _ in match(labels[kind], after[kind]))
        result[kind] = {"lost": list((a - b).elements()), "gained": list((b - a).elements())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-m5", type=Path, help="optional directory with M5 selector probes")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with assertions enabled")
    check_sources()
    tokenizer = tr.AmtTokenizer()
    summaries, details = [], []
    for mode in ("int8", "bf16"):
        runs = read(args.directory / f"{mode}.jsonl", "window")
        prior = read(args.verify_m5 / f"{mode}-probes.jsonl", "case") if args.verify_m5 else None
        sources = ("aria", "saved", "pcm")
        pooled = {source: [] for source in sources}
        for i in IDS:
            row = runs[i]
            assert row["precision"] == mode and row["stop"] in ("window", "eos")
            assert row["complete"] == len(row["tokens"]) - (row["stop"] == "eos")
            assert row["stop"] == row["aria_stop"] == row["saved_stop"]
            if prior:
                assert prior[i]["native"] == row["saved"] and prior[i]["reference"] == row["aria"]
            labels = midi_events(DATA / f"{i}.mid")
            tokens = dict(aria=row["aria"], saved=row["saved"], pcm=row["tokens"])
            decoded = {key: tokenizer.decode(seq) for key, seq in tokens.items()}
            counts = {}
            output = {k: events(seq) for k, seq in decoded.items()}
            for source in sources:
                values = metrics(labels, output[source], 0)
                counts[source] = score(labels, tokenizer, tokens[source])
                if source == "aria":
                    baseline = values["on_f1"]
                pooled[source].append(dict(delta_stock_pp=100 * (values["on_f1"] - baseline), **values))
            changes = row["changes"]
            mismatches = {a + "_vs_" + b: sum(c[a] != c[b] for c in changes)
                          for a, b in (("saved", "aria"), ("pcm", "aria"), ("pcm", "saved"))}
            if prior:
                assert prior[i]["forced_differences"] == mismatches["saved_vs_aria"]
            assert len(set(c["step"] for c in changes)) == len(changes)
            assert all(0 <= c["step"] < row["matched_steps"] for c in changes)
            # A forced fork must explain the first visible free-running divergence.
            for key in ("saved", "pcm"):
                if tokens[key] != tokens["aria"]:
                    first = next(c for c in changes if c[key] != c["aria"])
                    j = first["step"]
                    assert tokens[key][:j] == tokens["aria"][:j]
                    if j < min(len(tokens[key]), len(tokens["aria"])):
                        assert tokens[key][j] == first[key]
            types = Counter(tokenizer.decode([c["aria"]])[0][0] for c in changes if c["pcm"] != c["aria"])
            matches = {k: changes_in_matches(labels, output[k], output["pcm"]) for k in ("aria", "saved")}
            delta = {k: {kind: [len(item["lost"]), len(item["gained"])]
                         for kind, item in group.items()} for k, group in matches.items()}
            details.append(dict(id=i, mode=mode, forced=changes, matches=matches,
                                free={k: edits(decoded[k], decoded["pcm"]) for k in ("aria", "saved")}))
            summaries.append(dict(mode=mode, id=i, steps=row["matched_steps"], forced=mismatches,
                                  forced_types=types, match_changes=delta, exact_aria=tokens["pcm"] == tokens["aria"],
                                  exact_saved=tokens["pcm"] == tokens["saved"],
                                  embedding_rmse=row["embedding_rmse"], embedding_max=row["embedding_max"],
                                  **counts))
        for source, rows in pooled.items():
            totals = aggregate(rows)
            assert totals["on_tp"] + totals["on_fn"] == 1035
            print(mode, source, json.dumps({k: round(v, 6) for k, v in totals.items()
                  if k.startswith(("on_", "off_", "pedal_", "velocity"))}))
    for name, rows in (("summary", summaries), ("differences", details)):
        with (args.directory / f"{name}.jsonl").open("w", encoding="utf8", newline="\n") as f:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
