"""Verify input provenance, cross-check assignments and summarize Experiment 6."""
import csv
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import median

from fetch3 import OUT as DATA, IDS
from score3 import aggregate, metrics, midi_events, write_csv
from verify3 import assignment

ROOT = Path("build/experiment6")
RESULTS = Path("benchmarks/results6")


def trace(mode, short):
    with sqlite3.connect(f"file:{ROOT}/{mode}.sqlite?mode=ro", uri=True) as db:
        rows = list(db.execute("""
            SELECT value, graphId IS NOT NULL, COUNT(*), SUM(end-start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName=id
            WHERE value LIKE '%project<%' GROUP BY 1,2
        """))
    assert short["sha256"] in (ROOT/f"{mode}.log").read_text()
    assert rows and all(f"project<{mode[-1]}>" in r[0].replace("(int)", "") for r in rows), rows
    assert sum(r[2] for r in rows) == short["tokens"]*18, rows
    assert sum(r[2] for r in rows if r[1]) == (short["tokens"]-1)*18
    return dict(kernel=rows[0][0], total_calls=sum(r[2] for r in rows),
                graph_calls=sum(r[2] for r in rows if r[1]),
                projection_us_per_selection=sum(r[3] for r in rows)/1000/short["tokens"])


def main():
    raw = json.loads((ROOT/"runs.json").read_text())
    assert list(raw)==["stock","bf16","int8","int4"]
    RESULTS.mkdir(exist_ok=True)
    scored, summary = [], {}
    with Path("benchmarks/results3/sources.csv").open(encoding="utf8") as f:
        sources = {int(row["id"]):row for row in csv.DictReader(f)}
    for i in IDS:
        for ext, key in (("mid","midi_sha256"), ("wav","wav_sha256")):
            assert hashlib.sha256((DATA/f"{i}.{ext}").read_bytes()).hexdigest()==sources[i][key]
        ref = midi_events(DATA/f"{i}.mid")
        for mode, report in raw.items():
            row = report["validation"][str(i)]
            events = row["events"]
            values = metrics(ref, events, int(row["limit"]))
            for kind, labels in ref.items():
                count, err = assignment(labels, events["off" if kind=="key" else kind])
                assert count == values[kind+"_tp"]
                if count:
                    assert abs(err/count-values[kind+"_mae_ms"]) < 1e-6
            if mode == "stock":
                base = values["on_f1"]
            scored.append(dict(id=i, mode=mode, seconds=row["seconds"], tokens=row["tokens"],
                               delta_stock_pp=100*(values["on_f1"]-base), **values))
    assert len(scored)==48
    for mode, data in raw.items():
        rows = [r for r in scored if r["mode"]==mode]
        pooled = aggregate(rows)
        assert pooled["on_tp"]+pooled["on_fn"]==1035
        clips = data["clips"]
        for key, seconds in [("short",4),("long",45)]:
            clip = clips[key]
            assert len(clip["seconds"])==4 and min(clip["seconds"])>0
            clip["median_s"] = median(clip["seconds"])
            clip["throughput"] = seconds/clip["median_s"]
            clip["speedup"] = median(raw["stock"]["clips"][key]["seconds"])/clip["median_s"]
        total = sum(r["seconds"] for r in rows)
        summary[mode] = dict(weight_bytes=data["weight_bytes"], clips=clips, validation=pooled,
                             validation_seconds=total, validation_tokens=sum(r["tokens"] for r in rows))
        print(mode, round(clips["long"]["median_s"],3), round(total,2),
              {k:round(v,5) for k,v in pooled.items() if k.endswith("_f1")},flush=True)
    write_csv(RESULTS/"scores.csv", scored)
    for mode in ("int8","int4"):
        summary[mode]["trace"] = trace(mode,raw[mode]["clips"]["short"])
    forced = json.loads((ROOT/"forced.json").read_text())
    assert set(forced) == set(raw)
    for mode, r in forced.items():
        samples = r["ms_per_token"]["forced"]
        assert (r["fixture"],r["first"],r["steps"],r["prompt"]) == ("long-1",33,64,439)
        assert len(samples)==9 and median(samples)==r["median_ms"]["forced"]
        summary[mode]["forced_ms"] = median(samples)
    (RESULTS/"forced.json").write_text(json.dumps(forced,indent=2,allow_nan=False)+"\n")
    (RESULTS/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
