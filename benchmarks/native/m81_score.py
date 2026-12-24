"""Audit M8.1 against the native M6 windows. Emit only aggregate results."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch3 import IDS, OUT, START, END
from score2 import match
from score3 import midi_events, metrics, aggregate, KINDS

ROOT = Path("build/m81")
MODES = ("reference", "simt", "tensor", "compensated", "ordered")


def read(path):
    return list(map(json.loads, path.read_text(encoding="utf-8-sig").splitlines()))


def stats(values):
    v = sorted(values)
    return dict(n=len(v), median=round(median(v), 6), p95=round(v[(95*len(v)-1)//100], 6))


def errors(rows, field):
    values = [r[field] for r in rows]
    return dict(changed=sum(x["changed"] for x in values), count=sum(x["count"] for x in values),
                mean_rmse=mean(x["rmse"] for x in values), peak=max(x["max"] for x in values))


def kernel():
    rows = read(ROOT / "kernel.jsonl")
    for n in (1500, 475):
        for mode in MODES:
            group = [r for r in rows if r["kernel"] == mode and r["rows"] == n]
            check = [r for r in group if not r["iteration"]]
            assert Counter(int(r["id"]) for r in check) == Counter(IDS)
            assert Counter((int(r["id"]),r["iteration"]) for r in group) == Counter(
                (i,j) for i in IDS for j in range(8))
            if mode == "ordered":
                assert sum(r["native"]["changed"] for r in check) == 0
            yield dict(workload="kernel", kernel=mode, queries=n, keys=1500, warmups=2,
                       gpu_ms=stats(r["ms"] for r in group), native=errors(check,"native"),
                       aria=errors(check,"aria"))


def event_stream(tokens):
    # Native M6 continuation IDs in the same half-open 10 s region as Experiment 3.
    i = 0
    while i < len(tokens):
        op, stamp = tokens[i:i+2]
        assert 133 <= op <= 390 and 418 <= stamp < 2418
        kind = "on" if op < 261 else "off" if op < 389 else "pedal"
        pitch = op - {"on":133, "off":261, "pedal":389}[kind]
        t = (stamp-418)*10
        v = 0
        if kind == "on":
            assert 392 <= tokens[i+2] < 418
            v = (tokens[i+2]-392)*5
            i += 1
        if START <= t < END:
            yield (kind,t,pitch,v)
        i += 2


def events(tokens):
    result = {k: [] for k in KINDS}
    for k,t,pitch,velocity in event_stream(tokens):
        result[k].append((t,pitch,velocity))
    return result


def label_counts(labels, output):
    return {k: Counter(pair[0] for pair in match(labels[k],output[k])) for k in KINDS}


def same(a,b):
    return all(a[k] == b[k] for k in ("tokens","stop","steps","complete","scheduled"))


def boundaries(rows, ref):
    def extract(r, end):
        return [e for e in event_stream(r["tokens"][:r["complete"]]) if e[1] < end]
    result = {}
    for name in ("update", "available"):
        changed, count = [], 0
        for r in rows:
            key = r["id"]
            end = START+50+(int(key.split("-")[-1]) if name == "available" else 0)
            original = extract(ref[key],end)
            count += len(original)
            if original != extract(r,end):
                changed.append(key)
        result[name] = dict(reference_events=count, changed=changed)
    return result


def audit(precision, labels):
    expected = {int(r["window"]):r for r in read(Path("build/m6/results") / (precision+".jsonl"))}
    previous = {r["id"]:r["pcm"] for r in read(Path("benchmarks/native/m6-parity.jsonl"))
                if r["mode"] == precision}
    records = read(ROOT / f"{precision}-audit.jsonl")
    assert Counter((r["kernel"],int(r["id"])) for r in records) == Counter((k,i) for k in MODES for i in IDS)
    runs = {(r["kernel"],int(r["id"])):r for r in records}
    for mode in MODES:
        rows, pool, changed = [], [], []
        differences = {k: Counter() for k in KINDS}
        for i in IDS:
            base = runs["reference",i]
            assert base["tokens"] == expected[i]["tokens"] and base["stop"] == expected[i]["stop"]
            r = runs[mode,i]
            assert r["precision"] == precision and r["stop"] == "window" and r["complete"] == len(r["tokens"])
            before, after = events(base["tokens"]), events(r["tokens"])
            native, candidate = label_counts(labels[i],before), label_counts(labels[i],after)
            score = metrics(labels[i],after,0)
            for k in KINDS:
                if mode == "reference":
                    assert [score[k+"_"+field] for field in ("tp","fp","fn")] == previous[i][k]
                differences[k].update(lost=sum((native[k]-candidate[k]).values()),
                                      gained=sum((candidate[k]-native[k]).values()))
            if not same(r,base):
                a,b = base["tokens"],r["tokens"]
                pos = next((j for j,pair in enumerate(zip(a,b)) if pair[0] != pair[1]),min(len(a),len(b)))
                changed.append(dict(case=i, first_choice=pos+1, steps_delta=r["steps"]-base["steps"],
                                    identical_events=before==after))
            if mode == "ordered":
                assert same(r,base) and r["embedding"]["changed"] == 0
            rows.append(r)
            pool.append(dict(score,delta_stock_pp=100*(score["on_f1"]-metrics(labels[i],before,0)["on_f1"])))
        pooled = aggregate(pool)
        assert pooled["on_tp"]+pooled["on_fn"] == 1035
        yield dict(workload="validation",kernel=mode,precision=precision,cases=len(rows),
                   steps=sum(r["steps"] for r in rows),exact=len(rows)-len(changed),differences=changed,
                   embedding=errors(rows,"embedding"),matches=differences,velocity_mae=pooled["velocity_mae"],
                   **{k+"_f1":pooled[k+"_f1"] for k in KINDS})


def timed(precision, name):
    source = read(ROOT / f"{precision}-{name}.jsonl")
    keys = ["short-0","long-1"] if name == "controls" else [
        f"prefix-{i}-{ms}" for i in IDS for ms in (100,150)]
    repeats = 7 if name == "controls" else 3
    assert Counter((r["id"],r["iteration"],r["kernel"]) for r in source) == Counter(
        (key,j,k) for key in keys for j in range(repeats) for k in MODES)
    ref = {r["id"]:r for r in source if r["kernel"]=="reference" and not r["iteration"]}
    for scope in keys if name == "controls" else [name]:
        for mode in MODES:
            rows = [r for r in source if r["kernel"]==mode and (name!="controls" or r["id"]==scope)]
            check = [r for r in rows if not r["iteration"]]
            changed = [r["id"] for r in check if not same(r,ref[r["id"]])]
            if mode=="ordered":
                assert not changed
            yield dict(workload=scope,precision=precision,kernel=mode,warmups=2,cases=len(check),
                       mismatched=changed,wall_ms=stats(r["wall"] for r in rows),
                       boundaries=boundaries(check,ref) if name != "controls" else None,
                       stops=Counter(r["stop"] for r in check),
                       worst_ms=max(r["wall"] for r in rows),
                       through_choice_one_ms=stats(r["first"] for r in rows),
                       decode_ms=stats(r["decode"] for r in rows),
                       within_50ms=sum(r["wall"]<=50 for r in rows),
                       steps=sum(r["steps"] for r in check))


def counters():
    with (ROOT / "counters.csv").open() as f:
        units, *rows = csv.DictReader(l for l in f if l.startswith('"'))
    names = ("attention_kernel<0>", "simt_attention", "tensor_attention<0>",
             "tensor_attention<1>", "ordered_rows")
    for mode, name, row in zip(MODES,names,rows,strict=True):
        assert name in row["Kernel Name"]
        fields = ["sm__inst_executed_pipe_tensor.sum",
                  "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed",
                  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                  "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","launch__registers_per_thread"]
        assert units[fields[3]] == "sector"
        values = {k:float(row[k].replace(",","")) for k in fields}
        assert (values[fields[0]] > 0) == (mode in ("tensor","compensated"))
        yield dict(workload="counters",kernel=mode,queries=1500,keys=1500,launches=1,metrics=values)


def report():
    yield from kernel()
    yield from counters()
    labels = {i:midi_events(OUT / f"{i}.mid") for i in IDS}
    for precision in ("int8","bf16"):
        yield from audit(precision,labels)
        for name in ("controls","prefix"):
            yield from timed(precision,name)
        if precision == "int8":
            yield from timed(precision,"normal")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("revision","driver","power","device","runtime"):
        parser.add_argument("--"+key,required=True)
    metadata = vars(parser.parse_args())
    for row in report():
        print(json.dumps(dict(metadata,**row),separators=(",",":")))
