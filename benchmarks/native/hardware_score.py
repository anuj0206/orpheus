"""Aggregate stage times and launch resources without publishing any model inputs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sqlite3

from m8_summary import dist

ROOT = Path('build/hardware')
PLANS = ('generic','steps','multi','production')
STAGES = ('frontend','conv','blocks','cross_kv','prompt','decode')


def profile(mode, workload):
    source = ROOT / f"{mode}-{workload}.jsonl"
    header, *rows = map(json.loads, source.read_text().splitlines())
    live = workload == 'live'
    assert header['precision'] == mode and header['live'] == live
    n = header['repeats']
    assert n > 0 and header['sms'] > 0
    plans = rows[:len(PLANS)]
    assert tuple(r['plan'] for r in plans) == PLANS
    assert all(r['graphs'] == 6 and r['workspace'] > 0 for r in plans)
    yield dict(stage='hardware',**header,plans=plans)
    samples = rows[len(PLANS):]
    cases = {r['case'] for r in samples}
    assert len(cases) == 12 if live else cases == {'short-0','long-1'}
    assert Counter((r['case'],r['plan'],r['iteration']) for r in samples) == Counter(
        (case,p,j) for case in cases for p in PLANS for j in range(n))
    assert all(math.isfinite(v) and v >= 0 for r in samples
               for v in [r['wall'], *(r['stages'][s] for s in STAGES)])
    assert all(r['wall'] > 0 and 0 < r['steps'] <= r['scheduled'] for r in samples)
    for name in (['first_update'] if live else sorted(cases)):
        batch = [r for r in samples if live or r['case'] == name]
        ref = {(r['case'],r['iteration']):r for r in batch if r['plan']=='generic'}
        for plan in PLANS:
            g = [r for r in batch if r['plan']==plan]
            def base(r):
                return ref[r['case'],r['iteration']]
            assert all(base(r)['prompt_tokens']==r['prompt_tokens'] for r in g)
            yield dict(stage='timing',precision=mode,workload=name,plan=plan,
                       cases=len({r['case'] for r in g}),samples=len(g),warmups_per_case=1,
                       wall_ms=dist(r['wall'] for r in g),
                       saved_ms=dist(base(r)['wall']-r['wall'] for r in g),
                       gpu_ms={s:dist(r['stages'][s] for r in g) for s in STAGES},
                       changed_vs_generic=sorted({r['case'] for r in g if not r['same_as_generic']}),
                       changed_vs_multi=sorted({r['case'] for r in g if not r['same_as_multi']}))


def trace(case):
    # Nsight names are build-specific. Keep the library symbols opaque.
    source = ROOT / f'trace-{case}.sqlite'
    db = sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        (begin,end), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='orpheus.window'")
        rows = db.execute("""
            SELECT value, count(*), sum(end-start), min(blockX*blockY*blockZ), max(blockX*blockY*blockZ),
                   min(gridX*gridY*gridZ), max(gridX*gridY*gridZ), min(registersPerThread), max(registersPerThread),
                   min(staticSharedMemory+dynamicSharedMemory), max(staticSharedMemory+dynamicSharedMemory)
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName
            WHERE start>=? AND end<=? GROUP BY value ORDER BY sum(end-start) DESC
        """,(begin,end)).fetchall()
        count, = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        assert sum(r[1] for r in rows) == count > 0
    finally:
        db.close()
    total = sum(r[2] for r in rows)
    yield dict(stage="trace",case=case,precision="int8",calls=count,kernel_ms=round(total/1e6,4),
               kernels=[dict(name=r[0],calls=r[1],ms=round(r[2]/1e6,4),pct=round(r[2]*100/total,3),
                             threads=r[3:5],blocks=r[5:7],registers=r[7:9],shared_bytes=r[9:11]) for r in rows])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("revision","driver","power"):
        parser.add_argument("--"+arg, required=True)
    parser.add_argument("--traces",action="store_true")
    args = vars(parser.parse_args())
    traces = args.pop("traces")
    rows = []
    for mode in ("int8","bf16"):
        for workload in ("live","offline"):
            rows.extend(profile(mode,workload))
    if traces:
        for case in ("prefix-1159-100","long-1"):
            rows.extend(trace(case))
    for row in rows:
        print(json.dumps(dict(args,**row), separators=(",",":"), allow_nan=False))
