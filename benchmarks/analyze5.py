"""Extract hardware counters and verify Experiment 5 output before publishing it."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path("build/experiment5")
OUT = Path("benchmarks/results5")
FIELDS = dict(
    ns="gpu__time_duration.sum",
    read_bytes="dram__bytes_read.sum",
    write_bytes="dram__bytes_write.sum",
    dram_pct="dram__throughput.avg.pct_of_peak_sustained_elapsed",
    l2_hits_pct="lts__t_sector_hit_rate.pct",
    occupancy_pct="sm__warps_active.avg.pct_of_peak_sustained_active",
    sm_pct="sm__throughput.avg.pct_of_peak_sustained_elapsed",
    tensor_instructions="sm__inst_executed_pipe_tensor_v2.sum",
    sectors="l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    requests="l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
)


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT/"counters.csv").open() as f:
        reader = csv.DictReader(f)
        units = next(reader)
        assert units[FIELDS["ns"]] == "ns" and units[FIELDS["read_bytes"]] == "byte"
        rows = {}
        for row in reader:
            item = {key:float(row[col]) for key,col in FIELDS.items()}
            item["dram_GB_s"] = (item["read_bytes"]+item["write_bytes"])/item["ns"]
            item["sectors_per_request"] = item["sectors"]/item["requests"]
            rows[row["Kernel Name"]] = item
    assert len(rows)==7 and {int(k.split("_")[-1]) for k in rows} == {1,3,5,10,12,16,17}
    gemv = json.loads((ROOT/"gemv.json").read_text())
    storage = json.loads((ROOT/"storage.json").read_text())
    assert storage["parameters"] == 6*(2304*768 + 2*3072*768)
    for key, shape in dict(qkv=[2304,768],expand=[3072,768],contract=[768,3072]).items():
        data = gemv["projections"][key]
        assert data["shape"] == shape and len(data["results"])==6
        for r in data["results"].values():
            assert len(r["us"])==15 and min(r["us"])>0 and median(r["us"])==r["median_us"]
            assert abs(r["weight_bytes"]/r["median_us"]/1e3-r["effective_GB_s"]) < 1e-6
    for clip in ("long","short"):
        result = storage["clips"][clip]
        for mode in ("stock","bf16"):
            r = result[mode]
            assert len(r["seconds"])==4 and median(r["seconds"])==r["median_s"]
        print(clip, "speedup", result["stock"]["median_s"]/result["bf16"]["median_s"],
              "identical", result["stock"]["sha256"]==result["bf16"]["sha256"])
    for name, data in dict(counters=rows,gemv=gemv,storage=storage).items():
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
