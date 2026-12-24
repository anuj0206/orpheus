"""Check historical input identity, then time warm file transcriptions."""
import hashlib
from collections import Counter
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
import soundfile as sf

from m7_score import verify_midi
from score2 import match

ROOT = Path("build/compiled")


def main():
    # The four archived windows contain every original sample. Verify their
    # overlap and the full original checksum before passing any PCM to Orpheus.
    windows = []
    for i in range(4):
        with safe_open(ROOT / f"long-{i}.safetensors", framework="numpy") as f:
            x = f.get_tensor("pcm").reshape(-1)
            if windows:
                np.testing.assert_array_equal(windows[-1][160000:], x[:-160000])
            windows.append(x)
    pcm = np.concatenate([w[:160000] for w in windows[:3]] + [windows[3][:240000]])
    baseline = json.loads((ROOT / "summary.json").read_text())["clips"]["long"]
    assert hashlib.sha256(pcm.tobytes()).hexdigest() == baseline["pcm_sha256"]
    with TemporaryDirectory() as work:
        work = Path(work)
        audio = work / "long.wav"
        sf.write(audio, pcm, 16000, subtype="FLOAT")
        output = subprocess.check_output(["build/native/release/orpheus-files.exe",
                                          "build/piano-int8.safetensors", work, "timeline",
                                          *([audio]*4)], text=True)
        first, *warm = map(json.loads, output.splitlines())
        assert all(r["calls"] == 4 and not r["retries"] for r in [first, *warm])
        data = json.loads((work/"long-timeline.json").read_text())
        verify_midi(work/"long-timeline.mid", data["events"], len(pcm))
        prior = json.loads((ROOT / "long-reconciled.json").read_text())
        before = [(t[1], note[1], v[1]) for note, t, v in zip(prior, prior[1:], prior[2:])
                  if note[0] == "on" and t[0] == "onset" and v[0] == "vel"]
        after = [(e[1]/16, e[2], e[3]) for e in data["events"] if e[0] == 0]
        pairs = match(before, after)
        missed = Counter(before) - Counter(a for a, _ in pairs)
        extra = Counter(after) - Counter(b for _, b in pairs)
        ms = median(r["ms"] for r in warm)
        print(json.dumps(dict(seconds=45, load_ms=first["load_ms"], first_ms=first["ms"],
                              warm_ms=[r["ms"] for r in warm], median_ms=ms, throughput=45000/ms,
                              attacks=len(after), upstream_attacks=len(before), matches=len(pairs),
                              upstream_only_ms=sorted(e[0] for e in missed.elements()),
                              native_only_ms=sorted(e[0] for e in extra.elements()))))


if __name__ == "__main__":
    main()
