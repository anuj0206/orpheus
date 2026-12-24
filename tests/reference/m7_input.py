"""Compare native decoding and resampling against existing local M6 inputs."""
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
import soundfile as sf


def main():
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "test.f32"

        def decode(path, mode="sinc"):
            ms = subprocess.check_output(["build/native/release/test_input.exe", str(path),
                                          mode, "--dump", str(raw)], text=True)
            return np.fromfile(raw, dtype="<f4"), float(ms)

        files = sorted(Path("build/experiment3").glob("*.wav"))
        assert len(files) == 12
        for mode in ("sinc", "linear"):
            elapsed, errors, counts = [], [], []
            for path in files:
                x, ms = decode(path, mode)
                with safe_open(f"build/m6/{path.stem}.safetensors", framework="numpy") as saved:
                    y = saved.get_tensor("pcm")
                counts.append(len(x) - len(y))
                n = min(len(x), len(y))
                errors.append(float(np.sqrt(np.mean((x[:n]-y[:n])**2))))
                elapsed.append(ms)
            print(json.dumps(dict(resampler=mode, files=len(files), median_ms=median(elapsed),
                                  max_rmse=max(errors), sample_delta=[min(counts), max(counts)])))
            if mode == "sinc":
                assert max(errors) < 1e-5 and set(counts) == {0}

        data, rate = sf.read(files[0], frames=48000, dtype="float32")
        base = Path(tmp) / "input.wav"
        sf.write(base, data, rate, subtype="PCM_16")
        ref, _ = decode(base)
        for ext, subtype in (("wav", "PCM_24"), ("wav", "PCM_32"), ("wav", "FLOAT"),
                             ("flac", "PCM_16"), ("mp3", None)):
            path = base.with_suffix("." + ext)
            sf.write(path, data, rate, subtype=subtype)
            x, _ = decode(path)
            if ext == "mp3":
                lag = np.correlate(x[:4000], ref[:4000], "full").argmax() - 3999
                print(json.dumps(dict(format=ext, sample_delta=len(x)-len(ref), lag=int(lag))))
                assert abs(lag) < 160
            else:
                np.testing.assert_allclose(x, ref, rtol=0, atol=1e-7)


if __name__ == "__main__":
    main()
