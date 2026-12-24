"""Prepare the first 50 ms update from each local Experiment 3 validation recording."""
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from scipy.signal import resample_poly
import soundfile as sf


def main(rolling=False):
    source = Path("build/experiment3")
    out = Path("build/m82" if rolling else "build/m8")
    out.mkdir(exist_ok=True)
    controls = json.loads((source / "controls.json").read_text())
    assert len(controls) == 12
    # At exactly 48 -> 16 kHz there is a single phase. Use the same six-lobe
    # Hann-windowed sinc as the M7 adapter. Trim the real input before filtering.
    t = np.arange(-19, 20) * (0.99/3)
    taps = np.where(np.abs(t) < 6, 0.33*np.sinc(t)*np.cos(np.pi*t/12)**2, 0).astype("f4")
    for key, record in controls.items():
        path = source / f"{key}.wav"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["wav_hash"]
        duration = 20150 if rolling else 10200
        stereo, rate = sf.read(path, dtype="float32", frames=duration*48)
        assert rate == 48000 and stereo.shape == (duration*48, 2)
        mono = stereo.mean(1).astype("f8")
        prompt = np.array(record["prompt"], dtype="f4")
        assert prompt[0] == 0 and max(prompt) < 1418
        if rolling:
            # Append 50 ms at a time. Replace the previous eight samples, which
            # cover the right wing of the 39-tap filter, with each new chunk.
            # Leave eight more samples on the left for the filter's left wing.
            def pcm(begin, end):
                return resample_poly(mono[begin*3:end*3], 1, 3, window=taps.astype("f8")).astype("f4")
            initial = pcm(0, 10100*16)
            chunks = np.stack([pcm(i-816, i)[8:] for i in range(10150*16, duration*16+1, 800)])
            check = np.zeros(duration*16, dtype="f4")
            check[:initial.size] = initial
            for j, chunk in enumerate(chunks):
                end = initial.size + (j+1)*800
                check[end-808:end] = chunk
                if j in (0, 1, 20, 100, len(chunks)-1):
                    assert np.array_equal(check[:end], pcm(0, end))
            save_file(dict(initial=initial, chunks=chunks, prompt=prompt), out / f"{key}.safetensors")
            continue
        for lookahead in (100, 150):
            cut = 10050+lookahead
            samples = resample_poly(mono[:cut*48], 1, 3, window=taps.astype("f8"))
            assert len(samples) == cut*16
            pcm = np.zeros(480000, dtype="f4")
            pcm[:len(samples)] = samples
            save_file({"pcm": pcm, "prompt": prompt}, out / f"prefix-{key}-{lookahead}.safetensors")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rolling", action="store_true", help="prepare causal 50 ms updates for M8.2")
    main(parser.parse_args().rolling)
