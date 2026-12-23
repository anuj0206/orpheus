"""Single-window greedy reference for piano-medium-double-1.0."""
import argparse
import json
import sys
import wave
import time
from pathlib import Path

import torch
import torchaudio as audio
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "upstream"))
from amt.model import AmtEncoderDecoder, ModelConfig


def frontend():
    return [
        torch.nn.Sequential(
            audio.transforms.Spectrogram(n_fft=n, hop_length=160),
            audio.transforms.MelScale(bins, 16000, 30, high, n // 2 + 1),
        ).cuda()
        for n, bins, high in [(2048, 384, 8000), (800, 128, 4000)]
    ]


def features(bank, wav):
    mel = torch.cat([branch(wav)[..., :-1] for branch in bank], dim=1)
    log = mel.clamp_min(1e-10).log10()
    return (torch.maximum(log, log.amax((1, 2), keepdim=True) - 8) + 4) / 4


def window(signal, cutoff):
    # Start the recording at window time 10 s. Never expose future samples.
    x = signal.new_zeros(1, 480000)
    part = signal[:min(cutoff * 16, 320000)]
    x[0, 160000:160000 + part.numel()] = part
    return x


def onsets(ids):
    # v1 vocabulary: five specials, prev, on, off, pedals, velocity, time.
    return [[(t - 418) * 10 - 10000, p - 133, (v - 392) * 5]
            for p, t, v in zip(ids, ids[1:], ids[2:])
            if 133 <= p < 261 and 418 <= t <= 3418 and 392 <= v < 418]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", nargs="?", default="upstream/tests/test_data/maestro.wav")
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[500, 1000, 2000, 4000])
    args = parser.parse_args()
    with wave.open(args.wav) as f:
        sr = f.getframerate()
        print(f.getparams(), file=sys.stderr)
        if f.getsampwidth() != 2:
            parser.error("Expected 16-bit PCM WAV")
        data = bytearray(f.readframes(sr * 20))
        wav = torch.frombuffer(data, dtype=torch.int16).float().view(-1, f.getnchannels()).mean(1) / 32768

    if not all(0 < ms <= 20000 and ms * sr <= 1000 * wav.numel() for ms in args.cutoffs):
        parser.error("Cutoffs must be within the recording and first 20000 ms")
    config = json.loads(Path("upstream/config/models/medium-double.json").read_text())
    model = AmtEncoderDecoder(ModelConfig(**config, n_vocab=3419))
    model.load_state_dict({k.removeprefix("_orig_mod."): v
                           for k, v in load_file("piano.safetensors").items()})
    model.eval().cuda()
    bank = frontend()
    for ms in args.cutoffs:
        signal = audio.functional.resample(wav[:ms * sr // 1000], sr, 16000).cuda()
        x = window(signal, ms)
        torch.cuda.synchronize()
        start = time.perf_counter()
        encoded = model.embed_audio(features(bank, x))
        ids = [0]
        for _ in range(512):
            logits = model.logits(torch.tensor([ids], device="cuda"), encoded)
            ids.append(logits[0, -1].argmax().item())
            if ids[-1] == 1 or (ids[-1] >= 418 and (ids[-1] - 418) * 10 >= 10000 + ms):
                break
        print(json.dumps(dict(cutoff_ms=ms, compute_ms=round(1000*(time.perf_counter()-start), 1),
                              stop="eos" if ids[-1] == 1 else ("boundary" if ids[-1] >= 418 and (ids[-1]-418)*10 >= 10000+ms else "limit"), tokens=len(ids)-1, notes=[n for n in onsets(ids) if 0 <= n[0] < ms],
                              first_ids=ids[:10])), flush=True)


if __name__ == "__main__":
    main()



