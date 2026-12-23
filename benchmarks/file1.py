"""Batch-one Aria-AMT reference with preloaded mono PCM."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import wave

import numpy as np
import torch
import torchaudio
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream"))
from amt import data
from amt.config import load_model_config
from amt.inference import transcribe as tr
from amt.inference.model import ModelConfig


def inputs():
    with wave.open(str(ROOT / "upstream/tests/test_data/maestro.wav")) as f:
        assert f.getsampwidth() == 2
        sr = f.getframerate()
        stereo = torch.frombuffer(bytearray(f.readframes(45 * sr)), dtype=torch.int16)
        mono = stereo.view(-1, f.getnchannels()).float().mean(1) / 32768
    return {"silence": torch.zeros(16000 * 6),
            "short": torchaudio.functional.resample(mono[:4 * sr], sr, 16000),
            "long": torchaudio.functional.resample(mono, sr, 16000)}


class PCMReader:
    """Minimal 16 kHz input for upstream get_wav_segments (no FFmpeg DLLs)."""
    def __init__(self, pcm):
        self.pcm = pcm
        self.io = SimpleNamespace(StreamReader=lambda path: self)
        self.functional = torchaudio.functional

    def info(self, path):
        return SimpleNamespace(num_frames=len(self.pcm), sample_rate=16000)

    def load(self, path):
        return self.pcm[None], 16000

    def add_basic_audio_stream(self, frames_per_chunk, stream_index, sample_rate):
        assert stream_index == 0 and sample_rate == 16000
        self.size = frames_per_chunk

    def stream(self):
        for chunk in self.pcm.split(self.size):
            yield (chunk[:, None],)


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


class Runner:
    def __init__(self):
        self.tokenizer = tr.AmtTokenizer()
        cfg = ModelConfig(**load_model_config("medium-double"), n_vocab=self.tokenizer.vocab_size)
        self.model = tr.AmtEncoderDecoder(cfg)
        self.model.load_state_dict({k.removeprefix("_orig_mod."): v
                                    for k, v in load_file(ROOT / "piano.safetensors").items()})
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float
        self.model.decoder.setup_cache(batch_size=1, dtype=dtype)
        self.model.cuda().eval()
        self.audio = tr.AudioTransform().cuda()
        self.results = {}

    def process(self, task):
        # A real process queue copies the list. trunc_seq pads its argument in place.
        (pcm, prompt), pid = task
        return tr.process_segments([((pcm, prompt.copy()), pid)], self.model, self.audio, self.tokenizer,
                                   logging.getLogger("aria"))[0]

    def capture(self, task):
        # Fixture-only tracing. Warm timing runs use the unwrapped model.
        (pcm, prompt), _ = task
        tensors = {"pcm": pcm}
        selected = []
        events = {}

        def trace(name, fn):
            def call(*args, **kwargs):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                out = fn(*args, **kwargs)
                end.record()
                events[name] = (begin, end)
                # Upstream alters pedal-off logits in place after prefill.
                tensors[name] = out[0].clone() if name == "first_logits" else out
                return out
            return call

        update = tr.update_seq_end_idxs_

        def record(**kwargs):
            selected.append(kwargs["next_tok_ids"])
            return update(**kwargs)

        with patch.object(self.audio, "log_mel", trace("mel", self.audio.log_mel)), \
             patch.object(self.model.encoder, "forward", trace("encoder", self.model.encoder.forward)), \
             patch.object(tr, "prefill", trace("first_logits", tr.prefill)), \
             patch.object(tr, "update_seq_end_idxs_", record):
            seq = self.process(task)
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        ids = torch.cat(selected).tolist()
        stages = {key: a.elapsed_time(b) for key, (a, b) in events.items()}
        stages["prefill_ms"] = stages.pop("first_logits")
        stages["decode_and_policy_ms"] = events["first_logits"][1].elapsed_time(end)
        stages["mel_ms"] = stages.pop("mel")
        stages["encoder_ms"] = stages.pop("encoder")
        self.fixtures.append(({k: v.cpu().contiguous() for k, v in tensors.items()},
                              dict(prompt=prompt, selected_ids=ids, raw=seq)))
        self.windows.append(dict(prompt=len(prompt), steps=len(ids),
                                 stop="eos" if ids[-1] == 1 else "boundary" if ids[-1] >= 2418 else "limit",
                                 **stages))
        return seq

    def put(self, task):
        # Synchronously answer the worker's queue request instead of launching POSIX processes.
        _, pid = task
        start = perf_counter()
        if self.tracing:
            seq = self.capture(task)
        else:
            seq = self.process(task)
            self.windows.append(dict(process_ms=1000 * (perf_counter() - start),
                                     prompt=len(task[0][1]), returned=len(seq)))
        self.results[pid] = seq

    def run(self, name, pcm, out, trace=False):
        self.tracing, self.windows, self.fixtures = trace, [], []
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        # Existing file path satisfies upstream's isfile guard. PCMReader supplies all bytes.
        with patch.object(data, "torchaudio", PCMReader(pcm)):
            start = perf_counter()
            seq = tr.transcribe_file(str(ROOT / "upstream/tests/test_data/maestro.wav"),
                                     self, self.results, 0, self.tokenizer)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
        assert len(self.windows) == (4 if name == "long" else 1)
        result = dict(seconds=elapsed, speed_x=len(pcm) / 16000 / elapsed,
                      allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                      notes=sum(t[0] == "on" for t in seq), tokens=len(seq),
                      sha256=digest(seq), windows=self.windows)
        if trace:
            for i, (tensors, meta) in enumerate(self.fixtures):
                save_file(tensors, str(out / f"{name}-{i}.safetensors"))
                meta["start_sample"] = i * 160000
                meta["end_sample"] = min(len(pcm), i * 160000 + 480000)
                (out / f"{name}-{i}.json").write_text(json.dumps(meta))
            (out / f"{name}-reconciled.json").write_text(json.dumps(seq))
        return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compile", action="store_true", help="Use Aria's -compile decoder settings")
    parser.add_argument("--out", type=Path, default=ROOT / "build/file1")
    args = parser.parse_args()
    # Torch 2.5 cuDNN has no execution plan for this masked prefill on the 4050.
    torch.backends.cuda.enable_cudnn_sdp(False)
    args.out.mkdir(parents=True, exist_ok=True)
    tr.tqdm = lambda it, **kwargs: it
    clips = inputs()
    start = perf_counter()
    runner = Runner()
    if args.compile:
        tr.decode_token = torch.compile(tr.decode_token, mode="reduce-overhead", fullgraph=True)
    torch.cuda.synchronize()
    report = dict(setup_seconds=perf_counter() - start, torch=torch.__version__,
                  compiled=args.compile, platform=sys.platform, python=sys.version,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  bf16=torch.cuda.is_bf16_supported(), seed=42, clips={})
    for name in ("short", "long", "silence"):
        pcm = clips[name]
        item = report["clips"][name] = dict(audio_s=len(pcm) / 16000,
                     pcm_sha256=hashlib.sha256(pcm.numpy().tobytes()).hexdigest(), warm=[])
        for i in (range(args.repeats + 2) if name != "silence" else [1]):
            key = "first" if i == 0 else "profile" if i == 1 else "warm"
            row = runner.run(name, pcm, args.out, trace=i == 1)
            if key == "warm":
                item[key].append(row)
                item["median_seconds"] = median(x["seconds"] for x in item[key])
                item["median_speed_x"] = item["audio_s"] / item["median_seconds"]
            else:
                item[key] = row
            print(name, key, round(row["seconds"], 3), row["notes"], row["sha256"][:10], flush=True)
            item["same_output"] = name != "silence" and all(r["sha256"] == item["first"]["sha256"]
                                      for r in [item.get("profile", row)] + item["warm"])
            (args.out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
