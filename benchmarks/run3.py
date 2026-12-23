"""Batched prefix sweep. Inference never reads MIDI."""
import hashlib
import json
import logging
import wave
from unittest.mock import patch

import torch
import torchaudio

from fetch3 import OUT, IDS, START, END, DELAYS
from file1 import Runner, tr, digest

BATCH = 12
CUTS = list(range(START + 50, END + max(DELAYS) + 1, 50))


def load(i):
    with wave.open(str(OUT/f"{i}.wav")) as f:
        assert (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (48000, 2, 2)
        data = torch.frombuffer(bytearray(f.readframes(48000*30)), dtype=torch.int16)
        return data.view(-1, 2).float().mean(1) / 32768


def audio(raw, ms):
    x = torchaudio.functional.resample(raw[:48*ms], 48000, 16000)
    return torch.nn.functional.pad(x, (0, 480000-len(x)))


def batch(runner, inputs, prompt, cuts):
    assert len(inputs) == len(cuts) == BATCH
    tasks = [((x, prompt.copy()), i) for i, x in enumerate(inputs)]
    limits = torch.tensor([418 + min(c, END)//10 for c in cuts], device="cuda")
    original = tr.update_seq_end_idxs_
    trace = []

    def stop(**kw):
        token = kw["next_tok_ids"]
        trace.append(token)
        # Apply upstream's boundary removal to an earlier per-example cutoff.
        kw["next_tok_ids"] = torch.where(token >= limits, 2418, token)
        original(**kw)

    with patch.object(tr, "update_seq_end_idxs_", stop):
        seqs = tr.process_segments(tasks, runner.model, runner.audio, runner.tokenizer,
                                   logging.getLogger("aria"))
    for seq, ids, limit in zip(seqs, torch.stack(trace, 1).tolist(), limits.tolist()):
        reason = "limit"
        for step, tok in enumerate(ids, 1):
            if tok == 1 or tok >= limit:
                reason = "eos" if tok == 1 else "boundary"
                break
        yield seq, dict(steps=step, stop=reason)


def events(seq):
    result = dict(on=[], off=[], pedal=[])
    for j, (event, time) in enumerate(zip(seq, seq[1:])):
        if event[0] not in result or time[0] != "onset" or not START <= time[1] < END:
            continue
        if event[0] == "on" and (j+2 >= len(seq) or seq[j+2][0] != "vel"):
            continue
        result[event[0]].append((time[1], event[1], seq[j+2][1] if event[0]=="on" else 0))
    return result


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tr.tqdm = lambda it, **kwargs: it
    runner = Runner()
    runner.model.decoder.setup_cache(BATCH, dtype=torch.bfloat16)
    runner.model.cuda()
    tr.decode_token = torch.compile(tr.decode_token, mode="reduce-overhead", fullgraph=True)
    bos = [runner.tokenizer.bos_tok]
    raw = {i: load(i) for i in IDS}
    controls = OUT/"controls.json"
    if not controls.exists():
        rows = {}
        for ms in [START, 30000]:
            results = batch(runner, [audio(raw[i], ms) for i in IDS], bos, [ms]*BATCH)
            for i, (seq, meta) in zip(IDS, results):
                print(i, ms, meta, flush=True)
                if ms == START:
                    assert meta["stop"] != "limit"
                    if seq[-1] == runner.tokenizer.eos_tok:
                        seq.pop()
                    rows[i] = dict(history=meta, prompt=runner.tokenizer.encode(seq),
                                   wav_hash=hashlib.sha256((OUT/f"{i}.wav").read_bytes()).hexdigest())
                else:
                    rows[i]["stock"] = dict(**meta, **events(seq))
        save(controls, rows)
    rows = json.loads(controls.read_text())
    for i in IDS:
        info = rows[str(i)]
        assert info["wav_hash"] == hashlib.sha256((OUT/f"{i}.wav").read_bytes()).hexdigest()
        prompt = runner.tokenizer.decode(info["prompt"])
        path = OUT/f"{i}-runs.json"
        data = json.loads(path.read_text()) if path.exists() else dict(prompt=digest(prompt), runs={})
        assert data["prompt"] == digest(prompt)
        runs = data["runs"]
        # Include full audio in the last batch alongside copies for a consistency check.
        for j in range(0, len(CUTS)+1, BATCH):
            cuts = CUTS[j:j+BATCH] or [30000]*BATCH
            if all(str(c) in runs for c in cuts):
                continue
            inputs = [audio(raw[i], c) for c in cuts]
            for cut, (seq, meta) in zip(cuts, batch(runner, inputs, prompt, cuts)):
                result = dict(**meta, **events(seq[len(prompt):]))
                if str(cut) in runs:
                    assert result == runs[str(cut)]
                runs[str(cut)] = result
            save(path, data)
            print(i, cuts[-1], meta, torch.cuda.max_memory_allocated()//2**20, flush=True)


if __name__ == "__main__":
    main()
