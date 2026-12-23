"""Generate prefix predictions independently of the MIDI labels."""
import hashlib
import json
import wave
from unittest.mock import patch

import torch
import torchaudio

from fetch2 import OUT, IDS, START, END, BIN, DELAYS
from file1 import Runner, tr, digest

def decode(runner, pcm, prompt, end, cap):
    update = tr.update_seq_end_idxs_
    trace = []

    def bounded(**kw):
        tok = kw["next_tok_ids"].item()
        trace.append(tok)
        if tok >= 418 + end // 10:
            kw["eos_idxs"].fill_(kw["idx"] - 2)
        elif len(trace) >= cap and tok != 1:
            kw["eos_idxs"].fill_(kw["idx"] - 1)
        else:
            update(**kw)

    with patch.object(tr, "update_seq_end_idxs_", bounded):
        seq = runner.process(((pcm, prompt), 0))
    stop = "eos" if trace[-1] == 1 else "boundary" if trace[-1] >= 418 + end//10 else "limit"
    return seq, dict(steps=len(trace), stop=stop)


def notes(seq):
    return [(t[1], p[1], v[1]) for p, t, v in zip(seq, seq[1:], seq[2:])
            if (p[0], t[0], v[0]) == ("on", "onset", "vel") and START <= t[1] < END]


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tr.tqdm = lambda it, **kwargs: it
    runner = Runner()
    tr.decode_token = torch.compile(tr.decode_token, mode="reduce-overhead", fullgraph=True)
    cuts = sorted({t + delay for t in range(START + BIN, END + 1, BIN) for delay in DELAYS})
    for i in IDS:
        path = OUT / f"{i}.wav"
        with wave.open(str(path)) as f:
            sr = f.getframerate()
            raw = torch.frombuffer(bytearray(f.readframes(sr*30)), dtype=torch.int16).view(-1, 2)

        def audio(ms):
            mono = raw[:sr*ms//1000].float().mean(1) / 32768
            pcm = torchaudio.functional.resample(mono, sr, 16000)
            return torch.nn.functional.pad(pcm, (0, 480000-len(pcm)))

        bos = [runner.tokenizer.bos_tok]
        prompt, history = decode(runner, audio(START), bos, START, 1600)
        assert history["stop"] != "limit"
        if prompt[-1] == runner.tokenizer.eos_tok:
            prompt.pop()
        full = audio(30000)
        stock = runner.process(((full, bos), 0))
        report = dict(history=history, prompt_len=len(prompt), prompt_hash=digest(prompt),
                      wav_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                      stock=notes(stock), runs={})
        for cut in [30000, *cuts]:
            seq, meta = decode(runner, audio(cut), prompt, min(cut, END), 800)
            report["runs"][cut] = dict(**meta, notes=notes(seq[len(prompt):]))
            (OUT/f"{i}-runs.json").write_text(json.dumps(report))
            print(i, cut, meta, flush=True)


if __name__ == "__main__":
    main()
