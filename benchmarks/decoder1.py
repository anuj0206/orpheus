"""Trace the original probe's failure. Instrumented timings are not speed benchmarks."""
import argparse
import json
import time
import wave
from collections import Counter
from pathlib import Path

import torch
import torchaudio
from safetensors.torch import load_file

import probe  # also puts the pinned upstream checkout on sys.path
from amt.inference import model as inference
from amt.inference import transcribe as tr


def step(model, ids, encoded):
    pos = len(ids) - 1
    last = torch.tensor([[ids[-1]]], device="cuda")
    if not pos:
        return tr.prefill(model, last, encoded, torch.arange(1, device="cuda"),
                          torch.arange(encoded.shape[1], device="cuda"))[0]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return tr.decode_token(model, last, encoded,
                               torch.tensor([pos], dtype=torch.int, device="cuda"),
                               torch.empty(0, dtype=torch.int, device="cuda"))[0]


def trace(model, encoded, boundary, policy, *, reference=None):
    """When forcing, select the token from the full-prefix model for both paths."""
    ids, errors, margins = [0], [], []
    first_diff = None
    stop = "limit"
    start = time.perf_counter()
    for i in range(1, 513):
        logits = step(model, ids, encoded)
        if reference is not None:
            full = reference.logits(torch.tensor([ids], device="cuda"), encoded)[:, -1]
            errors.append((full - logits).abs().amax())
            pair = full.topk(2).values[0]
            margins.append(pair[0] - pair[1])
            cached_id, full_id = logits.argmax().item(), full.argmax().item()
            if cached_id != full_id and first_diff is None:
                first_diff = dict(step=i, cached=cached_id, full=full_id,
                                  full_margin=margins[-1].item())
            logits = full
        if policy in ("pedal", "upstream"):
            logits[:, 389] *= 1.05
        chosen = logits.argmax(dim=-1)
        if policy == "upstream":
            chosen = tr.recalculate_tok_ids(logits, chosen)
        token = chosen.item()
        ids.append(token)
        if token == 1:
            stop = "eos"
            break
        if token >= 418 + boundary // 10:
            stop = "boundary"
            break
        if time.perf_counter() - start > 90:
            stop = "timeout"
            break
    stamps = [t for t in ids if t >= 418]
    grams = Counter(zip(ids, ids[1:], ids[2:], ids[3:]))
    report = dict(stop=stop, tokens=len(ids)-1, ids=ids,
                  elapsed_s=round(time.perf_counter()-start, 4),
                  pedal_tokens=ids.count(389) + ids.count(390),
                  regressions=sum(b < a for a, b in zip(stamps, stamps[1:])),
                  common_4gram=grams.most_common(1))
    if errors:
        report.update(max_abs_logit_error=torch.stack(errors).max().item(),
                      min_full_margin=torch.stack(margins).min().item(),
                      first_argmax_diff=first_diff)
    return report


def reconcile(row, intervals, tokenizer):
    # Upstream discards the boundary timestamp and its opening event token.
    ids = row["ids"][:-2] if row["stop"] == "boundary" else row["ids"]
    seq = tokenizer.decode(ids)
    adjusted = tr._process_silent_intervals(seq, intervals, tokenizer)
    applied = len(adjusted) < len(seq) - 15
    row.update(removed_candidate=len(seq)-len(adjusted), silence_applied=applied,
               final_ids=tokenizer.encode(adjusted) if applied else ids)


def add(rows, label, row, previous=None):
    if previous:
        a, b = rows[previous]["ids"], row["ids"]
        diff = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), None)
        if diff is None and len(a) != len(b):
            diff = min(len(a), len(b))
        row.update(compared_to=previous, first_sequence_diff=diff)
    rows[label] = row
    print(label, row["stop"], row["tokens"], row.get("first_argmax_diff"), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmarks/decoder1.json"))
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[1150, 1200, 1300, 2000])
    args = parser.parse_args()
    torch.manual_seed(0)
    original = {r["cutoff_ms"]: r for r in map(
        json.loads, Path("benchmarks/sweep.jsonl").read_text().splitlines())}
    with wave.open("upstream/tests/test_data/maestro.wav") as f:
        rate = f.getframerate()
        data = bytearray(f.readframes(rate * 20))
        wav = torch.frombuffer(data, dtype=torch.int16).float().view(-1, f.getnchannels()).mean(1) / 32768
    dims = json.loads(Path("upstream/config/models/medium-double.json").read_text())
    state = {k.removeprefix("_orig_mod."): v for k, v in load_file("piano.safetensors").items()}
    reference = probe.AmtEncoderDecoder(probe.ModelConfig(**dims, n_vocab=3419))
    cached = inference.AmtEncoderDecoder(inference.ModelConfig(**dims, n_vocab=3419))
    for model in (reference, cached):
        model.load_state_dict(state)
        model.eval().cuda()
    del state
    bank = probe.frontend()
    audio = tr.AudioTransform().cuda()
    tokenizer = tr.AmtTokenizer()
    results = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   safety_limit=512, timeout_s=90, cases={})
    for ms in args.cutoffs:
        print(ms, flush=True)
        part = torchaudio.functional.resample(wav[:ms * rate // 1000], rate, 16000).cuda()
        x = probe.window(part, ms)
        intervals = tr._get_silent_intervals(x[0].cpu())
        rows = {}
        case = results["cases"][ms] = dict(intervals=intervals, traces=rows)
        mel = probe.features(bank, x)
        enc = reference.embed_audio(mel)
        official_mel = audio.log_mel(x)
        case.update(mel_max_abs=(mel - official_mel).abs().max().item(),
                    encoder_max_abs=(enc - cached.encoder(official_mel)).abs().max().item())
        cached.decoder.setup_cache(1, dtype=torch.float32)
        cached.cuda()
        boundary = 10000 + ms
        add(rows, "forced_fp32", trace(cached, enc, boundary, "raw", reference=reference))
        if ms in original:
            forced = rows["forced_fp32"]
            observed = dict(stop=forced["stop"], tokens=forced["tokens"],
                            first_ids=forced["ids"][:10],
                            notes=[n for n in probe.onsets(forced["ids"]) if 0 <= n[0] < ms])
            case["sweep_mismatches"] = [k for k, v in observed.items() if original[ms][k] != v]
        add(rows, "cached_fp32", trace(cached, enc, boundary, "raw"), "forced_fp32")
        add(rows, "pedal_fp32", trace(cached, enc, boundary, "pedal"), "cached_fp32")
        add(rows, "policy_fp32", trace(cached, enc, boundary, "upstream"), "pedal_fp32")
        add(rows, "stop_fp32", trace(cached, enc, 20000, "upstream"), "policy_fp32")
        reconcile(rows["stop_fp32"], intervals, tokenizer)
        cached.decoder.setup_cache(1, dtype=torch.bfloat16)
        cached.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = cached.encoder(audio.log_mel(x))
            add(rows, "bf16", trace(cached, enc, 20000, "upstream"), "stop_fp32")
            reconcile(rows["bf16"], intervals, tokenizer)
            start = torch.zeros_like(x)
            start[:, :ms*16] = part[:ms*16]
            case["start_intervals"] = tr._get_silent_intervals(start[0].cpu())
            enc = cached.encoder(audio.log_mel(start))
            add(rows, "start_bf16", trace(cached, enc, 20000, "upstream"), "bf16")
            reconcile(rows["start_bf16"], case["start_intervals"], tokenizer)
        args.output.write_text(json.dumps(results, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
