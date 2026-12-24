"""Exercise the native CLI with local recordings. All test exports are temporary."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/native"))
from m7_score import verify_midi

CLI = Path("build/native/release/orpheus.exe").resolve()


def check(path, *options):
    mid = path.with_suffix(".mid")
    report = path.with_suffix(".json")
    args = [CLI, "transcribe", path, "--json", report, "--quiet", *options]
    subprocess.run(args, check=True)
    data = json.loads(report.read_text())
    assert data["complete"] and not data["gaps"] and data["midi_written"]
    kinds = ["note_on", "note_end", "pedal_up", "pedal_down"]
    events = [(kinds.index(e["kind"]), e["sample"], e.get("pitch", -1), e.get("velocity", 0),
               e.get("note_id", 0), e["reason"]) for e in data["events"]]
    verify_midi(mid, events, data["samples"])
    original = mid.read_bytes()
    assert subprocess.run(args, capture_output=True).returncode == 1 and original == mid.read_bytes()
    return data


def main():
    audio, rate = sf.read("build/experiment3/534.wav", dtype="float32")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference = None
        for ext in ("wav", "flac", "mp3"):
            path = root / f"sample {ext} é.{ext}"
            sf.write(path, audio[:25*rate], rate)
            data = check(path)
            assert data["samples"] == 25*16000 and data["calls"] == 2
            assert any(e["kind"] == "note_on" and e["sample"] >= 20*16000 for e in data["events"])
            if ext == "wav":
                reference = data["events"]
            elif ext == "flac":
                assert data["events"] == reference
        quiet = root / "quiet.wav"
        sf.write(quiet, audio[:32000, 0]*0, 16000)
        data = check(quiet)
        assert data["calls"] == 0 and data["skipped"] == 1 and not data["events"]
        long_file = root / "long.wav"
        sf.write(long_file, np.pad(audio, ((10*rate, 42*rate), (0, 0))), rate)
        data = check(long_file)
        assert data["samples"] == 82*16000 and data["skipped"] > 0
        assert not any(e["kind"] == "note_on" and e["sample"] >= 40*16000 for e in data["events"])
        broken = root / "broken.wav"
        broken.write_bytes(b"invalid")
        assert subprocess.run([CLI, "transcribe", broken], capture_output=True).returncode == 1
        assert not broken.with_suffix(".mid").exists()


if __name__ == "__main__":
    main()
