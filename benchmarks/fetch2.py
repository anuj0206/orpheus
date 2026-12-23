"""Fetch two validation prefixes without downloading the 108 GB MAESTRO archive."""
import csv
import io
import json
import struct
import urllib.request
import wave
import zipfile
import zlib
from pathlib import Path

ROOT = "maestro-v3.0.0/"
BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0"
OUT = Path("build/pilot2")
IDS = (476, 566)
START, END, BIN = 10000, 15000, 250
DELAYS = [0, 50, 100, 250, 500, 1000, 2000]


def span(start, end):
    req = urllib.request.Request(BASE + ".zip", headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        if r.status != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
            raise RuntimeError("Archive server did not honor range request")
        block = r.read()
        assert len(block) == end - start + 1
        return block


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    midi = Path("build/maestro-midi.zip")
    if not midi.exists():
        urllib.request.urlretrieve(BASE + "-midi.zip", midi)
    with urllib.request.urlopen(urllib.request.Request(BASE + ".zip", method="HEAD")) as r:
        size = int(r.headers["Content-Length"])
    offset = size - 2**20
    class Tail(io.BytesIO):
        def tell(self):
            return super().tell() + offset

        def seek(self, at, whence=0):
            return super().seek(at - offset if whence == 0 else at, whence) + offset

    with zipfile.ZipFile(midi) as labels, zipfile.ZipFile(Tail(span(offset, size-1))) as audio:
        rows = list(csv.DictReader(io.StringIO(labels.read(ROOT+"maestro-v3.0.0.csv").decode())))
        for i in IDS:
            row = rows[i]
            assert row["split"] == "validation"
            name = ROOT + row["audio_filename"]
            info = audio.getinfo(name)
            pos = info.header_offset
            block = span(pos, pos + 8*2**20 - 1)
            assert block[:4] == b"PK\x03\x04" and info.compress_type == zipfile.ZIP_DEFLATED
            n, extra = struct.unpack_from("<HH", block, 26)
            assert block[30:30+n].decode() == name
            raw = zlib.decompressobj(-15).decompress(block[30+n+extra:], 12*2**20)
            with wave.open(io.BytesIO(raw)) as src, wave.open(str(OUT/f"{i}.wav"), "wb") as dst:
                rate = src.getframerate()
                assert src.getsampwidth() == 2 and src.getnchannels() == 2
                frames = src.readframes(rate*30)
                assert len(frames) == rate*30*4
                dst.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                dst.writeframes(frames)
            (OUT/f"{i}.mid").write_bytes(labels.read(ROOT+row["midi_filename"]))
            (OUT/f"{i}.json").write_text(json.dumps(row))
            print(i, name, rate, flush=True)


if __name__ == "__main__":
    main()
