"""Optional ConPTY test. Run on Windows with pywinpty and pyte, using a local replay."""
import queue
from pathlib import Path
import sys
import tempfile
import threading
import time

import pyte
from winpty import PtyProcess


def main():
    exe, model, replay = (str(Path(f).resolve(strict=True)) for f in sys.argv[1:])
    with tempfile.TemporaryDirectory(dir="build") as work:
        proc = PtyProcess.spawn([exe, "live", "--interactive", "--model", model, "--replay", replay,
                                 "--duration", "5"], dimensions=(28, 96), cwd=str(Path(work).resolve()))
        messages = queue.Queue()
        screen = pyte.Screen(96, 28)
        stream = pyte.Stream(screen)

        def read():
            try:
                while data := proc.read(65536):
                    messages.put(data)
            except (EOFError, OSError):
                pass
            finally:
                messages.put(None)

        threading.Thread(target=read, daemon=True).start()

        def wait_for(*phrases):
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                try:
                    data = messages.get(timeout=0.25)
                except queue.Empty:
                    continue
                if data is None:
                    raise RuntimeError(f"early exit waiting for {phrases}")
                stream.feed(data)
                if all(p in "\n".join(screen.display) for p in phrases):
                    return
            raise RuntimeError(f"timed out waiting for {phrases}")

        try:
            wait_for("Warming up")
            wait_for("READY", "Start a new take")
            proc.write(" ")
            wait_for("REC", "00:02.", "TRANSCRIPT")
            proc.write(" ")
            wait_for("REVIEW", "Save MIDI", "Unsaved")
            assert not list(Path(work).iterdir())
            proc.write("w")
            wait_for("Saved  orpheus-", ".wav")
            wav, = Path(work).glob("*.wav")
            assert wav.read_bytes()[:4] == b"RIFF"
            proc.write("s")
            wait_for("Saved  orpheus-", ".mid")
            mid, = Path(work).glob("*.mid")
            assert mid.read_bytes()[:4] == b"MThd"
            original = mid.read_bytes(), wav.read_bytes()
            proc.write("s")
            wait_for("Already saved")
            proc.write(" ")
            wait_for("TAKE 02", "REC", "00:01.")
            proc.write(" ")
            wait_for("REVIEW", "Unsaved")
            proc.write(" ")
            wait_for("TAKE 03", "REC")
            wait_for("REVIEW", "00:05.00", "Unsaved")
            proc.write("q")
            deadline = time.monotonic() + 10
            while proc.isalive() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not proc.isalive()
            assert original == (mid.read_bytes(), wav.read_bytes())
            assert len(list(Path(work).iterdir())) == 2
            print("Interactive replay, review, MIDI and WAV saves, restart and quit passed.")
        finally:
            proc.close(force=True)


if __name__ == "__main__":
    main()
