import tempfile
import unittest
from pathlib import Path

import mido

from score3 import START, END, DELAYS, midi_events, stitch, metrics, aggregate


class Lookahead(unittest.TestCase):
    def test_cutoff_and_boundary(self):
        # Encode the available audio length as the third field of each event.
        for width, shift in ((50, 0), (250, 0), (250, 100)):
            for delay in DELAYS:
                runs = {}
                for right in [*range(START+(shift or width), END, width), END]:
                    cut = right + delay
                    runs[str(cut)] = dict(on=[(t, 60, cut) for t in range(right-width, right+10, 10)],
                                          off=[], pedal=[], stop="boundary")
                pred, failed = stitch(runs, width, shift, delay)
                self.assertEqual(failed, 0)
                self.assertEqual([e[0] for e in pred["on"]], list(range(START, END, 10)))
                for t, _, cut in pred["on"]:
                    self.assertTrue(delay < cut-t <= delay+width)

    def test_sustain_and_zero_velocity(self):
        m = mido.MidiFile(ticks_per_beat=500)
        track = m.add_track()
        track.append(mido.Message("control_change", control=64, value=100, time=9900))
        track.append(mido.Message("note_on", note=65, velocity=80, time=200))
        track.append(mido.Message("note_on", note=65, velocity=0, time=200))
        track.append(mido.Message("control_change", control=64, value=0, time=300))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.mid"
            m.save(path)
            ref = midi_events(path)
        self.assertEqual(ref["on"], [(10100, 65, 80)])
        self.assertEqual(ref["key"], [(10300, 65, 0)])
        self.assertEqual(ref["off"], [(10600, 65, 0)])
        self.assertEqual(ref["pedal"], [(10600, 0, 0)])

    def test_pooled_counts(self):
        ref = dict(on=[(10100, 60, 80)], off=[], pedal=[], key=[])
        a = metrics(ref, ref, 0)
        b = metrics(ref, dict(ref, on=[]), 1)
        s = aggregate([dict(a, delta_stock_pp=0), dict(b, delta_stock_pp=-100)])
        self.assertAlmostEqual(s["on_f1"], 2/3)
        self.assertEqual(s["mean_piece_f1"], 0.5)
        self.assertEqual(s["within_5pp"], 1)
        self.assertEqual(s["capped_bins"], 1)


if __name__ == "__main__":
    unittest.main()
