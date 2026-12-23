import random
import unittest

from score2 import match, score, stitch


def exhaustive(a, b):
    if not a:
        return 0, 0
    best = exhaustive(a[1:], b)
    for i, n in enumerate(b):
        dt = abs(a[0][0]-n[0])
        if dt <= 50 and a[0][1] == n[1]:
            count, neg_error = exhaustive(a[1:], b[:i]+b[i+1:])
            best = max(best, (count+1, neg_error-dt))
    return best


class Scoring(unittest.TestCase):
    def test_against_exhaustive(self):
        rng = random.Random(42)
        for _ in range(300):
            def notes():
                return [(rng.randrange(160), rng.choice([60, 61]), 80)
                        for _ in range(rng.randrange(6))]
            a, b = notes(), notes()
            pairs = match(a, b)
            self.assertEqual((len(pairs), -sum(abs(x[0]-y[0]) for x,y in pairs)),
                             exhaustive(a, b))

    def test_boundary_and_duplicate(self):
        runs = {"350": dict(notes=[(250, 60, 40)], stop="boundary"),
                "600": dict(notes=[(249, 60, 40), (250, 60, 40), (251, 60, 40)], stop="limit")}
        pred, failures = stitch(runs, 0, 500, 250, 100)
        self.assertEqual(failures, [500])
        result = score([(200, 60, 50)], pred)
        self.assertEqual((result["tp"], result["fp"], result["onset_mae_ms"]), (1, 1, 50))
        self.assertEqual(score([(199, 60, 50)], pred)["fn"], 1)


if __name__ == "__main__":
    unittest.main()
