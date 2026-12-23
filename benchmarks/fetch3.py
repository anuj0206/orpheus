"""Use the same range reader as the pilot for twelve new validation recordings."""
from pathlib import Path
import fetch2

OUT = Path("build/experiment3")
# Three groups of four by attack count in seconds 10-20. No pilot works.
GROUPS = dict(sparse=[534, 616, 1216, 620], medium=[827, 939, 87, 1274],
              dense=[951, 793, 1159, 1161])
IDS = [i for group in GROUPS.values() for i in group]
START, END = 10000, 20000
DELAYS = [0, 50, 100, 150, 200, 250, 500, 1000, 2000]

if __name__ == "__main__":
    fetch2.IDS, fetch2.OUT = IDS, OUT
    fetch2.main()
