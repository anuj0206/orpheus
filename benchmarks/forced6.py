"""Replay identical positions with no token policy, reusing Experiment 4's timing loop."""
import json
from unittest.mock import patch

import replay4
from packed6 import OUT, variant
from run6 import MODES


def main():
    results = {}
    with patch.object(replay4, "OUT", OUT), patch.object(replay4, "MODES", ["forced"]):
        for mode in MODES:
            runner, _ = variant(mode)
            with patch.object(replay4, "Runner", return_value=runner):
                replay4.run("long-1",4096)
            results[mode] = json.loads((OUT/"long-1-replay.json").read_text())
            del runner
    (OUT/"forced.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
