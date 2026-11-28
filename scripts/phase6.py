"""Phase-6 experiment CLI: the Phase-4 engine pointed at the isolated `phase6/` directory.

Same commands as scripts/phase4.py (build, run, aggregate, compare, leaderboard); configs in phase6/configs,
runs in phase6/runs, data cache in phase6/data. MIT-BIH development patients only; INCART and the MIT-BIH test
partition are never read.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase6')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase4  # noqa: E402  (imports the engine after ECG_EXP_ROOT is set)

if __name__ == '__main__':
    phase4.main()
