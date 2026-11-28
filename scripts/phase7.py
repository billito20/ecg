"""Phase-7 experiment CLI: the unchanged Phase-4 engine pointed at the isolated `phase7/` root.

Same commands as scripts/phase4.py (build, run, aggregate). Configs in phase7/configs, runs in phase7/runs, data cache
in phase7/data. MIT-BIH development patients only; INCART and the MIT-BIH test partition are never read.
The only Phase-7 engine option is data.channel (src/ecgml/p7.py), active only in configs that declare it.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase7')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase4  # noqa: E402  (imports the engine after ECG_EXP_ROOT is set)
from ecgml import p7  # noqa: E402

p7.install()

if __name__ == '__main__':
    phase4.main()
