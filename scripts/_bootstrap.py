"""Make `src/` importable when scripts are run directly (python scripts/<name>.py)."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8', errors='replace')
