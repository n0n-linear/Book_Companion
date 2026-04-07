#!/usr/bin/env python3
"""Launch Book Companion via Streamlit using the active Python interpreter.

Using ``python -m streamlit`` avoids PATH issues where the ``streamlit``
executable is not discoverable even though the package is installed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app_v4_29_gatsby.py"


def main() -> int:
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(APP)], cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
