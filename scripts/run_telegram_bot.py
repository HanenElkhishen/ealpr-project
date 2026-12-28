"""Start the private EALPR Telegram bot as a separate local process."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ealpr.integrations.telegram_bot import main

if __name__ == "__main__":
    raise SystemExit(main())
