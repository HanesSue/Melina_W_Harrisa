"""库与缓存的位置。环境变量 INKWASH_LIBRARY 可指向别处的实例库。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(os.environ.get("INKWASH_LIBRARY", ROOT / "library"))
CACHE = Path(os.environ.get("INKWASH_CACHE", Path.home() / ".cache" / "inkwash"))
