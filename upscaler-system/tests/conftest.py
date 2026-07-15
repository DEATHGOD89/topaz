"""
Pytest configuration.

Adds the project root to sys.path so `import core`, `import utils` work
without needing `pip install -e .`.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
