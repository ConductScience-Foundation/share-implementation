"""SHARE scoring implementations.

The default historical engine remains in :mod:`scoring.rescore_unified`. The
SHARE 2.0 beta candidate path is explicitly available from
:mod:`scoring.share2_candidate`.
"""

from pathlib import Path


__version__ = (
    Path(__file__).resolve().parents[1] / "VERSION"
).read_text(encoding="utf-8").strip()
