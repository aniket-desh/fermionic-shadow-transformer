"""Re-export of the shared ``Decoder`` and ``Generator``.

Canonical definitions live in ``src.models.transformer_core.models`` (single
source of truth). Re-exported here so existing import paths keep working.
"""

from src.models.transformer_core.models import Decoder, Generator  # noqa: F401
