"""Re-export of the shared ``DecoderLayer``.

Canonical definition lives in ``src.models.transformer_core.layers`` (single
source of truth). Re-exported here so existing import paths keep working.
"""

from src.models.transformer_core.layers import DecoderLayer  # noqa: F401
