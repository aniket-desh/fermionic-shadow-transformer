"""Re-export of the shared ``LabelSmoothing`` loss.

Canonical definition lives in ``src.models.transformer_core.loss`` (single
source of truth). Re-exported here so existing import paths keep working.
"""

from src.models.transformer_core.loss import LabelSmoothing  # noqa: F401
