"""Re-export of shared transformer building blocks.

Canonical definitions live in ``src.models.transformer_core.modules`` (single
source of truth, shared with ``gctransformer`` and the regression FiLM
transformer). This module re-exports them so existing
``from src.models.transformer.modules import ...`` paths keep working.
"""

from src.models.transformer_core.modules import (  # noqa: F401
    LayerNorm,
    SublayerConnection,
    attention,
    MultiHeadAttention,
    PositionwiseFeedForward,
    Embeddings,
    PositionalEncoding,
    PositionalEncoding2D,
)
