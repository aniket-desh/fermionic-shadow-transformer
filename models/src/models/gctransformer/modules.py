"""Re-export of shared transformer building blocks.

Canonical definitions live in ``src.models.transformer_core.modules`` (single
source of truth). Re-exported here so existing
``from src.models.gctransformer.modules import ...`` paths keep working.
"""

from src.models.transformer_core.modules import (  # noqa: F401
    LayerNorm,
    SublayerConnection,
    attention,
    MultiHeadAttention,
    PositionwiseFeedForward,
    Embeddings,
    PositionalEncoding,
)
