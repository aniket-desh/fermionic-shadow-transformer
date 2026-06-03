"""Re-export of shared masking/cloning helpers.

Canonical definitions live in ``src.models.transformer_core.utils`` (single
source of truth). The graph-conditioned transformer's tokenization lives
separately in ``src.models.gctransformer.sample_structure``.
"""

from src.models.transformer_core.utils import (  # noqa: F401
    clones,
    subsequent_mask,
    make_std_mask,
)
