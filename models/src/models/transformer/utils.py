"""Tokenization constants for the generative transformer, plus re-exports of the
shared masking/cloning helpers.

The helpers (``clones``, ``subsequent_mask``, ``make_std_mask``) now live in
``src.models.transformer_core.utils`` (single source of truth) and are re-exported
here so existing ``from src.models.transformer.utils import ...`` paths keep working.

The PAD/START/END/SHIFT constants below ARE specific to this generative
transformer's tokenization (two schemes, V0 and V1) and are not shared.
"""

from src.models.transformer_core.utils import (  # noqa: F401
    clones,
    subsequent_mask,
    make_std_mask,
)

PAD_TOKEN_V0 = 0
START_TOKEN_V0 = 1
END_TOKEN_V0 = 2
TOKEN_SHIFT_V0 = 3

PAD_TOKEN_V1 = -1
START_TOKEN_V1 = 0
END_TOKEN_V1 = 1
TOKEN_SHIFT_V1 = 2
