"""The base model's tokenizer, as on Tinker: a Hugging Face `transformers` tokenizer,
loaded locally from the Hub (its tokenizer files only, never the model's weights).

It's the full tokenizer, so `apply_chat_template`, `convert_tokens_to_ids` and the
rest work as in any `transformers` code.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional

from .errors import NotSupportedError

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase as Tokenizer
else:
    Tokenizer = Any


class _NoTorchNotice(logging.Filter):
    """Drops `transformers`' "PyTorch was not found" notice: only its tokenizers
    are used here, and they don't need PyTorch."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("PyTorch was not found")


@lru_cache(maxsize=8)
def load_tokenizer(name: str, revision: Optional[str] = None) -> Tokenizer:
    """The tokenizer in the Hub repo `name`, at `revision`: a branch, tag or commit
    (None: the repo's default branch)."""
    logger = logging.getLogger("transformers")
    notice = _NoTorchNotice()
    logger.addFilter(notice)
    try:
        from transformers import AutoTokenizer
    finally:
        logger.removeFilter(notice)
    # The name comes from the gateway: never run a repository's own Python code
    # (nor ask at the terminal whether to).
    return AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=False
    )


def token_id(tokenizer: Tokenizer, token: str, missing: str) -> int:
    """`token`'s id. A vocabulary without it raises `NotSupportedError(missing)`."""
    found = tokenizer.convert_tokens_to_ids(token)
    if found is None or found == tokenizer.unk_token_id:
        raise NotSupportedError(missing)
    return int(found)
