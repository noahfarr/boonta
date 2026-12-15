from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tokenizers


def load_tokenizer(repo_id: str) -> tokenizers.Tokenizer:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    return Tokenizer.from_file(hf_hub_download(repo_id, "tokenizer.json"))
