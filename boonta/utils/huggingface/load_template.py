from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jinja2


def load_template(repo_id: str) -> jinja2.Template:
    import jinja2
    from huggingface_hub import hf_hub_download

    config = json.loads(
        Path(hf_hub_download(repo_id, "tokenizer_config.json")).read_text()
    )
    return jinja2.Environment().from_string(config["chat_template"])
