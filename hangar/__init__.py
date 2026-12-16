import importlib
import os
import sys
from pathlib import Path


def main():
    import jax

    jax.config.update(
        "jax_compilation_cache_dir",
        os.environ.get(
            "JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache" / "jax")
        ),
    )
    command = sys.argv.pop(1)
    importlib.import_module(f"hangar.{command}").main()
