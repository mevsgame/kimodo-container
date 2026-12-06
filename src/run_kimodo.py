"""CLI entrypoint for Kimodo inside the container (auto-enables XPU shim & cached INT8 encoder)."""

import os
import runpy
import sys

# Prevent any CWD/mount containing a bare `kimodo/` git-clone folder from shadowing the installed package.
sys.path = [
    p for p in sys.path
    if not (os.path.isdir(os.path.join(p or ".", "kimodo")) and not os.path.isfile(os.path.join(p or ".", "kimodo", "__init__.py")))
]

from xpu_cuda_shim import install_xpu_cuda_shim, patch_tensor_factories

install_xpu_cuda_shim()
import kimodo  # noqa: E402, F401
patch_tensor_factories()
from kimodo_patches import install_kimodo_patches  # noqa: E402
install_kimodo_patches()

from int8_text_encoder import (  # noqa: E402
    DEFAULT_INT8_CACHE_DIR,
    _default_accelerator,
    install_int8_text_encoder_patch,
    int8_cache_exists,
)

_use_int8_gpu = (
    os.environ.get("KIMODO_INT8_GPU", os.environ.get("KIMODO_INT8_XPU", "1")) != "0"
    and os.environ.get("TEXT_ENCODER_DEVICE", "").lower() != "cpu"
    and int8_cache_exists(DEFAULT_INT8_CACHE_DIR)
)
if _use_int8_gpu:
    os.environ.setdefault("TEXT_ENCODER_DEVICE", _default_accelerator())
    install_int8_text_encoder_patch(DEFAULT_INT8_CACHE_DIR, device=_default_accelerator())
else:
    os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")

os.environ.setdefault("TEXT_ENCODER_MODE", "local")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: run_kimodo.py <module> [args...]")
        print("  e.g. run_kimodo.py kimodo.scripts.generate --help")
        sys.exit(1)

    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    runpy.run_module(target, run_name="__main__")


if __name__ == "__main__":
    main()
