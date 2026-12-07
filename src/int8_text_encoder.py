"""Build, save, and fast-load a merged TorchAO INT8 LLM2Vec-Llama-3-8B encoder for CUDA or XPU."""

from __future__ import annotations

import gc
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from transformers import AutoConfig, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

DEFAULT_INT8_CACHE_DIR = os.environ.get("KIMODO_INT8_CACHE_DIR", "/data/int8_cache")
STATE_DICT_FILENAME = "int8_state_dict.pt"
META_FILENAME = "llm2vec_meta.json"


def _default_accelerator() -> str:
    if hasattr(torch, "xpu") and torch.xpu.is_available() and not getattr(torch, "_xpu_cuda_shim_installed", False):
        return "xpu:0"
    if torch.cuda.is_available():
        return "xpu:0" if getattr(torch, "_xpu_cuda_shim_installed", False) else "cuda:0"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu:0"
    return "cpu"


def _normalize_device(device: str) -> str:
    if device in ("auto", ""):
        return _default_accelerator()
    if getattr(torch, "_xpu_cuda_shim_installed", False):
        if device == "cuda":
            return "xpu"
        if device.startswith("cuda:"):
            return "xpu:" + device.split(":", 1)[1]
    return device


def int8_cache_exists(cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR) -> bool:
    p = Path(cache_dir)
    sd_path = p / STATE_DICT_FILENAME
    if not (sd_path.is_file() and (p / "config.json").is_file() and (p / META_FILENAME).is_file()):
        return False
    try:
        with zipfile.ZipFile(sd_path, "r") as zf:
            return any(name.endswith("/data/0") or name == "data/0" for name in zf.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


class CachedInt8LLM2VecEncoder:
    """Drop-in replacement for kimodo.model.llm2vec.LLM2VecEncoder backed by cached INT8 weights."""

    def __init__(self, cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR, device: str = "auto", llm_dim: int = 4096):
        from kimodo.model.llm2vec import LLM2Vec
        from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel

        cache_path = Path(cache_dir)
        if not int8_cache_exists(cache_path):
            raise FileNotFoundError(f"INT8 LLM2Vec cache not found at {cache_path}")

        device = _normalize_device(str(device))

        with open(cache_path / META_FILENAME, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.llm_dim = int(meta.get("llm_dim", llm_dim))
        self._device = device

        config = AutoConfig.from_pretrained(str(cache_path))
        tokenizer = AutoTokenizer.from_pretrained(str(cache_path))

        with torch.device("meta"):
            bi_model = LlamaBiModel(config)

        sd = torch.load(cache_path / STATE_DICT_FILENAME, weights_only=False, map_location=self._device)
        bi_model.load_state_dict(sd, assign=True)
        bi_model.rotary_emb = LlamaRotaryEmbedding(config=config).to(self._device)
        bi_model.eval()
        for p in bi_model.parameters():
            p.requires_grad = False

        self.model = LLM2Vec(
            model=bi_model,
            tokenizer=tokenizer,
            pooling_mode=meta.get("pooling_mode", "mean"),
            max_length=int(meta.get("max_length", 512)),
        )

    def to(self, device: torch.device | str):
        target = _normalize_device(str(device))
        self.model = self.model.to(target)
        self._device = target
        return self

    def eval(self):
        self.model.eval()
        return self

    def get_device(self):
        return self.model.model.device

    def __call__(self, text: list[str] | str):
        is_string = False
        if isinstance(text, str):
            text = [text]
            is_string = True

        with torch.no_grad():
            encoded_text = self.model.encode(
                text,
                batch_size=1,
                show_progress_bar=False,
                device=self._device,
            )

        assert len(encoded_text.shape)
        assert self.llm_dim == encoded_text.shape[-1]

        encoded_text = encoded_text[:, None]
        lengths = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            encoded_text = encoded_text[0]
            lengths = lengths[0]

        encoded_text = torch.tensor(encoded_text).to(self._device)
        return encoded_text, lengths


def build_and_save_int8_cache(cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR) -> Path:
    """Download (if needed), merge LLM2Vec LoRAs, quantize to TorchAO INT8 on CPU, and save atomically."""
    from kimodo.model.llm2vec import LLM2VecEncoder

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    final_sd_path = cache_path / STATE_DICT_FILENAME
    tmp_sd_path = cache_path / f"{STATE_DICT_FILENAME}.tmp"
    for stale in (final_sd_path, tmp_sd_path):
        if stale.exists():
            stale.unlink()

    t0 = time.perf_counter()
    print("Loading BF16 LLM2Vec-Llama-3-8B on CPU (downloading from Hugging Face if not cached)...")
    prev_text_dev = os.environ.get("TEXT_ENCODER_DEVICE")
    os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
    try:
        encoder = LLM2VecEncoder(
            base_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
            peft_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
            dtype="bfloat16",
            llm_dim=4096,
            device="cpu",
        )
    finally:
        if prev_text_dev is None:
            os.environ.pop("TEXT_ENCODER_DEVICE", None)
        else:
            os.environ["TEXT_ENCODER_DEVICE"] = prev_text_dev
    encoder.model.model = encoder.model.model.to("cpu")
    print(f"Loaded BF16 encoder in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    inner = encoder.model.model
    if hasattr(inner, "merge_and_unload"):
        encoder.model.model = inner.merge_and_unload()
        print("Merged PeftModel LoRA weights into LlamaBiModel.")
    encoder.model.model = encoder.model.model.to("cpu")

    encoder.model.model.rotary_emb = LlamaRotaryEmbedding(config=encoder.model.model.config)
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    quantize_(encoder.model.model, Int8WeightOnlyConfig())
    gc.collect()
    print(f"Quantized INT8 on CPU in {time.perf_counter() - t1:.2f}s")

    t2 = time.perf_counter()
    encoder.model.model.config.save_pretrained(str(cache_path))
    encoder.model.tokenizer.save_pretrained(str(cache_path))
    meta = {
        "llm_dim": encoder.llm_dim,
        "pooling_mode": getattr(encoder.model, "pooling_mode", "mean"),
        "max_length": getattr(encoder.model, "max_length", 512),
    }
    with open(cache_path / META_FILENAME, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    cpu_state_dict = {k: v.detach().to("cpu") for k, v in encoder.model.model.state_dict().items()}
    try:
        torch.save(cpu_state_dict, tmp_sd_path)
        os.replace(tmp_sd_path, final_sd_path)
    except BaseException:
        if tmp_sd_path.exists():
            tmp_sd_path.unlink()
        raise
    size_gb = final_sd_path.stat().st_size / (1024**3)
    print(f"Saved INT8 cache to {cache_path} ({size_gb:.2f} GiB) in {time.perf_counter() - t2:.2f}s")
    return cache_path


def install_int8_text_encoder_patch(
    cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR,
    device: str = "auto",
) -> bool:
    """Patch Kimodo's LLM2VecEncoder class so Hydra loads the cached INT8 model directly on GPU."""
    if not int8_cache_exists(cache_dir):
        return False

    import kimodo.model as km_model
    import kimodo.model.llm2vec as km_l2v
    import kimodo.model.llm2vec.llm2vec_wrapper as km_wrapper

    _orig_encoder = km_wrapper.LLM2VecEncoder

    class _PatchedLLM2VecEncoder:
        def __new__(cls, *args, **kwargs):
            env_dev = os.environ.get("TEXT_ENCODER_DEVICE", "").lower()
            if env_dev == "cpu" or os.environ.get("KIMODO_INT8_GPU", os.environ.get("KIMODO_INT8_XPU", "1")) == "0":
                return _orig_encoder(*args, **kwargs)
            target_dev = kwargs.get("device", device)
            if target_dev == "auto":
                target_dev = device
            return CachedInt8LLM2VecEncoder(
                cache_dir=cache_dir,
                device=target_dev,
                llm_dim=kwargs.get("llm_dim", 4096),
            )

    km_wrapper.LLM2VecEncoder = _PatchedLLM2VecEncoder
    km_l2v.LLM2VecEncoder = _PatchedLLM2VecEncoder
    km_model.LLM2VecEncoder = _PatchedLLM2VecEncoder
    return True


if __name__ == "__main__":
    build_and_save_int8_cache()
