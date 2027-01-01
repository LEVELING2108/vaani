"""Turns text into BGE-M3 vectors, where texts with a similar meaning are close together."""

from typing import Protocol

import numpy as np
import numpy.typing as npt
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# BGE-M3 with int8 weights: 0.57 GB instead of 2.3 GB, and it runs without PyTorch
MODEL = "Xenova/bge-m3"
REVISION = "4de13258303883538bd53b696b452bf8099f0858"
MODEL_FILE = "onnx/sentence_transformers_int8.onnx"
MODEL_ID = f"{MODEL}@{REVISION[:8]}/int8"
VECTOR_SIZE = 1024
MAX_INPUT_TOKENS = 1024

Vector = npt.NDArray[np.float32]


class Embedder(Protocol):
    def embed(self, text: str) -> Vector: ...


class BgeM3Embedder:
    def __init__(self) -> None:
        self._tokenizer = Tokenizer.from_file(_download("tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_INPUT_TOKENS)
        options = onnxruntime.SessionOptions()
        # give memory back after each text instead of holding on to it
        options.enable_cpu_mem_arena = False
        self._session = onnxruntime.InferenceSession(
            _download(MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )

    def embed(self, text: str) -> Vector:
        """One text at a time: on a CPU, batches were measured to be no faster."""
        encoded = self._tokenizer.encode(text)
        inputs = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        }
        output = self._session.run(["sentence_embedding"], inputs)[0]
        return np.asarray(output[0], dtype=np.float32)


class TokenCounter:
    """Counts tokens the way the model does, without loading the model itself."""

    def __init__(self) -> None:
        self._tokenizer = Tokenizer.from_file(_download("tokenizer.json"))

    def __call__(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


def _download(file_name: str) -> str:
    """Path of a model file, downloaded on first use. The revision is fixed on purpose."""
    return str(hf_hub_download(MODEL, file_name, revision=REVISION))
