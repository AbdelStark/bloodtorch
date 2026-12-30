"""Tensor encoding of `bloodtorch.trace.v1`: bit patterns (TR-1) in row-major order (TR-2)."""

import math

import numpy as np

# numpy has no bf16, so its values travel as the uint16 patterns that hold them.
STORAGE = {"f32": np.float32, "f16": np.float16, "bf16": np.uint16}


def encode(name: str, dtype: str, values: np.ndarray) -> dict:
    if values.dtype != STORAGE[dtype]:
        raise TypeError(f"{name}: {dtype} is stored as {STORAGE[dtype].__name__}, got {values.dtype}")
    # tobytes() writes logical row-major order whatever the strides are.
    text = values.astype(values.dtype.newbyteorder(">")).tobytes().hex()
    digits = 2 * values.itemsize
    bits = [text[i : i + digits] for i in range(0, len(text), digits)]
    return {"name": name, "dtype": dtype, "shape": list(values.shape), "bits": bits}


def decode(tensor: dict) -> np.ndarray:
    storage = np.dtype(STORAGE[tensor["dtype"]])
    if len(tensor["bits"]) != math.prod(tensor["shape"]):
        raise ValueError(f"{tensor['name']}: {len(tensor['bits'])} values for shape {tensor['shape']}")
    data = np.frombuffer(bytes.fromhex("".join(tensor["bits"])), storage.newbyteorder(">"))
    return data.astype(storage).reshape(tensor["shape"])
