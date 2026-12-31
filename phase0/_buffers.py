"""CPU-owned index tensors, including when a parent module moves to CUDA."""

from collections.abc import Callable
from pathlib import Path
from typing import Self

from safetensors.torch import load_file, save_file
from torch import Tensor, nn


class CPUIndex(nn.Module):
    def __init__(self, **buffers: Tensor):
        super().__init__()
        for name, value in buffers.items():
            self.register_buffer(name, value.cpu().contiguous(), persistent=True)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        return self

    def save_pretrained(self, path: str | Path) -> None:
        target = Path(path)
        if target.suffix != ".safetensors":
            target = target / "model.safetensors"
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(self.state_dict(), target)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> Self:
        source = Path(path)
        if source.is_dir():
            source = source / "model.safetensors"
        return cls(**load_file(source, device="cpu"))
