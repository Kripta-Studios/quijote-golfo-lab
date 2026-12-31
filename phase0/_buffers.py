"""CPU-owned index tensors, including when a parent module moves to CUDA."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn


def host_ptr(tensor: Tensor) -> int:
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("Host pointers require contiguous CPU storage")
    return tensor.data_ptr()


class CPUIndex(nn.Module):
    schema: ClassVar[dict[str, torch.dtype]]

    def __init__(self, **buffers: Tensor):
        super().__init__()
        if buffers and buffers.keys() != self.schema.keys():
            raise ValueError("Missing or unexpected index buffers")
        for name, dtype in self.schema.items():
            value = (
                buffers[name].cpu().contiguous()
                if buffers
                else torch.empty(0, dtype=dtype)
            )
            self.register_buffer(name, value)
        self._ready = False
        if buffers:
            self._check()

    def _validate(self) -> None:
        raise NotImplementedError

    def _check(self) -> None:
        self._ready = False
        self._validate()
        self._ready = True

    def _ensure_host(self) -> None:
        changed = False
        for name in self.schema:
            value = getattr(self, name)
            if value.is_meta:
                raise ValueError("Load index buffers before querying")
            if value.device.type != "cpu" or not value.is_contiguous():
                setattr(self, name, value.cpu().contiguous())
                changed = True
        if changed or not self._ready:
            self._check()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        state = state_dict.copy()
        self._ready = False
        for name, dtype in self.schema.items():
            key = prefix + name
            if key not in state:
                continue
            value = state[key]
            if value.dtype != dtype or value.is_meta:
                raise ValueError(f"Invalid index tensor {key}")
            state[key] = value.detach().cpu().contiguous()
            current = getattr(self, name)
            if (
                current.shape != value.shape
                or current.device.type != "cpu"
                or not current.is_contiguous()
            ):
                replacement = (
                    state[key]
                    if local_metadata.get("assign_to_params_buffers")
                    else torch.empty_like(state[key])
                )
                setattr(self, name, replacement)
        super()._load_from_state_dict(
            state,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if all(prefix + name in state for name in self.schema):
            self._check()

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
