"""Token-aligned outputs for training-only mirror evaluation."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from .corpus import token_bytes
from .dev_mirror import LANGS, documents
from .simplex import TINY
from .wrapper import Phase0CausalLMWrapper, backbone_outputs


@dataclass
class Mirror:
    ids: Tensor
    targets: Tensor
    valid: Tensor
    langs: Tensor
    sizes: Tensor

    @classmethod
    def load(cls, split: str, screen: bool = False, device: str = "cuda") -> "Mirror":
        docs = sorted(documents(split, screen=screen), key=lambda d: -len(d[1]))
        lengths = torch.tensor([len(d) for _, d in docs])
        langs = torch.tensor([LANGS.index(lang) for lang, _ in docs])
        target = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(doc) for _, doc in docs], batch_first=True
        )
        valid = torch.arange(target.size(1)) < lengths[:, None]
        ids = torch.nn.functional.pad(target[:, :-1], (1, 0), value=1)
        sizes = torch.tensor([len(b) for b in token_bytes()])[target]
        return cls(*(x.to(device) for x in (ids, target, valid, langs, sizes)))

    def weights(self, stop: int = 1000) -> Tensor:
        valid = self.valid.clone()
        valid[:, stop:] = False
        totals = torch.stack(
            [(self.sizes * valid)[self.langs == i].sum() for i in range(4)]
        )
        w = totals.new_tensor([0.4, 0.2, 0.2, 0.2], dtype=torch.float64) / totals
        return valid * w[self.langs, None]

    def metrics(self, p: Tensor) -> dict[str, float]:
        bits = -p.clamp_min(TINY).log2().double()
        scores = {
            "weighted": float((bits * self.weights()).sum()),
            "pos_0_99": float((bits * self.weights(100)).sum()),
        }
        for i, lang in enumerate(LANGS):
            use = (self.langs == i)[:, None] & self.valid
            scores[lang] = float(bits[use].sum() / self.sizes[use].sum())
        if not torch.isfinite(torch.tensor(list(scores.values()))).all():
            raise ValueError("Nonfinite mirror score")
        return scores

    def batches(self, wrapper: Phase0CausalLMWrapper, size: int) -> Iterator["Batch"]:
        widths = self.valid[::size].sum(1).tolist()
        for start, width in zip(range(0, len(self.ids), size), widths, strict=True):
            section = (slice(start, start + size), slice(None, width))
            ids = self.ids[section].contiguous()
            targets = self.targets[section]
            z, h = backbone_outputs(wrapper.backbone, ids)
            raw = z.softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
            masked = wrapper.dfa.apply_mask(z, ids)
            del z
            if not torch.isfinite(
                masked.gather(-1, targets[..., None]).squeeze(-1)[self.valid[section]]
            ).all():
                raise ValueError(f"Illegal mirror target in batch {start}")
            yield Batch(section, ids, targets, h, masked, raw)


@dataclass
class Batch:
    section: tuple[slice, slice]
    ids: Tensor
    targets: Tensor
    h: Tensor
    z: Tensor
    raw: Tensor

    def target(self, p: Tensor) -> Tensor:
        return p.gather(-1, self.targets[..., None]).squeeze(-1)

    def evidence(self, p: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor]:
        return self.target(p), torch.sum(p * allowed, dim=-1)
