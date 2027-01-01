"""Training-prefix whitening, export and isolated CUDA verification of tiny Quijote-X."""

import torch

from quijote_x import QuijoteXConfig, QuijoteXForCausalLM

from .benchmark import gate
from .cal_indexes import TYPES
from .calibrate import load_dfa
from .corpus import TOKENIZER, read_rows
from .dev_mirror import OUT
from .grids import INDEXES
from .whiten import effective_head, fit_projection, training_states
from .wrapper import Phase0CausalLMWrapper


@torch.inference_mode()
def run() -> None:
    torch.manual_seed(149)
    model = QuijoteXForCausalLM(
        QuijoteXConfig.tiny_smoke(vocab_size=16384), tokenizer_path=TOKENIZER
    ).eval()
    tensors = fit_projection(training_states(model, 4, 512, 2), effective_head(model))
    rows = read_rows(n_rows=128)
    store = {
        entry["name"]: TYPES[entry["type"]].build_from_tokens(rows)
        for entry in INDEXES
        if not entry.get("share_from")
    }
    specs = [
        {**entry, "kwargs": {"min_order": 6} if entry.get("share_from") else {}}
        for entry in INDEXES
    ]
    wrapper = Phase0CausalLMWrapper.wrap(
        model,
        params={"mixer": {"prior": [0.93] + [0.01] * 7}},
        dfa=load_dfa(),
        index_store=store,
        index_experts=specs,
        whiten_tensors=tensors,
    )
    dest = wrapper.export_checkpoint(OUT / "quijote_tiny")
    gate(dest, OUT / "verify_quijote.json")


if __name__ == "__main__":
    run()
