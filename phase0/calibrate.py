"""Frozen six-stage ck_050 calibration. The check split is opened after freezing."""

import argparse
import json
from time import perf_counter

import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import AutoModelForCausalLM

from .bpe_product_dfa import BPEProductDFA
from .cal_indexes import TYPES, paths
from .causal_dawg import CausalDAWG
from .causal_unigram import CausalUnigram
from .chunked_rls import ChunkedRLS
from .corpus import OUTPUT
from .dev_mirror import OUT, build_mirror
from .grids import BIAS, DOCUMENTS, INDEXES, NEWTON, SOLO, WEIGHTS, Params
from .meta_mixer import SoftBayesMetaMixer
from .mirror_scores import Batch, Mirror
from .neural_cache import NeuralCache
from .runtime import ARTIFACTS, gpu_lock
from .simplex import TINY, Evidence, solo_blends
from .wrapper import Phase0CausalLMWrapper

STAGES = (0, 1, 3, 4, 8)


def load_dfa() -> BPEProductDFA:
    dfa = BPEProductDFA()
    dfa.load_state_dict(load_file(OUTPUT / "bpe_product_dfa.safetensors"), assign=True)
    return dfa


def load_indexes(specs: list[Params], prior: list[float], *, final: bool) -> dict:
    store = {}
    for spec, w in zip(specs, prior[1:], strict=False):
        owner = spec.get("share_from") or spec["name"]
        kind = spec["type"]
        if w and owner not in store:
            store[owner] = TYPES[kind].from_pretrained(paths(final=final)[kind])
    return store


def ladder(
    rls: Params, newton: Params, solo: Params, mixture: Params
) -> dict[int, Params]:
    settings = {
        "use_rls": bool(rls),
        "rls": rls,
        "use_newton": bool(newton),
        "mixer": newton,
        "doc_experts": [],
    }
    specs = [{**entry, "kwargs": solo[entry["name"]]} for entry in INDEXES]
    prior = mixture["prior"][:5]
    if not sum(prior):
        prior = [1, 0, 0, 0, 0]
    return {
        0: {"params": {}},
        1: {"params": {}},
        3: {"params": settings},
        4: {
            "params": {**settings, "mixer": {**newton, "prior": prior}},
            "index_experts": specs,
        },
        8: {
            "params": {
                **settings,
                "doc_experts": DOCUMENTS,
                **{name: solo[name] for name in DOCUMENTS},
                "mixer": {**newton, **mixture},
            },
            "index_experts": specs,
        },
    }


class Calibration:
    def __init__(self, anchor: str):
        self.out = OUT / anchor
        source = ARTIFACTS / "models" / anchor / "ck_050"
        model = AutoModelForCausalLM.from_pretrained(
            source, trust_remote_code=True, local_files_only=True
        )
        self.wrapper = Phase0CausalLMWrapper.wrap(
            model,
            stage=1,
            dfa=load_dfa(),
            whiten_tensors=load_file(self.out / "ck_050.safetensors"),
        ).cuda()
        self.batch_size = 2 if anchor == "picaro-v6" else 4
        self.screen = Mirror.load("tune", True)
        self.tune = Mirror.load("tune")
        self.rls: Params = {}
        self.newton: Params = {}
        self.indexes: dict = {}
        self.report: Params = {}
        self.start = perf_counter()

    def save(self, key: str, value: object) -> None:
        self.report[key] = value
        (self.out / "calibration.json").write_text(json.dumps(self.report, indent=2))
        print(key, round(perf_counter() - self.start, 1), str(value)[:350], flush=True)

    def adjust(self, b: Batch, rls: ChunkedRLS | None = None) -> Tensor:
        if rls is None:
            if not self.rls:
                return b.z
            rls = ChunkedRLS(**self.rls).to(b.z.device)
        return rls(b.ids, b.h, b.z, self.wrapper.W_rls, self.wrapper.mu)

    def neural(self, b: Batch) -> Tensor:
        z = self.adjust(b)
        if not self.newton:
            return z.softmax(-1)
        return SoftBayesMetaMixer(**self.newton).temperature(b.ids, z)

    def sweep(
        self, docs: Mirror, choices: list[Params], *, newton: bool = False
    ) -> list[dict]:
        modules = [
            (SoftBayesMetaMixer(**c) if newton else ChunkedRLS(**c).cuda())
            for c in choices
        ]
        weights = torch.stack([docs.weights(), docs.weights(100)])
        scores = weights.new_zeros((len(choices) + 1, 2))
        for i, b in enumerate(docs.batches(self.wrapper, self.batch_size)):
            z = self.adjust(b) if newton else b.z
            wt = weights[:, *b.section]
            for j, module in enumerate([None, *modules]):
                if module is None:
                    p = z.softmax(-1)
                elif newton:
                    p = module.temperature(b.ids, z)
                else:
                    p = self.adjust(b, module).softmax(-1)
                bits = -b.target(p).clamp_min(TINY).log2()
                scores[j] += (bits * wt).sum((1, 2))
                del p
            if i % 20 == 0:
                print(
                    "sweep",
                    len(choices),
                    i * self.batch_size,
                    round(perf_counter() - self.start, 1),
                    flush=True,
                )
        if not scores.isfinite().all():
            raise ValueError("Nonfinite sweep")
        return [
            {"params": params, "weighted": score, "pos_0_99": early}
            for params, (score, early) in zip(
                [{}, *choices], scores.tolist(), strict=True
            )
        ]

    def tune_neural(self) -> None:
        raw, dfa = [self.tune.weights().float().zero_() for _ in range(2)]
        for b in self.tune.batches(self.wrapper, self.batch_size):
            raw[b.section] = b.raw
            dfa[b.section] = b.target(b.z.softmax(-1))
        self.save("A", {"raw": self.tune.metrics(raw), "dfa": self.tune.metrics(dfa)})

        def best(values: list[Params]) -> Params:
            return min(values, key=lambda v: v["weighted"])["params"]

        bias = self.sweep(self.screen, BIAS)
        self.save("B_bias", bias)
        chosen = best(bias[1:])
        grid = self.sweep(self.screen, [{**chosen, **p} for p in WEIGHTS])
        self.save("B_weights", grid)
        winner = best([*bias[1:], *grid[1:]])
        eta = winner["eta_b"]
        refinement = self.sweep(
            self.screen,
            [
                {**winner, "eta_b": rate}
                for rate in sorted({eta, eta / 2, 1.5 * eta, 0.015})
            ],
        )
        self.save("B_refinement", refinement)
        validation = self.sweep(self.tune, [best(refinement[1:])])
        self.rls = best(validation)
        self.save("B", validation)
        grid = self.sweep(self.tune, NEWTON, newton=True)
        self.newton = best(
            [x for x in grid if x["pos_0_99"] <= grid[0]["pos_0_99"] + 0.00002]
        )
        self.save("C", {"chosen": self.newton, "grid": grid})

    def expert(self, name: str, config: Params, b: Batch, p: Tensor) -> Tensor:
        if name == "cache":
            return NeuralCache(**config)(
                b.ids, b.h, p, self.wrapper.mu, self.wrapper.W_wh
            )
        if name == "dawg":
            return CausalDAWG(**config)(b.ids, p)
        if name == "unigram":
            return CausalUnigram(**config)(b.ids, p)
        owner = "raw_fm_short" if name == "raw_fm_long" else name
        return self.indexes[owner].query_batch(b.ids, p, **config)

    def tune_experts(self) -> Params:
        docs = self.screen
        options = [(name, kw) for name, settings in SOLO.items() for kw in settings]
        targets = torch.zeros(len(options), *docs.ids.shape, device=docs.ids.device)
        legal = torch.ones_like(targets)
        base = torch.zeros_like(targets[0])
        for i, b in enumerate(docs.batches(self.wrapper, self.batch_size)):
            p = self.neural(b)
            valid = self.wrapper.dfa.get_valid_mask(b.ids)
            base[b.section] = b.target(p)
            for k, (name, kw) in enumerate(options):
                q = self.expert(name, kw, b, p)
                targets[k, *b.section], legal[k, *b.section] = b.evidence(q, valid)
                del q
            if i % 5 == 0:
                print(
                    "solo",
                    i * self.batch_size,
                    round(perf_counter() - self.start, 1),
                    flush=True,
                )
        choices = {}
        start = 0
        for name, settings in SOLO.items():
            stop = start + len(settings)
            scores, blends = solo_blends(
                base, targets[start:stop], legal[start:stop], docs.weights()
            )
            if not scores.isfinite().all():
                raise ValueError(f"Nonfinite {name} sweep")
            choices[name] = settings[int(scores.argmin())]
            self.save(
                "D_" + name,
                {
                    "winner": choices[name],
                    "scores": scores.tolist(),
                    "blends": blends.tolist(),
                },
            )
            start = stop
        return choices

    def observe(self, docs: Mirror, solo: Params) -> tuple[Evidence, dict]:
        targets = torch.zeros(*docs.ids.shape, 8, device=docs.ids.device)
        legal = torch.ones_like(targets)
        raw, dfa = torch.zeros_like(targets[..., 0]), torch.zeros_like(targets[..., 0])
        for b in docs.batches(self.wrapper, self.batch_size):
            p = self.neural(b)
            valid = self.wrapper.dfa.get_valid_mask(b.ids)
            raw[b.section] = b.raw
            dfa[b.section] = b.target(b.z.softmax(-1))
            targets[*b.section, 0] = b.target(p)
            for k, (name, kw) in enumerate(solo.items(), 1):
                q = self.expert(name, kw, b, p)
                targets[*b.section, k], legal[*b.section, k] = b.evidence(q, valid)
                del q
        return Evidence(docs.ids, targets, legal, docs.weights()), {
            0: docs.metrics(raw),
            1: docs.metrics(dfa),
            3: docs.metrics(targets[..., 0]),
        }

    @staticmethod
    def score(docs: Mirror, obs: Evidence, metrics: dict, stages: dict) -> dict:
        for i in (4, 8):
            mixer = stages[i]["params"]["mixer"].copy()
            if i == 4:
                mixer.update(prior=[*mixer["prior"], 0.0, 0.0, 0.0], eta_sb=0.0)
            metrics[i] = docs.metrics(obs.likelihood(mixer))
        return metrics

    def run(self) -> None:
        self.tune_neural()
        self.indexes = load_indexes(INDEXES, [1.0] * 5, final=False)
        solo = self.tune_experts()
        obs, metrics = self.observe(self.tune, solo)
        mixture, trace = obs.optimize()
        self.save("E", {"chosen": mixture, "trace": trace})
        stages = ladder(self.rls, self.newton, solo, mixture)
        self.save("tune", self.score(self.tune, obs, metrics, stages))
        with (self.out / "frozen_v2.json").open("x") as f:
            json.dump(stages, f, indent=2)
        check = Mirror.load("check")
        obs, metrics = self.observe(check, solo)
        self.save("check", self.score(check, obs, metrics, stages))


@torch.inference_mode()
def calibrate(anchor: str) -> None:
    if (OUT / anchor / "frozen_v2.json").exists():
        raise FileExistsError("Frozen configuration exists")
    if not (OUT / "mirror.json").exists():
        build_mirror()
    with gpu_lock():
        Calibration(anchor).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    calibrate(parser.parse_args().anchor)
