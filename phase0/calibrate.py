"""Evaluate the ck_050 calibration proposals exclusively on training rows."""

import argparse
import json
from itertools import pairwise, product
from time import perf_counter

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import Tensor
from transformers import AutoModelForCausalLM

from .causal_dawg import CausalDAWG
from .chunked_rls import ChunkedRLS
from .dev_mirror import LANGS, OUT, build_mirror, candidates, documents
from .meta_mixer import SoftBayesMetaMixer
from .neural_cache import NeuralCache
from .picaro import pack_experts
from .runtime import ARTIFACTS, ROOT, gpu_lock
from .wrapper import backbone_outputs

PRIORS = [
    [1 - d - c, d, c]
    for d, c in product((0.005, 0.02, 0.05, 0.1, 0.2), (0.002, 0.01, 0.03, 0.08))
]
STAGES = (0, 5, 6, 7, 8)


def observe(
    x: Tensor, z: Tensor, hidden: Tensor, whitening: dict, params: dict, screen: bool
):
    target = x[:, 1:, None]
    ids = x[:, :-1].contiguous()
    dawg = CausalDAWG(**params["dawg"])
    cache = NeuralCache(**params["cache"])

    def evidence(p: Tensor) -> Tensor:
        return torch.cat(
            [
                q.gather(-1, target)
                for q in (p, dawg(ids, p), cache(ids, hidden, p, **whitening))
            ],
            dim=-1,
        )

    if not screen:
        raw = evidence(z.softmax(-1))
        yield 0, raw[..., :1]
        yield 5, raw[..., :2]
        yield 6, raw
    adjusted = ChunkedRLS(**params["rls"])(ids, hidden, z, whitening["W_wh"])
    if not screen:
        yield 7, evidence(adjusted.softmax(-1))
    yield 8, evidence(SoftBayesMetaMixer(**params["mixer"]).temperature(ids, adjusted))


def scores(
    ids: Tensor, observations: Tensor, stage: int, config: dict, optimize: bool
) -> Tensor:
    if stage == 0:
        return observations
    choices = PRIORS if optimize else [config[str(stage)]["mixer"]["prior"]]
    if stage == 5:
        choices = [[1 - p[1], p[1]] for p in choices]
    if stage < 8:
        return observations @ observations.new_tensor(choices).T
    values = []
    for prior in choices:
        mixer = SoftBayesMetaMixer(**dict(config["mixer"], prior=prior))
        values.append((observations * mixer.weights(ids, observations)[:, :-1]).sum(-1))
    return torch.stack(values, -1)


def evaluate(
    model,
    whitening: dict,
    docs: list,
    proposals: list[dict],
    screen: bool = False,
    optimize: bool = True,
) -> tuple[dict, dict]:
    tok = Tokenizer.from_file(
        str(ROOT / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json")
    )
    sizes = {i: len(s) for s, i in tok.get_vocab().items()}
    num = torch.zeros(
        len(proposals), len(STAGES), len(PRIORS), 4, device="cuda", dtype=torch.float64
    )
    denom = torch.zeros(4, dtype=torch.float64)
    docs = sorted(docs, key=lambda d: len(d[1]), reverse=True)
    for start in range(0, len(docs), 4):
        batch = docs[start : start + 4]
        width = min(256 if screen else 1000, len(batch[0][1]))
        x = torch.zeros(len(batch), width + 1, dtype=torch.long)
        x[:, 0] = 1
        lang = torch.zeros(len(batch), 4)
        counts = []
        for i, (name, doc) in enumerate(batch):
            seq = doc[:width]
            counts.append(len(seq))
            x[i, 1 : len(seq) + 1] = torch.tensor(seq)
            j = LANGS.index(name)
            lang[i, j] = 1
            denom[j] += sum(sizes[k] for k in seq)
        x = x.cuda()
        valid = (
            torch.arange(width, device=x.device)
            < torch.tensor(counts, device=x.device)[:, None]
        )
        lang = lang.cuda()
        z, h = backbone_outputs(model, x[:, :-1].contiguous())
        for j, config in enumerate(proposals):
            for stage, observations in observe(x, z, h, whitening, config, screen):
                p = scores(x, observations, stage, config, optimize)
                bits = (
                    -p.clamp_min(1e-38).log2().masked_fill_(~valid[..., None], 0).sum(1)
                )
                num[j, STAGES.index(stage), : bits.size(1)] += bits.T @ lang
        if start % 100 == 0:
            print(start, len(docs), perf_counter(), flush=True)
    if not denom.min():
        raise ValueError("Missing language")
    avg = (num.cpu() / denom) @ torch.tensor([0.4, 0.2, 0.2, 0.2], dtype=torch.float64)
    if not avg.isfinite().all():
        raise ValueError("Nonfinite calibration score")
    metrics = {}
    best = avg[:, -1].min(-1).values.argmin().item() if screen else 0
    selected = proposals[best]
    for stage in (8,) if screen else STAGES:
        values = avg[
            best, STAGES.index(stage), : len(PRIORS) if optimize and stage else 1
        ]
        choice = values.argmin().item()
        metrics[str(stage)] = values[choice].item()
        if optimize and stage:
            p = PRIORS[choice]
            prior = [1 - p[1], p[1]] if stage == 5 else p
            selected[str(stage)] = {
                "dawg": selected["dawg"],
                "cache": selected["cache"],
                "rls": selected["rls"],
                "mixer": dict(selected["mixer"], prior=prior),
            }
    return selected, metrics


@torch.inference_mode()
def calibrate(anchor: str) -> None:
    out = OUT / anchor
    if not (OUT / "mirror.json").exists():
        build_mirror()
    tune = documents("tune")
    cfgfile = out / "frozen.json"
    model = AutoModelForCausalLM.from_pretrained(
        ARTIFACTS / "models" / anchor / "ck_050",
        trust_remote_code=True,
        local_files_only=True,
    ).eval()
    if anchor == "picaro-v6":
        pack_experts(model)
        index = model.br_index
        del model.br_index
        model.cuda()
        model.register_buffer("br_index", index)
    else:
        model.cuda()
    whitening = load_file(out / "ck_050.safetensors", device="cuda:0")
    selected, screen = evaluate(model, whitening, tune[:48], candidates(), screen=True)
    print("screen", screen, selected, flush=True)
    selected, train = evaluate(model, whitening, tune, [selected])
    selected["0"] = {}
    cfgfile.write_text(json.dumps({k: selected[str(k)] for k in STAGES}, indent=2))
    print("tune", train, flush=True)
    _, check = evaluate(
        model, whitening, documents("check"), [selected], optimize=False
    )
    print("check", check, flush=True)
    metrics = list(check.values())
    report = {
        "screen": screen,
        "tune": train,
        "check": check,
        "monotone": all(a > b for a, b in pairwise(metrics)),
    }
    (out / "calibration.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    args = parser.parse_args()
    with gpu_lock():
        calibrate(args.anchor)
