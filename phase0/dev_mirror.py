"""Select document fragments and calibrate exclusively on the Minigolfo training shard."""

import itertools
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .runtime import ARTIFACTS, ROOT

SHARD = ROOT / "datos/data/train-00000-of-00004.parquet"
OUT = Path(os.environ.get("PHASE0_RUN_DIR", ARTIFACTS / "phase0/session2"))
LANGS = ("es", "ca", "gl", "eu")
GAZETTE = re.compile(
    r"\b(?:BOE|DOGC|BOPV|EHAA|DOG|BOG|BOB|DOGV|BOIB|BON|BOP|"
    r"bolet[ií]n oficial|diari oficial|diario oficial|aldizkari ofiziala|"
    r"real decreto|decret[o]?\s+\d|dekretua|ebazpena|xedapen[a]?|"
    r"disposici[oó]n? (?:final|adicional|transit[oò]ria)|"
    r"art(?:[íi]culo|icle|igo)\s+\d+|artikulua|"
    r"(?:ley|llei|lei|legea)\s+\d+/\d{4})\b",
    re.IGNORECASE,
)


def quotas(n: int) -> Counter[tuple[str, str]]:
    counts = Counter()
    remaining = n * 18 // 100
    for i, lang in enumerate(LANGS):
        total = n // 5 * (2 if i == 0 else 1)
        gaz = round(total * 0.18) if i < 3 else remaining
        counts[lang, "gazette"] = gaz
        counts[lang, "wiki"] = total - gaz
        remaining -= gaz
    return counts


def build_mirror(output: Path = OUT / "mirror.json") -> None:
    rng = random.Random(149)
    tok = Tokenizer.from_file(
        str(ROOT / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json")
    )
    shard = pq.ParquetFile(SHARD)
    if shard.metadata.num_rows != 500_000:
        raise ValueError("Expected the first Minigolfo shard")
    table = shard.read_row_groups(list(range(38, 50))).slice(5000)
    if len(table) != 115_000:
        raise ValueError("Expected rows 385000..499999")
    ids = list(range(len(table)))
    rng.shuffle(ids)
    used = set()
    result = {}
    for split, n in (("tune", 700), ("check", 300)):
        needed = quotas(n)
        selected = []
        for i in ids:
            lang = table["lang"][i].as_py()
            domain = "wiki" if table["source"][i].as_py() == "wiki" else "gazette"
            if not needed[lang, domain]:
                continue
            row = table["tokens"][i].as_py()
            bounds = [-1] + [j for j, x in enumerate(row) if x == 1] + [len(row)]
            spans = sorted(
                ((a + 1, b) for a, b in itertools.pairwise(bounds)),
                key=lambda ab: ab[0] - ab[1],
            )
            for start, end in spans:
                if end - start < 96:
                    break
                doc = row[start:end][:1000]
                if domain == "gazette" and not GAZETTE.search(tok.decode(doc)):
                    continue
                key = tuple(doc)
                if key in used:
                    continue
                used.add(key)
                selected.append(
                    {
                        "row": i + 385000,
                        "start": start,
                        "length": len(doc),
                        "lang": lang,
                        "domain": domain,
                    }
                )
                needed[lang, domain] -= 1
                break
            if len(selected) == n:
                break
        if +needed:
            raise ValueError(f"Insufficient training examples: {+needed}")
        result[split] = selected
        chosen = {d["row"] for d in selected}
        ids = [i for i in ids if i + 385000 not in chosen]
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, indent=2))


def documents(split: str) -> list[tuple[str, list[int]]]:
    spec = json.loads((OUT / "mirror.json").read_text())[split]
    rows = (
        pq.ParquetFile(SHARD)
        .read_row_groups(list(range(38, 50)), columns=["tokens"])
        .column(0)
    )
    docs = []
    for d in spec:
        if not 385000 <= d["row"] < 500000:
            raise ValueError("Non-mirror row")
        start = d["start"]
        doc = rows[d["row"] - 380000].as_py()[start : start + d["length"]]
        docs.append((d["lang"], doc))
    return docs


def candidates() -> list[dict]:
    """Screen joint proposals, then optimize the simplex weights on all tune rows."""
    rng = random.Random(101)
    proposals = []
    for i in range(6):
        choose = rng.choice
        proposals.append(
            {
                "dawg": {
                    "discount": choose([0.45, 0.65, 0.8]),
                    "theta": choose([1.0, 4.0, 10.0]),
                },
                "cache": {
                    "theta_c": choose([8.0, 16.0, 32.0, 48.0]),
                    "lambda_rec": choose([0.1, 0.4, 0.7]),
                    "kappa_c": choose([64.0, 256.0, 512.0]),
                },
                "rls": {
                    "eta_w": [0.04, 0.2, 0.6, 1.2, 0.1, 0.4][i],
                    "eta_b": choose([0.01, 0.04, 0.12]),
                    "gamma_w": choose([0.98, 0.995, 1.0]),
                    "beta_m": choose([0.5, 0.8, 0.9]),
                    "lambda_rls": choose([128.0, 512.0, 2048.0]),
                    "rho_rls": choose([0.999, 1.0]),
                },
                "mixer": {
                    "beta0": choose([0.98, 1.0, 1.02]),
                    "h0": choose([32.0, 128.0, 512.0]),
                    "gamma_beta": choose([0.99, 1.0]),
                    "eta_sb": choose([0.01, 0.03, 0.1]),
                    "alpha_fs": choose([0.001, 0.005, 0.02]),
                },
            }
        )
    return proposals


if __name__ == "__main__":
    build_mirror()
