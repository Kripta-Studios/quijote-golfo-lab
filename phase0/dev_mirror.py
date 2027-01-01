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

from .corpus import token_bytes
from .runtime import ARTIFACTS, ROOT

SHARD = ROOT / "datos/data/train-00000-of-00004.parquet"
OUT = Path(os.environ.get("PHASE0_RUN_DIR", ARTIFACTS / "phase0/v2"))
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
    raw = token_bytes()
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
                # A packed row can start partway through a UTF-8 code point.
                while (
                    start < end and raw[row[start]] and 128 <= raw[row[start]][0] < 192
                ):
                    start += 1
                if end - start < 96:
                    continue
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


def documents(split: str, *, screen: bool = False) -> list[tuple[str, list[int]]]:
    spec = json.loads((OUT / "mirror.json").read_text())[split]
    if screen:
        if split != "tune":
            raise ValueError("Only tune can be screened")
        needed = quotas(200)
        sample = []
        for entry in spec:
            key = entry["lang"], entry["domain"]
            if needed[key]:
                sample.append(entry)
                needed[key] -= 1
        if +needed:
            raise ValueError("Incomplete screening strata")
        spec = sample
    rows = (
        pq.ParquetFile(SHARD)
        .read_row_groups(list(range(38, 50)), columns=["tokens"])
        .column(0)
    )
    docs = []
    for d in spec:
        if not (385000 <= d["row"] < 500000 and 96 <= d["length"] <= 1000):
            raise ValueError("Non-mirror row")
        start = d["start"]
        doc = rows[d["row"] - 380000].as_py()[start : start + d["length"]]
        docs.append((d["lang"], doc))
    return docs


if __name__ == "__main__":
    build_mirror()
