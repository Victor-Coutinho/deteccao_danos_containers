"""Separa o teste fixo (15%) e divide o resto em 5 folds (semente 42).

- Grupos de duplicatas (do dedup.py) vão inteiros para a mesma parte.
- Imagens com dano: estratificação gulosa por classe. Os grupos com a classe
  mais rara (furo) são distribuídos primeiro, cada um para a parte com maior
  déficit em relação à meta de caixas por classe e de imagens.
- Imagens sem dano: divididas na mesma proporção, à parte e separadamente
  por fonte (campo, web, catálogo, render 3D), para cada parte ter de todas.

A escolha de quais negativas entram no treino de cada variante (neg0, neg10,
negall) fica no build_dataset.py, porque depende de quais folds são treino.

Saídas:
    data/interim/split.csv          uid, parte (test ou foldK), papel, grupo
    data/interim/split_report.json  contagens por parte e classe

Uso:
    python scripts/split.py [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from common import CLASS_KEYS, CLASS_NAMES, INTERIM, NEG_SOURCES, PART_RATIOS, PARTS, POSITIVE_SUBSET, SEED, read_csv, write_csv


def assign_positive(groups: list[dict], rng: random.Random) -> dict[str, str]:
    totals = [sum(g["counts"][c] for g in groups) for c in range(3)]
    n_imgs = sum(g["n_pos"] for g in groups)
    target = {p: [PART_RATIOS[p] * t for t in totals] for p in PARTS}
    target_imgs = {p: PART_RATIOS[p] * n_imgs for p in PARTS}
    cur = {p: [0] * 3 for p in PARTS}
    cur_imgs = dict.fromkeys(PARTS, 0)

    rng.shuffle(groups)
    # Classe mais rara presente primeiro; depois grupos maiores.
    groups.sort(key=lambda g: (min((totals[c] for c in range(3) if g["counts"][c]), default=10**9), -g["n_pos"]))

    out = {}
    for g in groups:
        present = [c for c in range(3) if g["counts"][c]]

        def need(p):
            cls = [(target[p][c] - cur[p][c]) / max(target[p][c], 1e-9) for c in present]
            img = (target_imgs[p] - cur_imgs[p]) / target_imgs[p]
            return ((sum(cls) / len(cls) if cls else 0.0) + img, target_imgs[p] - cur_imgs[p])

        p = max(PARTS, key=need)
        out[g["id"]] = p
        for c in range(3):
            cur[p][c] += g["counts"][c]
        cur_imgs[p] += g["n_pos"]
    return out


def assign_negative(groups: list[dict], rng: random.Random) -> dict[str, str]:
    n = sum(g["size"] for g in groups)
    target = {p: PART_RATIOS[p] * n for p in PARTS}
    cur = dict.fromkeys(PARTS, 0)
    rng.shuffle(groups)
    groups.sort(key=lambda g: -g["size"])
    out = {}
    for g in groups:
        p = max(PARTS, key=lambda p: ((target[p] - cur[p]) / target[p], target[p] - cur[p]))
        out[g["id"]] = p
        cur[p] += g["size"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rows = [r for r in read_csv(INTERIM / "index.csv") if r["keep"] == "1"]
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)

    pos_groups, neg_groups = [], []
    for gid, members in sorted(by_group.items()):
        pos = [m for m in members if m["subset"] == POSITIVE_SUBSET]
        g = {
            "id": gid,
            "source": members[0]["source"],
            "size": len(members),
            "n_pos": len(pos),
            "counts": [sum(int(m[k]) for m in pos) for k in CLASS_KEYS],
        }
        (pos_groups if pos else neg_groups).append(g)

    part_of = {}
    part_of.update(assign_positive(pos_groups, random.Random(args.seed)))
    for i, src in enumerate(sorted({g["source"] for g in neg_groups})):
        part_of.update(assign_negative([g for g in neg_groups if g["source"] == src], random.Random(args.seed + 1 + i)))

    out = [
        {
            "uid": r["uid"],
            "part": part_of[r["group"]],
            "role": "pos" if r["subset"] == POSITIVE_SUBSET else "neg",
            "source": r["source"],
            "group": r["group"],
        }
        for r in rows
    ]
    write_csv(INTERIM / "split.csv", out)

    index = {r["uid"]: r for r in rows}
    totals = [sum(int(index[o["uid"]][k]) for o in out) for k in CLASS_KEYS]
    report = {"semente": args.seed, "proporcoes": PART_RATIOS, "partes": {}}
    print(f"{'parte':6} {'c/ dano':>8} {'s/ dano':>8} " + " ".join(f"{n:>14}" for n in CLASS_NAMES.values()))
    for p in PARTS:
        part = [o for o in out if o["part"] == p]
        npos = sum(o["role"] == "pos" for o in part)
        counts = [sum(int(index[o["uid"]][k]) for o in part) for k in CLASS_KEYS]
        report["partes"][p] = {
            "imagens_com_dano": npos,
            "imagens_sem_dano": len(part) - npos,
            "sem_dano_por_fonte": {
                src: sum(o["source"] == src for o in part if o["role"] == "neg") for src in NEG_SOURCES
            },
            "caixas": dict(zip(CLASS_NAMES.values(), counts)),
        }
        cells = [f"{c:>6} ({c / t:5.1%})" if t else f"{c:>14}" for c, t in zip(counts, totals)]
        print(f"{p:6} {npos:>8} {len(part) - npos:>8} " + " ".join(cells))
    print("\nsem dano por fonte: " + " ".join(f"{src:>9}" for src in NEG_SOURCES))
    for p in PARTS:
        print(f"{p:6}" + " " * 13 + " ".join(f"{report['partes'][p]['sem_dano_por_fonte'][src]:>9}" for src in NEG_SOURCES))
    (INTERIM / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\ndivisão em {INTERIM / 'split.csv'}")


if __name__ == "__main__":
    main()
