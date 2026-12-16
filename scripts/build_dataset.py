"""Monta o dataset no formato do Ultralytics, com as listas da validação cruzada.

Estrutura gerada em data/containers/:
    images/all/<uid>.<ext>, labels/all/<uid>.txt   (rótulo vazio nas imagens sem dano)
    test.txt                 teste fixo, usado só no fim
    foldK.txt                validação do fold K (todas as suas imagens, com e sem dano)
    images/all/<uid>_augN.jpg  cópias aumentadas das imagens com dano dos folds (augment.py)
    cvK_<variante>.txt       treino do fold K: os outros 4 folds e suas cópias aumentadas,
                             com as negativas da variante
                             (só das fontes em TRAIN_NEG_SOURCES)
    trainval_<variante>.txt  treino final: os 5 folds, com as negativas da variante
    yamls/cvK_<variante>.yaml     treina em cvK_<variante>, valida em foldK
    yamls/final_<variante>.yaml   treina em trainval_<variante>
    sources.csv              fonte de cada imagem (dano, campo, web, catalogo, render3d)

As listas usam caminhos "./images/..." relativos à pasta do dataset, e o
`path` dos YAMLs é absoluto. Rode este script na máquina onde vai treinar.

Uso:
    python scripts/build_dataset.py
"""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from augment import augment_image
from common import (
    CLASS_NAMES,
    DATASET,
    FOLDS,
    INTERIM,
    N_AUG,
    N_FOLDS,
    NEG_VARIANTS,
    SEED,
    TRAIN_NEG_SOURCES,
    parse_label,
    read_csv,
    sample_negatives,
)


def write_yaml(path: Path, root: Path, train: str, val: str, note: str) -> None:
    cfg = {"path": str(root), "train": train, "val": val, "test": "test.txt", "names": CLASS_NAMES}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Gerado por scripts/build_dataset.py. {note}\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATASET)
    args = ap.parse_args()
    out = args.out.resolve()

    index = {r["uid"]: r for r in read_csv(INTERIM / "index.csv")}
    split = read_csv(INTERIM / "split.csv")

    for old in ("images", "labels", "yamls"):
        if (out / old).exists():
            shutil.rmtree(out / old)
    for old in out.glob("*.txt"):
        old.unlink()
    (out / "images/all").mkdir(parents=True)
    (out / "labels/all").mkdir(parents=True)

    rel, source = {}, {}
    pos, neg = defaultdict(list), defaultdict(list)  # parte -> caminhos
    aug = defaultdict(list)  # parte -> cópias aumentadas (só entram no treino)
    for s in split:
        r = index[s["uid"]]
        src = Path(r["image"])
        img = out / "images/all" / f"{s['uid']}{src.suffix.lower()}"
        shutil.copy2(src, img)
        boxes, _ = parse_label(Path(r["label"]) if r["label"] else None)
        if s["role"] == "neg":
            boxes = []  # imagem sem dano: rótulo vazio, mesmo se o original tiver lixo
        lines = "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes)
        (out / "labels/all" / f"{s['uid']}.txt").write_text(lines)
        rel[s["uid"]] = f"./images/all/{img.name}"
        source[rel[s["uid"]]] = s["source"]
        (pos if s["role"] == "pos" else neg)[s["part"]].append(rel[s["uid"]])

        # Cópias aumentadas só das imagens com dano dos folds (o teste nunca é treino).
        if s["role"] == "pos" and s["part"] != "test" and boxes:
            for n in range(N_AUG):
                name = f"{s['uid']}_aug{n}"
                new = augment_image(img, boxes, out / "images/all" / f"{name}.jpg", f"{SEED}-{s['uid']}-{n}")
                if new:
                    (out / "labels/all" / f"{name}.txt").write_text(
                        "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in new)
                    )
                    aug[s["part"]].append(f"./images/all/{name}.jpg")
                    source[f"./images/all/{name}.jpg"] = "dano_aug"

    def write_list(name: str, items: list[str]) -> None:
        (out / f"{name}.txt").write_text("\n".join(sorted(items)) + "\n")

    write_list("test", pos["test"] + neg["test"])
    for f in FOLDS:
        write_list(f, pos[f] + neg[f])

    print(f"{'treino':16} {'c/ dano':>8} {'(aument.)':>9} {'s/ dano':>8} {'fundo':>7}")
    # Conjuntos de treino: cada fold K deixado de fora, e o treino final (k = N_FOLDS).
    for k in range(N_FOLDS + 1):
        train_folds = [f for i, f in enumerate(FOLDS) if i != k]
        p = [x for f in train_folds for x in pos[f] + aug[f]]  # originais + cópias aumentadas
        n_aug = sum(len(aug[f]) for f in train_folds)
        n_pool = [x for f in train_folds for x in neg[f] if source[x] in TRAIN_NEG_SOURCES]
        for v, frac in NEG_VARIANTS.items():
            negs = sample_negatives(n_pool, len(p), frac, SEED + 100 + k)
            if k < N_FOLDS:
                name = f"cv{k}_{v}"
                write_yaml(out / "yamls" / f"{name}.yaml", out, f"{name}.txt", f"fold{k}.txt",
                           f"Validação cruzada: fold {k} fora do treino; variante {v}.")
            else:
                name = f"trainval_{v}"
                # O Ultralytics exige um conjunto de validação; no treino final ele só
                # roda na última época e não serve para escolher nada (usa-se o last.pt).
                write_yaml(out / "yamls" / f"final_{v}.yaml", out, f"{name}.txt", f"{name}.txt",
                           f"Treino final nos 5 folds; variante {v}. Avalie no teste com o last.pt.")
            write_list(name, p + negs)
            print(f"{name:16} {len(p):>8} {n_aug:>9} {len(negs):>8} {len(negs) / (len(p) + len(negs)):>7.1%}")

    with open(out / "sources.csv", "w") as fh:
        fh.write("imagem,fonte\n" + "".join(f"{Path(k).name},{v}\n" for k, v in sorted(source.items())))
    print(f"\ncópias aumentadas por imagem com dano: {N_AUG} ({sum(map(len, aug.values()))} no total)")
    print(f"negativas de treino só das fontes: {', '.join(TRAIN_NEG_SOURCES)}")
    print(f"teste: {len(pos['test'])} com dano + {len(neg['test'])} sem dano")
    for f in FOLDS:
        print(f"{f}: {len(pos[f])} com dano + {len(neg[f])} sem dano")
    print(f"dataset em {out}; YAMLs em {out / 'yamls'}")


if __name__ == "__main__":
    main()
