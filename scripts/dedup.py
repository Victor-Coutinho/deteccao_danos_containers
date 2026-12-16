"""Indexa as imagens e encontra duplicatas.

- Duplicata exata (mesmo md5): só a primeira cópia fica (keep=1). Se a mesma
  foto aparece com e sem dano, fica a versão com dano.
- Quase duplicata (hash perceptual, também contra a imagem espelhada): as fotos
  ficam no dataset, mas recebem o mesmo grupo. O split.py manda o grupo inteiro
  para a mesma parte, para a mesma foto não cair em treino e teste.

Saídas:
    data/interim/index.csv          uma linha por imagem
    data/interim/dedup_report.json  contagens e grupos para inspeção manual

Uso:
    python scripts/dedup.py [--threshold 6]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from common import (
    CLASS_KEYS,
    INTERIM,
    IMAGE_EXTS,
    POSITIVE_SUBSET,
    RAW,
    SOURCE_NAMES,
    SUBSETS,
    find_label,
    neg_source,
    parse_label,
    write_csv,
)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def check_source_names(folder: Path) -> None:
    """Confere a ordem das classes em algum data.yaml do Roboflow, se existir."""
    import yaml

    for y in folder.rglob("*.yaml"):
        names = (yaml.safe_load(y.read_text()) or {}).get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names and list(names) != list(SOURCE_NAMES):
            print(f"ATENÇÃO: {y} declara classes {names}, esperado {list(SOURCE_NAMES)}. Confira os IDs.")
        elif names:
            print(f"classes conferidas em {y.name}: {names}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=int, default=6, help="distância de Hamming máxima entre pHash de 64 bits")
    args = ap.parse_args()

    import imagehash
    import numpy as np
    from PIL import Image, ImageOps

    rows, warnings = [], {}
    for subset in SUBSETS:
        folder = RAW / subset
        if not folder.exists():
            raise SystemExit(f"{folder} não existe: rode scripts/download.py antes.")
        check_source_names(folder)
        imgs = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        print(f"[{subset}] {len(imgs)} imagens")
        for k, img in enumerate(imgs):
            uid = f"{subset}_{k:05d}"
            label = find_label(img)
            boxes, warn = parse_label(label)
            if label is None and subset == POSITIVE_SUBSET:
                warn.append("sem arquivo de rótulo")
            if subset != POSITIVE_SUBSET and boxes:
                warn.append(f"imagem sem dano com {len(boxes)} caixas")
            if subset == POSITIVE_SUBSET and not boxes:
                warn.append("imagem com dano sem caixas")
            if warn:
                warnings[uid] = warn
            with Image.open(img) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                ph = imagehash.phash(im)
                ph_flip = imagehash.phash(ImageOps.mirror(im))
            counts = [sum(1 for b in boxes if b[0] == c) for c in range(3)]
            rows.append(
                {
                    "uid": uid,
                    "subset": subset,
                    "source": "dano" if subset == POSITIVE_SUBSET else neg_source(img, w, h),
                    "image": str(img),
                    "label": str(label) if label else "",
                    "width": w,
                    "height": h,
                    "md5": hashlib.md5(img.read_bytes()).hexdigest(),
                    "phash": str(ph),
                    "phash_flip": str(ph_flip),
                    "n_boxes": len(boxes),
                    **dict(zip(CLASS_KEYS, counts)),
                }
            )

    n = len(rows)
    uf = UnionFind(n)

    # Duplicatas exatas: a primeira cópia com dano tem prioridade.
    keep = [1] * n
    by_md5 = defaultdict(list)
    for i, r in enumerate(rows):
        by_md5[r["md5"]].append(i)
    exact_groups = []
    for idxs in by_md5.values():
        if len(idxs) > 1:
            idxs = sorted(idxs, key=lambda i: (rows[i]["subset"] != POSITIVE_SUBSET, i))
            for i in idxs[1:]:
                keep[i] = 0
                uf.union(idxs[0], i)
            exact_groups.append([rows[i]["uid"] for i in idxs])
            labels = {(rows[i]["subset"], rows[i]["n_boxes"]) for i in idxs}
            if len(labels) > 1:
                warnings.setdefault(rows[idxs[0]]["uid"], []).append(
                    f"cópias idênticas com rótulos diferentes: {sorted(labels)}"
                )

    # Quase duplicatas: compara todos os pares, de forma vetorizada.
    def to_bits(hexes):
        raw = np.frombuffer(b"".join(bytes.fromhex(h) for h in hexes), dtype=np.uint8)
        return np.unpackbits(raw.reshape(len(hexes), -1), axis=1)

    a = to_bits([r["phash"] for r in rows])
    b = to_bits([r["phash_flip"] for r in rows])
    near_pairs = []
    for i in range(n):
        d = np.minimum((a[i] != a[i + 1 :]).sum(1), (a[i] != b[i + 1 :]).sum(1))
        for j in np.nonzero(d <= args.threshold)[0] + i + 1:
            if rows[i]["md5"] != rows[j]["md5"]:
                uf.union(i, int(j))
                near_pairs.append((rows[i]["uid"], rows[int(j)]["uid"], int(d[j - i - 1])))

    for i, r in enumerate(rows):
        r["group"] = rows[uf.find(i)]["uid"]
        r["keep"] = keep[i]
        r["warnings"] = " | ".join(warnings.get(r["uid"], []))

    members = defaultdict(list)
    for r in rows:
        members[r["group"]].append(r["uid"])
    multi = {g: m for g, m in members.items() if len(m) > 1}
    mixed = [g for g, m in multi.items() if len({u.rsplit("_", 1)[0] for u in m}) > 1]

    write_csv(INTERIM / "index.csv", rows)
    report = {
        "imagens": n,
        "por_subconjunto": {s: sum(r["subset"] == s for r in rows) for s in SUBSETS},
        "limiar_hamming": args.threshold,
        "copias_exatas_removidas": n - sum(keep),
        "grupos_exatos": exact_groups,
        "pares_quase_duplicados": len(near_pairs),
        "grupos_com_mais_de_uma_imagem": len(multi),
        "grupos_misturando_com_e_sem_dano": mixed,
        "imagens_com_aviso": len(warnings),
        "avisos": warnings,
        "grupos": multi,
        "pares": near_pairs,
    }
    (INTERIM / "dedup_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\nimagens indexadas: {n}")
    print(f"cópias exatas removidas: {n - sum(keep)}")
    print(f"pares quase duplicados (Hamming <= {args.threshold}): {len(near_pairs)}")
    print(f"grupos com mais de uma imagem: {len(multi)} ({len(mixed)} misturam com e sem dano)")
    print(f"imagens com aviso: {len(warnings)}")
    print(f"índice em {INTERIM / 'index.csv'}; detalhes em {INTERIM / 'dedup_report.json'}")
    if near_pairs:
        print("Inspecione alguns pares do relatório: se forem fotos diferentes, baixe o --threshold.")


if __name__ == "__main__":
    main()
