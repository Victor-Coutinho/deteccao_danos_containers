"""Figuras e números do dataset para a apresentação (não precisa de GPU nem do modelo).

Gera em --out:
  01_exemplos_com_dano.png        imagens com dano e as caixas anotadas, por classe
  02_sem_dano_por_fonte.png       imagens sem dano de cada fonte (campo, catálogo, render 3D, web)
  03_composicao_dataset.png       imagens por tipo/fonte e caixas por classe
  04_quase_duplicatas.png         pares de fotos quase iguais encontrados na limpeza
  05_divisao_treino_teste.png     imagens de treino e de teste
  06_treino_antes_depois_aug.png  treino antes e depois do augmentation, e negativas usadas
  07_exemplos_augmentation.png    imagem original e as 2 cópias aumentadas
  numeros_dataset.md              todos os números em tabelas
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from common import CLASS_NAMES, DATASET, INTERIM, SEED, find_label, parse_label, read_csv

# Paleta categórica validada (skill dataviz, slots 1 a 3): a mesma cor segue a classe em todas as figuras.
CLASS_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
NEUTRAL = "#8c8c8c"
SEQ = ("#84b9f3", "#1b64be")  # antes / depois (mesma matiz, claro -> escuro)
TEXT, TEXT2 = "#191919", "#666666"
SOURCE_LABEL = {"campo": "campo (fotos reais)", "catalogo": "catálogo", "render3d": "render 3D", "web": "web"}
SOURCE_ORDER = ("campo", "catalogo", "render3d", "web")

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})


def open_img(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def draw_boxes(ax, im: Image.Image, boxes) -> None:
    ax.imshow(im)
    ax.axis("off")
    lw = 2.0  # em pontos da figura (não pixels da imagem)
    for c, xc, yc, w, h in boxes:
        x1, y1 = (xc - w / 2) * im.width, (yc - h / 2) * im.height
        ax.add_patch(patches.Rectangle((x1, y1), w * im.width, h * im.height, fill=False, ec=CLASS_COLORS[c], lw=lw))


def class_legend(fig, y=0.005) -> None:
    fig.legend(handles=[patches.Patch(color=CLASS_COLORS[c], label=n) for c, n in CLASS_NAMES.items()],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, y), fontsize=13)


def hbar(ax, labels, values, colors, title, fmt="{:d}") -> None:
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.6, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.set_title(title, loc="left")
    ax.xaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    top = max(values)
    for yi, v in zip(y, values):
        ax.text(v + top * 0.01, yi, fmt.format(v), va="center", color=TEXT, fontsize=12)
    ax.set_xlim(0, top * 1.15)


def list_stems(path: Path) -> list[str]:
    return [l.strip().rsplit("/", 1)[-1].rsplit(".", 1)[0] for l in path.read_text().split() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", default="neg10", help="variante de negativas do treino final")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    index = read_csv(INTERIM / "index.csv")
    kept = [r for r in index if r["keep"] == "1"]
    split = {r["uid"]: r for r in read_csv(INTERIM / "split.csv")}
    dedup = json.loads((INTERIM / "dedup_report.json").read_text())
    by_uid = {r["uid"]: r for r in index}
    img_dir = DATASET / "images" / "all"
    lab_dir = DATASET / "labels" / "all"

    def img_path(uid: str) -> Path:
        return next(img_dir.glob(f"{uid}.*"))

    def boxes_of(uid: str):
        return parse_label(lab_dir / f"{uid}.txt")[0]

    pos = [r for r in kept if r["source"] == "dano"]
    neg = [r for r in kept if r["source"] != "dano"]
    neg_by_src = collections.Counter(r["source"] for r in neg)
    box_count = {c: sum(int(r[f"n_{n}"]) for r in kept) for c, n in CLASS_NAMES.items()}

    # 01: exemplos com dano, por classe (imagens em que a classe é a maioria das caixas)
    n_cols = 4
    fig, axes = plt.subplots(3, n_cols, figsize=(4 * n_cols, 12.5))
    used = set()
    for row, (c, name) in enumerate(CLASS_NAMES.items()):
        cands = [r["uid"] for r in pos if int(r[f"n_{name}"]) > 0
                 and int(r[f"n_{name}"]) >= 0.6 * int(r["n_boxes"]) and r["uid"] not in used]
        rng.shuffle(cands)
        for col, uid in enumerate(cands[:n_cols]):
            used.add(uid)
            draw_boxes(axes[row, col], open_img(img_path(uid)), boxes_of(uid))
        axes[row, 0].text(-0.06, 0.5, name, transform=axes[row, 0].transAxes, rotation=90, va="center",
                          ha="right", fontsize=16, fontweight="bold", color=TEXT)
    fig.suptitle("Imagens com dano e caixas anotadas (GT)", fontsize=18, fontweight="bold", color=TEXT)
    class_legend(fig)
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.97))
    fig.savefig(out / "01_exemplos_com_dano.png", dpi=110)
    plt.close(fig)

    # 02: sem dano por fonte
    fig, axes = plt.subplots(4, n_cols, figsize=(4 * n_cols, 13))
    for row, src in enumerate(SOURCE_ORDER):
        cands = [r for r in neg if r["source"] == src]
        rng.shuffle(cands)
        for col in range(n_cols):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(cands):
                ax.imshow(open_img(Path(cands[col]["image"])))
        axes[row, 0].text(-0.06, 0.5, f"{SOURCE_LABEL[src]}\n{neg_by_src[src]} imagens", transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="right", fontsize=14, fontweight="bold", color=TEXT)
    fig.suptitle("Imagens sem dano: quatro origens diferentes", fontsize=18, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    fig.savefig(out / "02_sem_dano_por_fonte.png", dpi=110)
    plt.close(fig)

    # 03: composição
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    labels = ["com dano"] + [f"sem dano: {SOURCE_LABEL[s]}" for s in SOURCE_ORDER]
    values = [len(pos)] + [neg_by_src[s] for s in SOURCE_ORDER]
    hbar(a1, labels, values, ["#257de0"] + [NEUTRAL] * 4, f"Imagens após a limpeza ({len(kept)})")
    hbar(a2, list(CLASS_NAMES.values()), [box_count[c] for c in CLASS_NAMES], [CLASS_COLORS[c] for c in CLASS_NAMES],
         f"Caixas anotadas por classe ({sum(box_count.values())})")
    fig.text(0.01, 0.01, f"{len(index)} imagens baixadas; {len(index) - len(kept)} cópias exatas removidas "
             f"(todas entre as sem dano).", color=TEXT2, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "03_composicao_dataset.png", dpi=130)
    plt.close(fig)

    # 04: quase duplicatas
    pares = [p for p in dedup.get("pares", []) if by_uid[p[0]]["source"] == "dano" or by_uid[p[1]]["source"] == "dano"]
    pares = pares or dedup.get("pares", [])
    sample = random.Random(SEED).sample(pares, min(3, len(pares)))
    fig, axes = plt.subplots(len(sample), 2, figsize=(9, 3.8 * len(sample)), squeeze=False)
    for i, (a, b, d) in enumerate(sample):
        for j, u in enumerate((a, b)):
            r = by_uid[u]
            im = open_img(Path(r["image"]))
            axes[i, j].imshow(im)
            axes[i, j].axis("off")
            axes[i, j].set_title(f"{im.width}×{im.height}" + ("" if j == 0 else f"  (distância pHash {d})"),
                                 fontsize=11, fontweight="normal", color=TEXT2)
    fig.suptitle(f"Quase duplicatas: {dedup['pares_quase_duplicados']} pares\n"
                 "(redimensionadas ou espelhadas; ficam sempre na mesma parte da divisão)",
                 fontsize=14, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "04_quase_duplicatas.png", dpi=110)
    plt.close(fig)

    # 05: divisão treino/teste (imagens originais, antes do augmentation)
    parts = collections.Counter(("teste" if s["part"] == "test" else "treino (5 folds)", s["role"]) for s in split.values())
    fig, ax = plt.subplots(figsize=(9, 4))
    groups = ["treino (5 folds)", "teste"]
    x = range(len(groups))
    w = 0.36
    for k, (role, lab, col) in enumerate([("pos", "com dano", "#257de0"), ("neg", "sem dano", NEUTRAL)]):
        vals = [parts[(g, role)] for g in groups]
        xs = [i + (k - 0.5) * w for i in x]
        ax.bar(xs, vals, width=w - 0.03, color=col, label=lab)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 8, str(v), ha="center", color=TEXT)
    ax.set_xticks(list(x), groups)
    ax.set_title("Divisão (semente 42): teste fixo de 15%, separado antes de tudo", loc="left")
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "05_divisao_treino_teste.png", dpi=130)
    plt.close(fig)

    # 06: treino final antes e depois do augmentation
    train_list = DATASET / f"trainval_{args.variant}.txt"
    stems = list_stems(train_list)
    n_aug = sum("_aug" in s for s in stems)
    n_neg = sum(split.get(s, {}).get("role") == "neg" for s in stems)
    n_orig = len(stems) - n_aug - n_neg
    boxes_before = collections.Counter()
    boxes_after = collections.Counter()
    for s in stems:
        for b in boxes_of(s):
            boxes_after[b[0]] += 1
            if "_aug" not in s:
                boxes_before[b[0]] += 1
    neg_pool = collections.Counter(r["source"] for r in split.values() if r["role"] == "neg" and r["part"] != "test")
    neg_used = collections.Counter(split[s]["source"] for s in stems if split.get(s, {}).get("role") == "neg")

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    cats = ["antes", "depois"]
    segs = [("com dano (originais)", [n_orig, n_orig], "#257de0"),
            ("cópias aumentadas", [0, n_aug], "#84b9f3"),
            ("sem dano (campo)", [n_neg, n_neg], NEUTRAL)]
    bottom = [0, 0]
    for lab, vals, col in segs:
        a1.bar(cats, vals, bottom=bottom, color=col, label=lab, width=0.55, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            if v:
                a1.text(i, bottom[i] + v / 2, str(v), ha="center", va="center", color="white" if col != "#84b9f3" else TEXT, fontsize=12)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, t in enumerate(bottom):
        a1.text(i, t + 15, f"total {t}", ha="center", color=TEXT, fontweight="bold")
    a1.set_title("Imagens de treino", loc="left")
    a1.legend(frameon=False, fontsize=10, loc="upper left")
    a1.set_ylim(0, max(bottom) * 1.25)
    a1.yaxis.grid(True, color="#eeeeee")
    a1.set_axisbelow(True)

    x = range(3)
    for k, (lab, cnt, col) in enumerate([("antes", boxes_before, SEQ[0]), ("depois", boxes_after, SEQ[1])]):
        xs = [i + (k - 0.5) * w for i in x]
        vals = [cnt[c] for c in CLASS_NAMES]
        a2.bar(xs, vals, width=w - 0.03, color=col, label=lab)
        for xi, v in zip(xs, vals):
            a2.text(xi, v + 40, str(v), ha="center", color=TEXT, fontsize=11)
    a2.set_xticks(list(x), list(CLASS_NAMES.values()))
    a2.set_title("Caixas de treino por classe", loc="left")
    a2.legend(frameon=False)
    a2.yaxis.grid(True, color="#eeeeee")
    a2.set_axisbelow(True)

    for k, (lab, cnt, col) in enumerate([("disponíveis no treino", neg_pool, SEQ[0]), ("usadas", neg_used, SEQ[1])]):
        xs = [i + (k - 0.5) * w for i in range(4)]
        vals = [cnt[s] for s in SOURCE_ORDER]
        a3.bar(xs, vals, width=w - 0.03, color=col, label=lab)
        for xi, v in zip(xs, vals):
            a3.text(xi, v + 4, str(v), ha="center", color=TEXT, fontsize=11)
    a3.set_xticks(range(4), [SOURCE_LABEL[s].split(" (")[0] for s in SOURCE_ORDER])
    a3.set_title("Imagens sem dano: disponíveis × usadas", loc="left")
    a3.legend(frameon=False)
    a3.yaxis.grid(True, color="#eeeeee")
    a3.set_axisbelow(True)
    fig.text(0.01, 0.01, f"Treino final ({train_list.name}): sem dano = {n_neg / len(stems):.0%} das imagens, só da fonte "
             "campo. O teste mantém todas as fontes.", color=TEXT2, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "06_treino_antes_depois_aug.png", dpi=130)
    plt.close(fig)

    # 07: exemplos de augmentation
    aug_bases = sorted({s.split("_aug")[0] for s in stems if "_aug" in s})
    ex = random.Random(SEED + 1).sample(aug_bases, 3)
    fig, axes = plt.subplots(3, 3, figsize=(13, 12.5))
    for i, base in enumerate(ex):
        for j, uid in enumerate([base, f"{base}_aug0", f"{base}_aug1"]):
            draw_boxes(axes[i, j], open_img(img_path(uid)), boxes_of(uid))
            if i == 0:
                axes[i, j].set_title("original" if j == 0 else f"cópia aumentada {j}", fontsize=14, color=TEXT)
    fig.suptitle("Augmentation offline: recorte com zoom, espelhamento, brilho, contraste, cor e desfoque",
                 fontsize=15, fontweight="bold", color=TEXT)
    class_legend(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out / "07_exemplos_augmentation.png", dpi=110)
    plt.close(fig)

    # números
    test_split = collections.Counter(s["source"] for s in split.values() if s["part"] == "test")
    md = [
        "# Números do dataset", "",
        "## Limpeza", "",
        "| Item | Imagens |", "|---|---|",
        f"| baixadas | {len(index)} |",
        f"| cópias exatas removidas (todas sem dano) | {len(index) - len(kept)} |",
        f"| após a limpeza | {len(kept)} |",
        f"| com dano | {len(pos)} |",
        f"| sem dano | {len(neg)} |",
        f"| pares quase duplicados (mantidos, na mesma parte da divisão) | {dedup['pares_quase_duplicados']} |", "",
        "## Sem dano por fonte", "",
        "| Fonte | Total | Disponíveis no treino | Usadas no treino final | No teste |", "|---|---|---|---|---|",
        *[f"| {SOURCE_LABEL[s]} | {neg_by_src[s]} | {neg_pool[s]} | {neg_used[s]} | {test_split[s]} |" for s in SOURCE_ORDER], "",
        "## Caixas anotadas por classe (todas as imagens)", "",
        "| Classe | Caixas |", "|---|---|",
        *[f"| {n} | {box_count[c]} |" for c, n in CLASS_NAMES.items()],
        f"| total | {sum(box_count.values())} |", "",
        f"## Treino final ({train_list.name})", "",
        "| | Antes do augmentation | Depois |", "|---|---|---|",
        f"| imagens com dano | {n_orig} | {n_orig + n_aug} ({n_orig} originais + {n_aug} cópias) |",
        f"| imagens sem dano (campo) | {n_neg} | {n_neg} |",
        f"| total de imagens | {n_orig + n_neg} | {len(stems)} |",
        *[f"| caixas de {n} | {boxes_before[c]} | {boxes_after[c]} |" for c, n in CLASS_NAMES.items()], "",
        "As cópias aumentadas saem só das imagens com dano do treino; o teste nunca é aumentado.", "",
        "## Teste", "",
        f"| com dano | {test_split['dano']} |", "|---|---|",
        *[f"| sem dano, {SOURCE_LABEL[s]} | {test_split[s]} |" for s in SOURCE_ORDER],
    ]
    (out / "numeros_dataset.md").write_text("\n".join(md) + "\n")
    print("figuras e números em", out)


if __name__ == "__main__":
    main()
