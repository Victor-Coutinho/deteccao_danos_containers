"""Figuras GT × predição para os slides.

Para uma amostra do teste (algumas imagens de cada classe e algumas sem dano),
desenha lado a lado as caixas anotadas (GT) e as previstas pelo modelo.
Salva uma figura por imagem e um painel por classe.

Exemplo:
    python scripts/compare_gt_pred.py --weights runs/.../last.pt --out runs/.../gt_vs_pred
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from common import CLASS_NAMES, DATASET, SEED, find_label, parse_label
from hparams import FIXED

COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}  # amassado azul, furo laranja, ferrugem verde-água (iguais às figuras do dataset)


def load_list(list_file: Path) -> list[Path]:
    root = list_file.parent
    return [(root / line.strip()).resolve() for line in list_file.read_text().split() if line.strip()]


def gt_boxes(img: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    boxes, _ = parse_label(find_label(img))
    return [(c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)
            for c, xc, yc, bw, bh in boxes]


def draw(ax, im, boxes, title, scores=None) -> None:
    ax.imshow(im)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    lw = 2.0  # em pontos da figura (não pixels da imagem)
    for i, (c, x1, y1, x2, y2) in enumerate(boxes):
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=COLORS[c], lw=lw))
        txt = CLASS_NAMES[c] + (f" {scores[i]:.2f}" if scores is not None else "")
        ax.text(x1, y1, txt, fontsize=8, color="white", va="bottom",
                bbox=dict(facecolor=COLORS[c], edgecolor="none", pad=1, alpha=0.85))


def pick_sample(images: list[Path], per_class: int, n_neg: int, seed: int) -> dict[str, list[Path]]:
    """Escolhe imagens por classe (sem repetir) e algumas sem dano."""
    rng = random.Random(seed)
    by_class = {c: [] for c in CLASS_NAMES}
    negatives = []
    for img in images:
        boxes, _ = parse_label(find_label(img))
        classes = {b[0] for b in boxes}
        if not classes:
            negatives.append(img)
        for c in classes:
            by_class[c].append(img)
    chosen, used = {}, set()
    for c in sorted(by_class, key=lambda k: len(by_class[k])):  # classe mais rara primeiro
        pool = [p for p in by_class[c] if p not in used]
        rng.shuffle(pool)
        chosen[CLASS_NAMES[c]] = pool[:per_class]
        used.update(pool[:per_class])
    rng.shuffle(negatives)
    chosen["sem_dano"] = negatives[:n_neg]
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--list", type=Path, default=DATASET / "test.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.25, help="confiança mínima das predições desenhadas")
    ap.add_argument("--imgsz", type=int, default=FIXED["imgsz"])
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--neg", type=int, default=3, help="imagens sem dano (mostram falsos positivos)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    from ultralytics import RTDETR

    model = RTDETR(args.weights)
    sample = pick_sample(load_list(args.list), args.per_class, args.neg, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    for group, imgs in sample.items():
        if not imgs:
            continue
        fig_g, axes_g = plt.subplots(len(imgs), 2, figsize=(11, 4.6 * len(imgs)), squeeze=False)
        for row, img in enumerate(imgs):
            im = ImageOps.exif_transpose(Image.open(img)).convert("RGB")
            gt = gt_boxes(img, im.width, im.height)
            # uma imagem por vez: evita picos de memória na GPU
            r = model.predict(str(img), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            pred = [(int(c), *map(float, xyxy)) for c, xyxy in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
            scores = r.boxes.conf.tolist()

            fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
            for axs in (axes, axes_g[row]):
                draw(axs[0], im, gt, f"GT ({len(gt)} caixas)")
                draw(axs[1], im, pred, f"Predição ({len(pred)} caixas, conf ≥ {args.conf})", scores)
            fig.tight_layout()
            fig.savefig(args.out / f"{group}_{img.stem}.png", dpi=130)
            plt.close(fig)
        fig_g.suptitle(f"GT × predição — {group}", fontsize=14)
        fig_g.tight_layout()
        fig_g.savefig(args.out / f"painel_{group}.png", dpi=110)
        plt.close(fig_g)
        print(f"{group}: {len(imgs)} imagens")

    # legenda de cores, para pôr no slide
    fig, ax = plt.subplots(figsize=(4, 0.6))
    ax.axis("off")
    ax.legend(handles=[patches.Patch(color=COLORS[c], label=n) for c, n in CLASS_NAMES.items()],
              loc="center", ncol=3, frameon=False)
    fig.savefig(args.out / "legenda.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figuras em", args.out)


if __name__ == "__main__":
    main()
