"""Figuras "RT-DETR sem NMS × com NMS" a partir de um predicoes.json (sem GPU).

Gera em --out:
  nms_metricas.png          precisão, revocação e F1 (todas as classes) por limiar, sem e com NMS
  nms_exemplo_<img>.png     GT | sem NMS | com NMS, no limiar escolhido (imagens com mais duplicatas)
  nms_resumo.md             tabela da comparação
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from common import DATASET
from slides_limiares import (CLASS_COLORS, TEXT, TEXT2, draw, gt_xyxy, load_list, match, metrics, nms,
                             overlap_stats)
import matplotlib.patches as patches
from common import CLASS_NAMES, read_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", type=Path, default=DATASET / "test.txt")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.25, 0.30, 0.35])
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--show-conf", type=float, default=0.25, help="limiar das figuras de exemplo")
    ap.add_argument("--n", type=int, default=4, help="quantas imagens de exemplo")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ths = sorted(args.thresholds)

    images = [str(p) for p in load_list(args.list)]
    raw = json.loads(args.preds.read_text())
    by_name = {Path(k).name: v for k, v in raw.items()}  # caminhos do Colab -> locais
    preds = {i: by_name[Path(i).name] for i in images}
    preds_nms = {i: nms(v, args.nms) for i, v in preds.items()}
    sizes = {i: ImageOps.exif_transpose(Image.open(i)).size for i in images}
    gts = {i: gt_xyxy(Path(i), *sizes[i]) for i in images}
    src_file = DATASET / "sources.csv"
    sources = {r["imagem"].rsplit(".", 1)[0]: r["fonte"] for r in read_csv(src_file)}

    res = {}
    for name, p in (("sem NMS", preds), (f"com NMS (IoU {args.nms})", preds_nms)):
        rows = metrics(images, gts, p, ths, sources)
        res[name] = {t: next(r for r in rows if r["classe"] == "todas" and r["limiar"] == t) for t in ths}
        res[name + "_dup"] = {t: overlap_stats(p, t) for t in ths}

    names = [k for k in res if not k.endswith("_dup")]
    cols = ("#84b9f3", "#1b64be")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    w = 0.38
    for ax, key, title in zip(axes, ("precisao", "revocacao", "F1"), ("Precisão", "Revocação", "F1")):
        for k, (name, col) in enumerate(zip(names, cols)):
            xs = [i + (k - 0.5) * w for i in range(len(ths))]
            ys = [res[name][t][key] for t in ths]
            ax.bar(xs, ys, width=w - 0.03, color=col, label=name)
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.01, f"{y:.2f}", ha="center", fontsize=10, color=TEXT)
        ax.set_xticks(range(len(ths)), [f"conf ≥ {t:.2f}" for t in ths])
        ax.set_ylim(0, 0.8)
        ax.set_title(title, loc="left", fontweight="bold", color=TEXT)
        ax.yaxis.grid(True, color="#eeeeee")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=12)
    d = res["sem NMS_dup"][ths[0]]
    fig.text(0.01, 0.075, f"Teste, todas as classes. Sem NMS, {d['duplicadas_mesma_classe'] / d['predicoes']:.0%} das caixas "
             f"com conf ≥ {ths[0]} são duplicatas (IoU ≥ 0,5 com outra da mesma classe, mais confiante).",
             fontsize=10, color=TEXT2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(args.out / "nms_metricas.png", dpi=130)
    plt.close(fig)

    md = [f"# RT-DETR sem NMS × com NMS (IoU {args.nms}), teste, todas as classes", "",
          "| Limiar | Variante | Caixas previstas | Duplicadas | Precisão | Revocação | F1 | TP | FP |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in ths:
        for name in names:
            r, dd = res[name][t], res[name + "_dup"][t]
            md.append(f"| {t:.2f} | {name} | {dd['predicoes']} | {dd['duplicadas_mesma_classe']} | {r['precisao']:.3f} | "
                      f"{r['revocacao']:.3f} | {r['F1']:.3f} | {r['TP']} | {r['FP']} |")
    (args.out / "nms_resumo.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    t = args.show_conf
    def n_dup(i):
        return overlap_stats({i: preds[i]}, t)["duplicadas_mesma_classe"]
    pos = sorted([i for i in images if gts[i]], key=lambda i: -n_dup(i))[: args.n]
    legend = [patches.Patch(color=CLASS_COLORS[c], label=n) for c, n in CLASS_NAMES.items()]
    legend += [plt.Line2D([], [], color=TEXT, lw=2, label="acerto"), plt.Line2D([], [], color=TEXT, lw=2, ls="--", label="erro (FP)")]
    for i in pos:
        im = ImageOps.exif_transpose(Image.open(i)).convert("RGB")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))
        draw(axes[0], im, gts[i], f"GT: {len(gts[i])} caixas")
        for ax, (lab, p) in zip(axes[1:], (("sem NMS", preds[i]), ("com NMS", preds_nms[i]))):
            pr = [q for q in p if q[5] >= t]
            ok = match(gts[i], pr)
            draw(ax, im, pr, f"{lab} (conf ≥ {t:.2f}): {len(pr)} caixas, {sum(ok)} acertos", ok)
        fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 0.93), w_pad=2)
        fig.savefig(args.out / f"nms_exemplo_{Path(i).stem}.png", dpi=120)
        plt.close(fig)
    print("figuras em", args.out)


if __name__ == "__main__":
    main()
