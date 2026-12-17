"""Comparação de limiares de confiança no teste: métricas e figuras GT × predição lado a lado.

O modelo prevê cada imagem do teste uma vez (com o menor limiar); os limiares maiores só filtram
essas predições. Não há retreino: o AP não depende do limiar, mas precisão, revocação, F1 e os
falsos positivos nas imagens sem dano dependem.

Uma predição conta como acerto (TP) se tiver IoU >= 0,5 com uma caixa anotada da mesma classe
ainda não usada (as mais confiantes casam primeiro); senão é falso positivo (FP).

Gera em --out:
  metricas_por_limiar.csv / .md   precisão, revocação, F1, TP, FP, FN por classe e limiar; FP nas imagens sem dano
  grafico_limiares.png            as métricas por limiar
  comparacao_<grupo>_<img>.png    GT | limiar 1 | limiar 2 | limiar 3, por imagem
  painel_<grupo>.png              as mesmas comparações empilhadas, por classe e sem dano
  predicoes.json                  predições brutas (para refazer sem a GPU)

Exemplo (Colab):
    python scripts/slides_limiares.py --weights .../last.pt --out .../limiares --thresholds 0.25 0.30 0.35
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from common import CLASS_NAMES, DATASET, SEED, find_label, parse_label, read_csv
from hparams import FIXED

CLASS_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}  # mesmas cores das figuras do dataset
TEXT, TEXT2 = "#191919", "#666666"
IOU_TP = 0.5


def load_list(list_file: Path) -> list[Path]:
    return [(list_file.parent / l.strip()).resolve() for l in list_file.read_text().split() if l.strip()]


def gt_xyxy(img: Path, w: int, h: int) -> list[tuple]:
    boxes, _ = parse_label(find_label(img))
    return [(c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h) for c, xc, yc, bw, bh in boxes]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt: list[tuple], pred: list[tuple]) -> list[bool]:
    """Para cada predição (c, x1, y1, x2, y2, conf), diz se é acerto."""
    used = set()
    ok = [False] * len(pred)
    for i in sorted(range(len(pred)), key=lambda k: -pred[k][5]):
        c, box = pred[i][0], pred[i][1:5]
        best, best_j = IOU_TP, None
        for j, g in enumerate(gt):
            if j in used or g[0] != c:
                continue
            v = iou(box, g[1:5])
            if v >= best:
                best, best_j = v, j
        if best_j is not None:
            used.add(best_j)
            ok[i] = True
    return ok


def predict_all(weights: str, images: list[Path], conf: float, imgsz: int) -> dict:
    from ultralytics import RTDETR

    model = RTDETR(weights)
    preds = {}
    for k, img in enumerate(images, 1):
        r = model.predict(str(img), conf=conf, imgsz=imgsz, verbose=False)[0]
        preds[str(img)] = [(int(c), *map(float, xyxy), float(s))
                           for c, xyxy, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        if k % 25 == 0:
            print(f"  {k}/{len(images)} imagens")
    return preds


def nms(pred: list, iou_thr: float, agnostic: bool = False) -> list:
    """NMS clássico (pós-processamento opcional; o RT-DETR original não usa)."""
    keep = []
    for p in sorted(pred, key=lambda q: -q[5]):
        if all(iou(p[1:5], k[1:5]) < iou_thr for k in keep if agnostic or k[0] == p[0]):
            keep.append(p)
    return keep


def overlap_stats(preds: dict, t: float) -> dict:
    """Quantas predições (conf >= t) se sobrepõem (IoU >= 0,5) a outra mais confiante."""
    n = dup_same = dup_other = 0
    for pr in preds.values():
        pr = sorted([p for p in pr if p[5] >= t], key=lambda q: -q[5])
        for i, p in enumerate(pr):
            n += 1
            higher = pr[:i]
            if any(q[0] == p[0] and iou(p[1:5], q[1:5]) >= 0.5 for q in higher):
                dup_same += 1
            elif any(q[0] != p[0] and iou(p[1:5], q[1:5]) >= 0.5 for q in higher):
                dup_other += 1
    return {"predicoes": n, "duplicadas_mesma_classe": dup_same, "sobrepostas_outra_classe": dup_other}


def metrics(images, gts, preds, thresholds, sources) -> list[dict]:
    rows = []
    for t in thresholds:
        tp = {c: 0 for c in CLASS_NAMES}
        fp = {c: 0 for c in CLASS_NAMES}
        n_gt = {c: 0 for c in CLASS_NAMES}
        neg_imgs = neg_with_fp = neg_fp = 0
        neg_src = {}
        for img in images:
            gt, pr = gts[img], [p for p in preds[img] if p[5] >= t]
            for g in gt:
                n_gt[g[0]] += 1
            for p, ok in zip(pr, match(gt, pr)):
                (tp if ok else fp)[p[0]] += 1
            if not gt:
                neg_imgs += 1
                neg_fp += len(pr)
                neg_with_fp += bool(pr)
                s = sources.get(Path(img).stem, "?")
                a, b = neg_src.get(s, (0, 0))
                neg_src[s] = (a + 1, b + bool(pr))
        for c in [*CLASS_NAMES, "todas"]:
            T = sum(tp.values()) if c == "todas" else tp[c]
            F = sum(fp.values()) if c == "todas" else fp[c]
            G = sum(n_gt.values()) if c == "todas" else n_gt[c]
            p = T / (T + F) if T + F else 0.0
            r = T / G if G else 0.0
            rows.append({"limiar": t, "classe": CLASS_NAMES.get(c, c), "precisao": p, "revocacao": r,
                         "F1": 2 * p * r / (p + r) if p + r else 0.0, "TP": T, "FP": F, "FN": G - T, "caixas_GT": G})
        rows.append({"limiar": t, "classe": "sobreposicao", **overlap_stats(preds, t)})
        rows.append({"limiar": t, "classe": "sem_dano", "imagens": neg_imgs, "imagens_com_fp": neg_with_fp,
                     "taxa_imagens_com_fp": neg_with_fp / neg_imgs if neg_imgs else 0.0,
                     "fp_por_imagem": neg_fp / neg_imgs if neg_imgs else 0.0,
                     **{f"taxa_fp_{s}": b / a for s, (a, b) in sorted(neg_src.items())}})
    return rows


def plot_metrics(rows, thresholds, out: Path) -> None:
    cls_rows = [r for r in rows if r["classe"] not in ("sem_dano", "sobreposicao")]
    neg_rows = [r for r in rows if r["classe"] == "sem_dano"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    series = [(n, CLASS_COLORS[c], "-") for c, n in CLASS_NAMES.items()] + [("todas", TEXT, "--")]
    for ax, key, title in zip(axes, ("precisao", "revocacao", "F1"), ("Precisão", "Revocação", "F1")):
        for name, col, ls in series:
            ys = [next(r[key] for r in cls_rows if r["classe"] == name and r["limiar"] == t) for t in thresholds]
            ax.plot(thresholds, ys, ls, color=col, lw=2, marker="o", ms=8, label=name)
            if name == "todas":  # só a média rotulada; as classes ficam na legenda e na tabela
                for t, y in zip(thresholds, ys):
                    ax.annotate(f"{y:.2f}", (t, y), xytext=(0, 9), textcoords="offset points", ha="center",
                                fontsize=10, color=TEXT, fontweight="bold")
        ax.set_title(title, loc="left", fontweight="bold", color=TEXT)
        ax.set_xticks(thresholds, [f"{t:.2f}" for t in thresholds])
        ax.set_xlabel("limiar de confiança", color=TEXT2)
        ax.set_ylim(0, 1)
        ax.set_xlim(thresholds[0] - 0.01, thresholds[-1] + 0.025)
        ax.yaxis.grid(True, color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=11,
               bbox_to_anchor=(0.37, 0.0))
    ax = axes[3]
    ys = [r["taxa_imagens_com_fp"] for r in neg_rows]
    ax.bar([f"{t:.2f}" for t in thresholds], ys, color="#8c8c8c", width=0.55)
    for i, (y, r) in enumerate(zip(ys, neg_rows)):
        ax.text(i, y + 0.02, f"{y:.0%}\n({r['fp_por_imagem']:.1f} FP/img)", ha="center", fontsize=10, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_title("Imagens sem dano com falso positivo", loc="left", fontweight="bold", color=TEXT)
    ax.set_xlabel("limiar de confiança", color=TEXT2)
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.075, f"Teste ({neg_rows[0]['imagens']} imagens sem dano). Acerto = IoU ≥ {IOU_TP} com caixa da mesma "
             "classe. O AP não muda com o limiar.", fontsize=10, color=TEXT2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(out / "grafico_limiares.png", dpi=130)
    plt.close(fig)


def draw(ax, im, boxes, title, ok=None) -> None:
    ax.imshow(im)
    ax.axis("off")
    ax.set_title(title, fontsize=11, color=TEXT, pad=16)  # espaço para os rótulos de confiança acima das caixas
    for i, b in enumerate(boxes):
        c, x1, y1, x2, y2 = b[:5]
        wrong = ok is not None and not ok[i]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=CLASS_COLORS[c], lw=2,
                                       ls="--" if wrong else "-"))
        if len(b) > 5:
            ax.text(x1, y1, f"{b[5]:.2f}", fontsize=7, color="white", va="bottom",
                    bbox=dict(facecolor=CLASS_COLORS[c], edgecolor="none", pad=1, alpha=0.85))


def pick(images, gts, preds, sources, per_class, n_neg, seed) -> dict[str, list[str]]:
    rng = random.Random(seed)
    chosen, used = {}, set()
    for c in sorted(CLASS_NAMES, key=lambda k: sum(any(g[0] == k for g in gts[i]) for i in images)):
        pool = [i for i in images if i not in used and any(g[0] == c for g in gts[i])]
        rng.shuffle(pool)
        chosen[CLASS_NAMES[c]] = pool[:per_class]
        used.update(pool[:per_class])
    # sem dano: em cada fonte, a imagem com mais falsos positivos no menor limiar (mostra o efeito do limiar)
    negs = [i for i in images if not gts[i]]
    rng.shuffle(negs)
    negs.sort(key=lambda i: -len(preds[i]))
    picked, seen = [], set()
    for i in negs:
        src = sources.get(Path(i).stem, "?")
        if src not in seen and preds[i]:
            picked.append(i)
            seen.add(src)
    picked += [i for i in negs if i not in picked]
    chosen["sem_dano"] = picked[:n_neg]
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--list", type=Path, default=DATASET / "test.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.25, 0.30, 0.35])
    ap.add_argument("--imgsz", type=int, default=FIXED["imgsz"])
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--neg", type=int, default=3)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--preds", type=Path, help="predicoes.json de uma rodada anterior (não usa a GPU)")
    ap.add_argument("--nms", type=float, help="aplica NMS com este IoU antes dos limiares (ex.: 0.5)")
    ap.add_argument("--agnostic", action="store_true", help="NMS entre classes diferentes também")
    args = ap.parse_args()
    out, ths = args.out, sorted(args.thresholds)
    tag = "" if args.nms is None else f" (com NMS IoU {args.nms}{', agnóstico' if args.agnostic else ''})"
    out.mkdir(parents=True, exist_ok=True)

    images = [str(p) for p in load_list(args.list)]
    sizes = {i: ImageOps.exif_transpose(Image.open(i)).size for i in images}
    gts = {i: gt_xyxy(Path(i), *sizes[i]) for i in images}
    src_file = DATASET / "sources.csv"
    sources = {r["imagem"].rsplit(".", 1)[0]: r["fonte"] for r in read_csv(src_file)} if src_file.exists() else {}

    pred_file = args.preds or out / "predicoes.json"
    if pred_file.exists():
        preds = json.loads(pred_file.read_text())
        print("predições lidas de", pred_file)
    else:
        print(f"prevendo {len(images)} imagens (conf ≥ {ths[0]})")
        preds = predict_all(args.weights, [Path(i) for i in images], ths[0], args.imgsz)
        pred_file.write_text(json.dumps(preds))

    if args.nms is not None:
        preds = {k: nms(v, args.nms, args.agnostic) for k, v in preds.items()}
    rows = metrics(images, gts, preds, ths, sources)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "metricas_por_limiar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    md = [f"# Métricas por limiar de confiança (teste){tag}", "",
          f"Acerto = IoU ≥ {IOU_TP} com uma caixa anotada da mesma classe. O AP não depende do limiar.", "",
          "| Limiar | Classe | Precisão | Revocação | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['limiar']:.2f} | {r['classe']} | {r['precisao']:.3f} | {r['revocacao']:.3f} | {r['F1']:.3f} | "
           f"{r['TP']} | {r['FP']} | {r['FN']} |" for r in rows if r["classe"] not in ("sem_dano", "sobreposicao")]
    md += ["", "## Imagens sem dano", "", "| Limiar | Com falso positivo | FP por imagem | Por fonte |", "|---|---|---|---|"]
    for r in rows:
        if r["classe"] == "sem_dano":
            fontes = ", ".join(f"{k[8:]} {v:.0%}" for k, v in r.items() if k.startswith("taxa_fp_"))
            md.append(f"| {r['limiar']:.2f} | {r['imagens_com_fp']}/{r['imagens']} ({r['taxa_imagens_com_fp']:.0%}) | "
                      f"{r['fp_por_imagem']:.2f} | {fontes} |")
    md += ["", "## Caixas previstas sobrepostas (IoU ≥ 0,5 com outra mais confiante)", "",
           "| Limiar | Predições | Duplicadas (mesma classe) | Sobre outra classe |", "|---|---|---|---|"]
    for r in rows:
        if r["classe"] == "sobreposicao":
            n = r["predicoes"] or 1
            md.append(f"| {r['limiar']:.2f} | {r['predicoes']} | {r['duplicadas_mesma_classe']} "
                      f"({r['duplicadas_mesma_classe'] / n:.0%}) | {r['sobrepostas_outra_classe']} "
                      f"({r['sobrepostas_outra_classe'] / n:.0%}) |")
    (out / "metricas_por_limiar.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plot_metrics(rows, ths, out)

    legend = [patches.Patch(color=CLASS_COLORS[c], label=n) for c, n in CLASS_NAMES.items()]
    legend += [plt.Line2D([], [], color=TEXT, lw=2, label="acerto"), plt.Line2D([], [], color=TEXT, lw=2, ls="--", label="erro (FP)")]
    for group, imgs in pick(images, gts, preds, sources, args.per_class, args.neg, args.seed).items():
        if not imgs:
            continue
        ncol = 1 + len(ths)
        fig_g, axes_g = plt.subplots(len(imgs), ncol, figsize=(4.4 * ncol, 3.9 * len(imgs) + 0.8), squeeze=False)
        for row, img in enumerate(imgs):
            im = ImageOps.exif_transpose(Image.open(img)).convert("RGB")
            gt = gts[img]
            fig, axes = plt.subplots(1, ncol, figsize=(4.4 * ncol, 4.6))
            if group == "sem_dano":
                fig.suptitle(f"fonte: {sources.get(Path(img).stem, '?')}", fontsize=11, color=TEXT2, x=0.01, ha="left")
            for axs in (axes, axes_g[row]):
                draw(axs[0], im, gt, f"GT: {len(gt)} caixas")
                for k, t in enumerate(ths, 1):
                    pr = [p for p in preds[img] if p[5] >= t]
                    ok = match(gt, pr)
                    draw(axs[k], im, pr, f"conf ≥ {t:.2f}: {sum(ok)} acertos, {len(pr) - sum(ok)} FP", ok)
            fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=10)
            fig.tight_layout(rect=(0, 0.07, 1, 0.97))
            fig.savefig(out / f"comparacao_{group}_{Path(img).stem}.png", dpi=120)
            plt.close(fig)
        fig_g.suptitle(f"GT × predição por limiar de confiança: {group.replace('_', ' ')}{tag}", fontsize=15,
                       fontweight="bold", color=TEXT)
        fig_g.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=11)
        fig_g.tight_layout(rect=(0, 0.03, 1, 0.97))
        fig_g.savefig(out / f"painel_{group}.png", dpi=100)
        plt.close(fig_g)
    print("figuras em", out)


if __name__ == "__main__":
    main()
