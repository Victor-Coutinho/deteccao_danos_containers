"""Avaliação no protocolo COCO: AP, AP50, AP75, AP por tamanho, tudo também por classe.

O val() do Ultralytics não informa AP por tamanho de objeto. Este script roda a
predição numa parte do dataset, monta o ground truth em formato COCO a partir
dos rótulos YOLO e usa o pycocotools. Tamanhos seguem o COCO, em pixels da
imagem original: pequeno < 32², médio entre 32² e 96², grande > 96².

Também mede falsos positivos nas imagens sem dano: a fração dessas imagens com
pelo menos uma detecção acima de --fp-conf.

Uso:
    python scripts/eval_coco.py --weights .../last.pt --data .../yamls/final_neg10.yaml --split test
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import yaml

from common import CLASS_NAMES

SIZES = ("pequeno", "medio", "grande")
KEYS = ("AP", "AP50", "AP75", "AP_pequeno", "AP_medio", "AP_grande")


def coco_stats(coco_gt, coco_dt, cat_ids=None) -> dict:
    from pycocotools.cocoeval import COCOeval

    ev = COCOeval(coco_gt, coco_dt, "bbox")
    if cat_ids is not None:
        ev.params.catIds = cat_ids
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = [float(x) for x in ev.stats]  # -1 = sem objetos daquele tamanho
    return dict(zip(KEYS, s[:6]), AR100=s[8])


def evaluate(weights, data, split="val", imgsz=640, batch=4, fp_conf=0.25, out=None, verbose=True) -> dict:
    """Avalia `weights` na parte `split` ("val" ou "test") do YAML `data` e grava o relatório em JSON.

    As detecções vêm do validador do Ultralytics (val com save_json), o mesmo
    caminho usado durante o treino: mesmo pré-processamento e pouca memória.
    """
    import tempfile

    from PIL import Image, ImageOps
    from pycocotools.coco import COCO
    from ultralytics import RTDETR

    data = Path(data)
    cfg = yaml.safe_load(data.read_text())
    root = Path(cfg["path"])
    images = [str(root / p[2:]) if p.startswith("./") else p for p in (root / cfg[split]).read_text().split()]
    src_file = root / "sources.csv"
    sources = dict(l.split(",") for l in src_file.read_text().split()[1:]) if src_file.exists() else {}

    # Ground truth em pixels da imagem original (com a orientação EXIF aplicada, como no Ultralytics).
    gt = {"images": [], "annotations": [], "categories": [{"id": c + 1, "name": n} for c, n in CLASS_NAMES.items()]}
    size_counts = {n: dict.fromkeys(SIZES, 0) for n in CLASS_NAMES.values()}
    id_of, n_gt_of = {}, {}
    for img_id, path in enumerate(images, 1):
        with Image.open(path) as im:
            w, h = ImageOps.exif_transpose(im).size
        id_of[Path(path).stem] = img_id
        gt["images"].append({"id": img_id, "file_name": Path(path).name, "width": w, "height": h})
        lab = Path("/labels/".join(path.rsplit("/images/", 1))).with_suffix(".txt")
        n_gt = 0
        for line in lab.read_text().splitlines() if lab.exists() else []:
            c, xc, yc, bw, bh = line.split()
            bw, bh = float(bw) * w, float(bh) * h
            x0, y0 = float(xc) * w - bw / 2, float(yc) * h - bh / 2
            area = bw * bh
            gt["annotations"].append(
                {"id": len(gt["annotations"]) + 1, "image_id": img_id, "category_id": int(c) + 1,
                 "bbox": [x0, y0, bw, bh], "area": area, "iscrowd": 0}
            )
            size = "pequeno" if area < 32**2 else "medio" if area < 96**2 else "grande"
            size_counts[CLASS_NAMES[int(c)]][size] += 1
            n_gt += 1
        n_gt_of[img_id] = n_gt

    # Detecções: validador do Ultralytics com conf baixa, gravando predictions.json.
    tmp = Path(tempfile.mkdtemp(prefix="eval_"))
    RTDETR(str(weights)).val(
        data=str(data), split=split, imgsz=imgsz, batch=batch, conf=0.001, save_json=True,
        plots=False, verbose=False, project=str(tmp), name="val", exist_ok=True,
    )
    preds = json.loads((tmp / "val" / "predictions.json").read_text())
    dets, per_image = [], {i: [] for i in n_gt_of}
    for d in preds:
        img_id = id_of[str(d["image_id"])]
        c = int(d["category_id"]) - 1  # o validador usa classe + 1 em datasets próprios
        dets.append({"image_id": img_id, "category_id": c + 1, "bbox": d["bbox"], "score": d["score"]})
        per_image[img_id].append((d["score"], c))
    neg_stats = []
    for img_id, found in per_image.items():
        if n_gt_of[img_id] == 0:
            path = images[img_id - 1]
            above = [(sc, c) for sc, c in found if sc >= fp_conf]
            neg_stats.append({"imagem": path, "fonte": sources.get(Path(path).name, "?"), "n_fp": len(above),
                              "max_conf": max((sc for sc, _ in found), default=0.0), "classes": above})

    if not dets:
        raise RuntimeError("O modelo não fez nenhuma detecção.")
    coco_gt = COCO()
    coco_gt.dataset = gt
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets)

    report = {
        "pesos": str(weights),
        "data": str(data),
        "parte": split,
        "lista": cfg[split],
        "imagens": len(images),
        "geral": coco_stats(coco_gt, coco_dt),
        "por_classe": {n: coco_stats(coco_gt, coco_dt, [c + 1]) for c, n in CLASS_NAMES.items()},
        "objetos_por_tamanho": size_counts,
    }
    if neg_stats:
        with_fp = [n for n in neg_stats if n["n_fp"] > 0]
        fp_cls = dict.fromkeys(CLASS_NAMES.values(), 0)
        for n in with_fp:
            for _, c in n["classes"]:
                fp_cls[CLASS_NAMES[c]] += 1
        report["falsos_positivos_sem_dano"] = {
            "limiar_conf": fp_conf,
            "imagens_sem_dano": len(neg_stats),
            "imagens_com_fp": len(with_fp),
            "taxa_imagens_com_fp": len(with_fp) / len(neg_stats),
            "fp_por_imagem": sum(n["n_fp"] for n in neg_stats) / len(neg_stats),
            "fp_por_classe": fp_cls,
            "por_fonte": {
                src: {
                    "imagens": len(sub),
                    "imagens_com_fp": sum(n["n_fp"] > 0 for n in sub),
                    "taxa_imagens_com_fp": sum(n["n_fp"] > 0 for n in sub) / len(sub),
                }
                for src in sorted({n["fonte"] for n in neg_stats})
                for sub in [[n for n in neg_stats if n["fonte"] == src]]
            },
            "piores": [
                {"imagem": n["imagem"], "fonte": n["fonte"], "max_conf": n["max_conf"], "n_fp": n["n_fp"]}
                for n in sorted(neg_stats, key=lambda n: -n["max_conf"])[:20]
            ],
        }

    out = Path(out) if out else Path(weights).parent.parent / f"coco_{split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if verbose:
        print_report(report)
        print(f"relatório em {out}")
    return report


def print_report(report: dict) -> None:
    def fmt(v):
        return "   -  " if v < 0 else f"{v:6.3f}"

    print(f"{'':10}" + "".join(f"{k:>12}" for k in KEYS))
    for name, st in [("geral", report["geral"]), *report["por_classe"].items()]:
        print(f"{name:10}" + "".join(f"{fmt(st[k]):>12}" for k in KEYS))
    print("objetos por tamanho:", json.dumps(report["objetos_por_tamanho"], ensure_ascii=False))
    fp = report.get("falsos_positivos_sem_dano")
    if fp:
        print(
            f"sem dano: {fp['imagens_com_fp']}/{fp['imagens_sem_dano']} imagens com FP "
            f"(conf >= {fp['limiar_conf']}), {fp['fp_por_imagem']:.2f} FP por imagem"
        )
        for src, v in fp["por_fonte"].items():
            print(f"  {src:9} {v['imagens_com_fp']}/{v['imagens']} imagens com FP ({v['taxa_imagens_com_fp']:.1%})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--fp-conf", type=float, default=0.25, help="limiar para contar falso positivo em imagem sem dano")
    ap.add_argument("--out", type=Path, help="JSON de saída (padrão: ao lado da pasta dos pesos)")
    args = ap.parse_args()
    evaluate(args.weights, args.data, args.split, args.imgsz, args.batch, args.fp_conf, args.out)


if __name__ == "__main__":
    main()
