"""Fine-tuning do RT-DETR-L (Ultralytics): validação cruzada e treino final.

Fine-tuning: o rtdetr-l.pt (pré-treinado no COCO) é recarregado com nc=3.
Backbone, encoder híbrido e decoder recebem os pesos do COCO; as camadas que
dependem do número de classes começam aleatórias ("Transferred X/Y items" no
log). A rede inteira é ajustada.

Protocolo:
- Épocas fixas, sem early stopping. A métrica de um treino é a da última
  época (não a melhor), para não escolher a época olhando o próprio fold.
- deterministic=False: o grid_sample do RT-DETR não suporta o modo
  determinístico. A divisão dos dados é reproduzível (semente 42), o treino
  varia um pouco entre execuções; a validação cruzada mede essa variação.

Os resultados vão para <project>/<EXPERIMENT>/..., com EXPERIMENT definido no hparams.py.

Uso:
    # validação cruzada (5 folds) de uma configuração
    python scripts/train.py cv --config paper --variant neg10 --project RUNS/cv
    python scripts/train.py cv --config RUNS/search/top1.json --variant neg10 --project RUNS/cv

    # treino final nos 5 folds e avaliação única no teste
    python scripts/train.py final --config RUNS/search/top1.json --variant neg10 --project RUNS/final

Um treino interrompido é retomado do last.pt ao rodar o mesmo comando de novo;
folds já concluídos são pulados.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from common import BASELINE_VARIANT, DATASET, N_FOLDS, NEG_VARIANTS, SEED
from hparams import EXPERIMENT, FIXED, load_config

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # menos fragmentação da memória da GPU

AP_KEY, AP50_KEY = "metrics/mAP50-95(B)", "metrics/mAP50(B)"


def read_results(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="") as f:
        rows = [{k.strip(): float(v) if v not in ("", None) else 0.0 for k, v in row.items()}
                for row in csv.DictReader(f)]
    for r in rows:  # com --no-val as épocas sem validação podem vir sem as colunas de métrica
        r.setdefault(AP_KEY, 0.0)
        r.setdefault(AP50_KEY, 0.0)
    return rows


def run(cfg: dict, data: Path, project: Path, name: str, epochs: int, plots: bool = False,
        on_epoch=None, amp: bool = True, workers: int = 2, weights: str = "rtdetr-l.pt",
        val: bool = True) -> dict:
    """Treina uma configuração e devolve o resumo; pula se já houver summary.json.

    on_epoch(epoch, ap) -> bool é chamado ao fim de cada época; True interrompe
    o treino (usado pela poda do Optuna).
    """
    from ultralytics import RTDETR

    run_dir = (Path(project) / name).resolve()
    summary_file = run_dir / "summary.json"
    if summary_file.exists():
        print(f"[{name}] já concluído, pulando")
        return json.loads(summary_file.read_text())

    state = {"pruned": False}

    def callback(trainer):
        if on_epoch is not None and on_epoch(trainer.epoch, float(trainer.metrics.get(AP_KEY, 0.0))):
            state["pruned"] = True
            trainer.stop = True

    last = run_dir / "weights" / "last.pt"
    t0 = time.time()
    if last.exists():
        print(f"[{name}] retomando de {last}")
        model = RTDETR(str(last))
        model.add_callback("on_fit_epoch_end", callback)
        try:
            model.train(resume=True)
        except AssertionError as e:  # treino já tinha terminado; falta só o resumo
            print(f"[{name}] nada a retomar ({e}); lendo o results.csv")
    else:
        model = RTDETR(weights)
        model.add_callback("on_fit_epoch_end", callback)
        model.train(
            data=str(data), epochs=epochs, patience=0, seed=SEED, deterministic=False, amp=amp,
            workers=workers, cache="ram", project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
            plots=plots, val=val, **FIXED, **cfg,
        )

    rows = read_results(run_dir / "results.csv")
    best = max(rows, key=lambda r: r[AP_KEY])
    summary = {
        "nome": name,
        "data": str(data),
        "config": cfg,
        "epocas_planejadas": epochs,
        "epocas_rodadas": len(rows),
        "podado": state["pruned"],
        "AP_final": rows[-1][AP_KEY],
        "AP50_final": rows[-1][AP50_KEY],
        "AP_melhor": best[AP_KEY],
        "epoca_melhor": int(best["epoch"]),
        "batch_usado": getattr(model.trainer, "batch_size", None),  # o Ultralytics reduz o batch se faltar memória
        "minutos": (time.time() - t0) / 60,
    }
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    del model
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    return summary


def evaluate_subprocess(weights: Path, data: Path, split: str, out: Path) -> None:
    """Roda o eval_coco.py num processo separado, com a GPU livre da memória do treino."""
    cmd = [sys.executable, str(Path(__file__).with_name("eval_coco.py")), "--weights", str(weights),
           "--data", str(data), "--split", split, "--out", str(out), "--imgsz", str(FIXED["imgsz"])]
    subprocess.run(cmd, check=True)


def drop_weights(run_dir: Path) -> None:
    """Apaga os pesos de um treino já avaliado (cada treino ocupa algumas centenas de MB)."""
    shutil.rmtree(Path(run_dir) / "weights", ignore_errors=True)


def mean_std(values: list[float]) -> dict:
    values = [v for v in values if v >= 0]  # -1 = sem objetos daquele tamanho no fold
    if not values:
        return {"media": None, "desvio": None}
    return {"media": statistics.mean(values), "desvio": statistics.stdev(values) if len(values) > 1 else 0.0}


def cmd_cv(args) -> None:
    from eval_coco import KEYS

    label, cfg = load_config(args.config)
    exp = Path(args.project) / EXPERIMENT / f"{label}_{args.variant}"
    folds = []
    for k in args.folds:
        data = DATASET / "yamls" / f"cv{k}_{args.variant}.yaml"
        s = run(cfg, data, exp, f"fold{k}", args.epochs, amp=not args.no_amp, workers=args.workers)
        coco_file = exp / f"fold{k}" / "coco_val.json"
        if not coco_file.exists():
            evaluate_subprocess(exp / f"fold{k}" / "weights" / "last.pt", data, "val", coco_file)
        if not args.keep_weights and k != 0:  # o fold 0 fica, para diagnóstico e figuras
            drop_weights(exp / f"fold{k}")
        folds.append({"fold": k, "treino": s, "coco": json.loads(coco_file.read_text())})
        print(f"[{label}_{args.variant}] fold {k}: AP final {s['AP_final']:.3f}")

    summary = {
        "config": label,
        "params": cfg,
        "variante": args.variant,
        "epocas": args.epochs,
        "folds": [f["fold"] for f in folds],
        "AP_ultralytics_final": mean_std([f["treino"]["AP_final"] for f in folds]),
        "geral": {k: mean_std([f["coco"]["geral"][k] for f in folds]) for k in KEYS},
        "por_classe": {
            c: {k: mean_std([f["coco"]["por_classe"][c][k] for f in folds]) for k in KEYS}
            for c in folds[0]["coco"]["por_classe"]
        },
        "taxa_imagens_sem_dano_com_fp": mean_std(
            [f["coco"]["falsos_positivos_sem_dano"]["taxa_imagens_com_fp"] for f in folds
             if "falsos_positivos_sem_dano" in f["coco"]]
        ),
        "fp_por_fonte": {
            src: mean_std([f["coco"]["falsos_positivos_sem_dano"]["por_fonte"][src]["taxa_imagens_com_fp"] for f in folds
                           if src in f["coco"].get("falsos_positivos_sem_dano", {}).get("por_fonte", {})])
            for src in sorted({src for f in folds for src in f["coco"].get("falsos_positivos_sem_dano", {}).get("por_fonte", {})})
        },
        "por_fold": [
            {"fold": f["fold"], "AP": f["coco"]["geral"]["AP"], "AP50": f["coco"]["geral"]["AP50"],
             **{f"AP_{c}": v["AP"] for c, v in f["coco"]["por_classe"].items()}}
            for f in folds
        ],
    }
    (exp / "cv_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    def ms(d):
        return "   -" if d["media"] is None else f"{d['media']:.3f} ± {d['desvio']:.3f}"

    print(f"\n{label} / {args.variant}, {len(folds)} folds:")
    print(f"  AP {ms(summary['geral']['AP'])}   AP50 {ms(summary['geral']['AP50'])}")
    for c, v in summary["por_classe"].items():
        print(f"  {c:9} AP {ms(v['AP'])}   AP pequeno {ms(v['AP_pequeno'])}")
    print(f"  imagens sem dano com FP: {ms(summary['taxa_imagens_sem_dano_com_fp'])}")
    for src, v in summary["fp_por_fonte"].items():
        print(f"    {src:9} {ms(v)}")
    print(f"resumo em {exp / 'cv_summary.json'}")


def cmd_final(args) -> None:
    label, cfg = load_config(args.config)
    exp = Path(args.project) / EXPERIMENT
    name = f"{label}_{args.variant}"
    data = DATASET / "yamls" / f"final_{args.variant}.yaml"
    run(cfg, data, exp, name, args.epochs, plots=True, amp=not args.no_amp, workers=args.workers,
        val=not args.no_val)
    print("\nAvaliação única no teste, com o last.pt:")
    evaluate_subprocess(exp / name / "weights" / "last.pt", data, "test", exp / name / "coco_test.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cv", "final"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="paper", help="'paper' ou JSON exportado pelo search.py")
        p.add_argument("--variant", default=BASELINE_VARIANT, choices=list(NEG_VARIANTS))
        p.add_argument("--epochs", type=int, default=100)
        p.add_argument("--project", required=True)
        p.add_argument("--no-amp", action="store_true", help="desliga precisão mista se aparecer NaN na perda")
        p.add_argument("--workers", type=int, default=2)
        if name == "cv":
            p.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
            p.add_argument("--keep-weights", action="store_true", help="não apaga os pesos de cada fold")
        else:
            p.add_argument("--no-val", action="store_true",
                           help="não valida a cada época (só na última); economiza tempo no treino final")
    args = ap.parse_args()
    {"cv": cmd_cv, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
