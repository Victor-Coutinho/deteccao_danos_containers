"""Configurações de hiperparâmetros: a do artigo e o espaço de busca do Optuna.

Uma configuração é um dict com argumentos do model.train() do Ultralytics.
O que não está aqui segue o padrão do Ultralytics, igual em todos os treinos.
"""

from __future__ import annotations

import json
from pathlib import Path

# Fixos em todos os treinos: não entram na busca.
# - imgsz 960: os danos são pequenos em fotos de até 1920 px, e o DETR é fraco em objetos pequenos.
# - freeze 10: congela as camadas 0-9 do rtdetr-l, que formam o backbone HGNetv2 (HGStem,
#   HGBlocks e DWConv de redução). Treinam o encoder híbrido (AIFI + CCFF) e o decoder.
FIXED = {
    "optimizer": "AdamW",
    "imgsz": 960,
    "freeze": 10,
    "fliplr": 0.5,
}

# Nome do conjunto de escolhas fixas (FIXED + aumento offline N_AUG). Os resultados vão para
# subpastas com este nome, para não misturar com experimentos anteriores (640 px, backbone
# treinável, sem aumento offline, guardados direto em runs/cv/). Mude ao mudar FIXED ou N_AUG.
EXPERIMENT = "v2_img960_frz10_aug2"

# Ponto de partida do artigo do RT-DETR (AdamW, lr 1e-4, weight decay 1e-4);
# o resto mantém os padrões do Ultralytics.
PAPER = {
    "lr0": 1e-4,
    "lrf": 0.01,
    "weight_decay": 1e-4,
    "warmup_epochs": 3,
    "cos_lr": False,
    "batch": 8,
    "mosaic": 1.0,
    "mixup": 0.0,
    "scale": 0.5,
    "degrees": 0.0,
}


def suggest(trial) -> dict:
    """Espaço de busca. As chaves são as mesmas de PAPER, que entra como 1º trial."""
    return {
        # Otimização
        "lr0": trial.suggest_float("lr0", 1e-5, 1e-3, log=True),
        "lrf": trial.suggest_float("lrf", 0.01, 1.0, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "warmup_epochs": trial.suggest_int("warmup_epochs", 0, 5),
        "cos_lr": trial.suggest_categorical("cos_lr", [False, True]),
        "batch": trial.suggest_categorical("batch", [4, 8]),  # 16 não cabe em 960 px
        # Aumento de dados
        "mosaic": trial.suggest_float("mosaic", 0.0, 1.0),
        "mixup": trial.suggest_float("mixup", 0.0, 0.3),
        "scale": trial.suggest_float("scale", 0.1, 0.9),
        "degrees": trial.suggest_float("degrees", 0.0, 10.0),
    }


def load_config(spec: str) -> tuple[str, dict]:
    """'paper' ou caminho de um JSON exportado pelo search.py. Devolve (rótulo, config)."""
    if spec == "paper":
        return "paper", dict(PAPER)
    path = Path(spec)
    data = json.loads(path.read_text())
    return path.stem, dict(data.get("params", data))
