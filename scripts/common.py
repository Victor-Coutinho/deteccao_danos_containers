"""Constantes e funções compartilhadas pelos scripts."""

from __future__ import annotations

import csv
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# No Colab, aponte CONTAINERS_DATA para /content/data (disco local, mais rápido que o Drive).
DATA = Path(os.environ.get("CONTAINERS_DATA", ROOT / "data")).resolve()
RAW = DATA / "raw"  # zips baixados e extraídos
INTERIM = DATA / "interim"  # índice, relatório de duplicatas e divisão
DATASET = DATA / "containers"  # dataset final no formato do Ultralytics

REPO_ID = "Guztavu/container-damage"
SUBSETS = ("bbox_dmg_mc", "bbox_nodmg")
POSITIVE_SUBSET = "bbox_dmg_mc"

SEED = 42
# Teste fixo de 15%, usado uma vez no fim. Os 85% restantes viram K folds
# para a validação cruzada e a busca de hiperparâmetros.
TEST_RATIO = 0.15
N_FOLDS = 5
FOLDS = tuple(f"fold{k}" for k in range(N_FOLDS))
PARTS = ("test", *FOLDS)
PART_RATIOS = {"test": TEST_RATIO, **{f: (1 - TEST_RATIO) / N_FOLDS for f in FOLDS}}

# IDs do dataset (README do Hugging Face): 0 = Dent, 1 = Hole, 2 = Rust.
SOURCE_NAMES = ("Dent", "Hole", "Rust")
CLASS_NAMES = {0: "amassado", 1: "furo", 2: "ferrugem"}
CLASS_KEYS = ("n_amassado", "n_furo", "n_ferrugem")

# Ablação das imagens sem dano no treino: fração do conjunto de treino que é
# imagem de fundo. None = usar todas as negativas disponíveis no treino.
# A validação e o teste sempre levam todas as suas imagens sem dano.
NEG_VARIANTS = {"neg0": 0.0, "neg10": 0.10, "negall": None}
BASELINE_VARIANT = "neg10"

# Cópias aumentadas offline de cada imagem com dano dos folds (ver augment.py).
N_AUG = 2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Fonte das imagens sem dano, conferida visualmente em 2026-12-14. O tamanho da
# imagem separa as fontes; as exceções abaixo são imagens de tamanho raro.
#   campo     fotos reais de containers em caminhões (uma série de câmera, com data)
#   web       fotos reais da internet, de containers novos à venda
#   catalogo  imagens de produto com fundo branco, miniaturas e ilustrações
#   render3d  cenas sintéticas renderizadas
NEG_SOURCES = ("campo", "web", "catalogo", "render3d")
_SIZE_SOURCE = {(1280, 1289): "render3d", (416, 416): "catalogo", (256, 256): "catalogo"}
_CAMPO_SIZES = {(638, 480), (361, 480), (360, 480), (4080, 3072), (3072, 4080)}
_CATALOGO_FILES = {"neg_000278", "neg_000777", "neg_000781", "neg_000787", "neg_000790"}

# Fontes cujas imagens sem dano podem entrar no treino (variantes neg10 e negall).
# As outras só entram na avaliação, com a taxa de falso positivo separada por fonte.
TRAIN_NEG_SOURCES = ("campo",)


def neg_source(image: str | Path, width: int, height: int) -> str:
    stem = Path(image).stem
    if stem in _CATALOGO_FILES:
        return "catalogo"
    if (width, height) in _SIZE_SOURCE:
        return _SIZE_SOURCE[(width, height)]
    if (width, height) in _CAMPO_SIZES:
        return "campo"
    return "web"


def sample_negatives(pool: list[str], n_pos: int, frac: float | None, seed: int) -> list[str]:
    """Escolhe as negativas de um conjunto de treino.

    A ordem embaralhada depende só da semente e do conteúdo do pool, então as
    variantes ficam aninhadas: neg10 é sempre um prefixo de negall.
    """
    pool = sorted(pool)
    random.Random(seed).shuffle(pool)
    k = len(pool) if frac is None else min(len(pool), round(frac / (1 - frac) * n_pos))
    return pool[:k]


def find_label(img: Path) -> Path | None:
    """Acha o rótulo YOLO de uma imagem: troca o último /images/ por /labels/, ou usa a mesma pasta."""
    parts = list(img.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        cand = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
        if cand.exists():
            return cand
    cand = img.with_suffix(".txt")
    return cand if cand.exists() else None


def parse_label(path: Path | None) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Lê um rótulo YOLO e devolve caixas (cls, xc, yc, w, h) normalizadas e avisos.

    Polígonos (exportação de segmentação do Roboflow) viram a caixa que os envolve.
    """
    boxes, warnings = [], []
    if path is None:
        return boxes, warnings
    for n, line in enumerate(path.read_text().splitlines(), 1):
        vals = line.split()
        if not vals:
            continue
        try:
            cls, nums = int(float(vals[0])), [float(v) for v in vals[1:]]
        except ValueError:
            warnings.append(f"linha {n} ilegível")
            continue
        if len(nums) == 4:
            xc, yc, w, h = nums
        elif len(nums) >= 6 and len(nums) % 2 == 0:
            xs, ys = nums[0::2], nums[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            xc, yc, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            warnings.append(f"linha {n} era polígono, convertida em caixa")
        else:
            warnings.append(f"linha {n} com {len(nums)} valores")
            continue
        if cls not in CLASS_NAMES:
            warnings.append(f"linha {n} com classe {cls} fora de 0..2")
            continue
        if w <= 0 or h <= 0:
            warnings.append(f"linha {n} com caixa de área zero")
            continue
        boxes.append((cls, xc, yc, w, h))
    return boxes, warnings


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
