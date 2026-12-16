"""Aumento de dados offline das imagens com dano (só para os conjuntos de treino).

Cada imagem com dano gera N_AUG cópias aumentadas, salvas ao lado das originais.
O build_dataset.py só coloca a cópia de uma imagem num conjunto de treino em
que a original também está, então nenhuma cópia vaza para validação ou teste.

Transformações de cada cópia (sorteadas com semente fixa por imagem e cópia):
- Recorte com zoom (sempre): uma janela de 45% a 85% do lado da imagem, que
  contém um dano sorteado, com preferência pelos menores. Depois do resize para
  o imgsz do treino, o dano fica maior que na imagem inteira, o que ajuda o
  DETR, mais fraco em objetos pequenos.
- Espelhamento horizontal (50%).
- Brilho, contraste e saturação (±25%).
- Desfoque leve (20%).

Caixas cortadas pelo recorte: ficam se pelo menos MIN_VISIBLE da área continua
visível (cortadas na borda); as outras são descartadas.
"""

from __future__ import annotations

import random
from pathlib import Path

MIN_VISIBLE = 0.4
SCALE = (0.45, 0.85)


def _crop_window(w: int, h: int, boxes_px: list, rng: random.Random) -> tuple[int, int, int, int]:
    s = rng.uniform(*SCALE)
    cw, ch = max(32, int(w * s)), max(32, int(h * s))
    # Danos menores têm mais chance de serem o centro do recorte.
    weights = [1.0 / max(1.0, (x1 - x0) * (y1 - y0)) ** 0.5 for _, x0, y0, x1, y1 in boxes_px]
    _, x0, y0, x1, y1 = rng.choices(boxes_px, weights=weights)[0]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # Janela que contém o centro do dano escolhido, em posição aleatória.
    left = int(min(max(0, cx - rng.uniform(0.2, 0.8) * cw), w - cw))
    top = int(min(max(0, cy - rng.uniform(0.2, 0.8) * ch), h - ch))
    return left, top, left + cw, top + ch


def augment_image(src: Path, boxes: list, dst: Path, seed: str) -> list:
    """Gera uma cópia aumentada de `src` em `dst` e devolve as caixas YOLO (cls, xc, yc, w, h).

    `boxes` são as caixas YOLO normalizadas da original. Devolve [] se nenhuma
    caixa sobreviver ao recorte (a cópia não é salva nesse caso).
    """
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    rng = random.Random(seed)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    px = [(c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h) for c, xc, yc, bw, bh in boxes]

    left, top, right, bottom = _crop_window(w, h, px, rng)
    out = []
    for c, x0, y0, x1, y1 in px:
        ix0, iy0, ix1, iy1 = max(x0, left), max(y0, top), min(x1, right), min(y1, bottom)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (ix1 - ix0) * (iy1 - iy0) / max(1e-9, (x1 - x0) * (y1 - y0)) < MIN_VISIBLE:
            continue
        out.append((c, ix0 - left, iy0 - top, ix1 - left, iy1 - top))
    if not out:
        return []
    im = im.crop((left, top, right, bottom))
    cw, ch = im.size

    if rng.random() < 0.5:
        im = ImageOps.mirror(im)
        out = [(c, cw - x1, y0, cw - x0, y1) for c, x0, y0, x1, y1 in out]
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.25))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.25))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.2)))

    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)
    return [(c, (x0 + x1) / 2 / cw, (y0 + y1) / 2 / ch, (x1 - x0) / cw, (y1 - y0) / ch) for c, x0, y0, x1, y1 in out]
