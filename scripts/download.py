"""Baixa e extrai os subconjuntos do dataset Guztavu/container-damage.

O dataset é restrito: aceite as condições na página do Hugging Face e faça
login antes (`hf auth login`, ou o segredo HF_TOKEN no Colab).

Uso:
    python scripts/download.py
    python scripts/download.py --subsets bbox_dmg_mc bbox_nodmg mask_dmg_mc
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from collections import Counter
from pathlib import Path

from common import IMAGE_EXTS, RAW, REPO_ID, SUBSETS


def summarize(folder: Path) -> None:
    """Mostra a estrutura extraída, para conferir onde estão imagens e rótulos."""
    dirs = Counter()
    for p in folder.rglob("*"):
        if p.is_file():
            kind = "imagem" if p.suffix.lower() in IMAGE_EXTS else p.suffix.lower() or "sem extensão"
            dirs[(str(p.parent.relative_to(folder)), kind)] += 1
    print(f"  estrutura de {folder.name}:")
    for (d, kind), n in sorted(dirs.items()):
        print(f"    {d}/  {n} {kind}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    ap.add_argument("--force", action="store_true", help="extrai de novo mesmo se a pasta já existir")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    RAW.mkdir(parents=True, exist_ok=True)
    for subset in args.subsets:
        print(f"[{subset}] baixando...")
        try:
            zpath = Path(
                hf_hub_download(REPO_ID, f"{subset}.zip", repo_type="dataset", local_dir=RAW / "_zips")
            )
        except GatedRepoError:
            sys.exit(
                "Acesso negado: aceite as condições em "
                f"https://huggingface.co/datasets/{REPO_ID} e faça login (hf auth login ou HF_TOKEN)."
            )
        out = RAW / subset
        if out.exists() and any(out.iterdir()) and not args.force:
            print(f"  já extraído em {out}")
        else:
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(out)
            print(f"  extraído em {out}")
        summarize(out)


if __name__ == "__main__":
    main()
