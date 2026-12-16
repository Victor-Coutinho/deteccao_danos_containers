# Detecção de danos em containers com RT-DETR

Detecta amassado, furo e ferrugem no dataset `Guztavu/container-damage` com o RT-DETR-L do Ultralytics.
O preparo dos dados roda local ou no Colab; os treinos rodam no Colab (`notebooks/treino_colab.ipynb`).

## Protocolo

1. **Teste fixo** de 15%, usado uma vez, no fim.
2. **5 folds** com os 85% restantes, estratificados por classe; grupos de duplicatas nunca ficam em dois folds.
3. **Referência:** validação cruzada com a configuração do artigo (AdamW, lr 1e-4, weight decay 1e-4).
4. **Busca de hiperparâmetros** com Optuna (TPE, poda pela mediana), no fold 0, com menos épocas.
5. **Validação cruzada completa** das 3 melhores configurações; escolha pela média dos 5 folds.
6. **Ablação das imagens sem dano** no treino (`neg0`, `neg10`, `negall`) em validação cruzada.
7. **Treino final** nos 5 folds, avaliado no teste com o `last.pt`.

Todos os treinos usam épocas fixas, sem early stopping, e são medidos na última época.

## Preparo dos dados (local)

```bash
.venv/bin/pip install -r requirements-local.txt
.venv/bin/hf auth login                    # depois de aceitar as condições do dataset
.venv/bin/python scripts/download.py
.venv/bin/python scripts/dedup.py          # índice e duplicatas -> data/interim/
.venv/bin/python scripts/split.py          # teste + 5 folds, semente 42 -> data/interim/split.csv
.venv/bin/python scripts/build_dataset.py  # data/containers/ + listas + yamls/
```

## Scripts

| Script | O que faz |
| --- | --- |
| `download.py` | Baixa e extrai `bbox_dmg_mc` e `bbox_nodmg` |
| `dedup.py` | Indexa imagens, remove cópias exatas e agrupa quase duplicatas (pHash, também espelhado) |
| `split.py` | Teste fixo + 5 folds, estratificados por classe e por grupo de duplicatas |
| `build_dataset.py` | Monta `data/containers/`, as listas e os YAMLs `cvK_<variante>` e `final_<variante>` |
| `hparams.py` | Configuração do artigo e espaço de busca |
| `search.py` | Busca com Optuna; exporta `top1.json`... e `trials.json` |
| `train.py cv` | Validação cruzada de uma configuração: AP médio ± desvio, por classe e por tamanho |
| `train.py final` | Treino nos 5 folds e avaliação única no teste |
| `eval_coco.py` | AP, AP50, AP75, AP por tamanho e por classe, e falsos positivos nas imagens sem dano |

## Ablação das imagens sem dano no treino

Validação e teste sempre incluem as imagens sem dano. No treino:

| Variante | Imagens sem dano no treino |
| --- | --- |
| `neg0` | nenhuma |
| `neg10` | 10% do conjunto de treino (baseline) |
| `negall` | todas as dos folds de treino |
