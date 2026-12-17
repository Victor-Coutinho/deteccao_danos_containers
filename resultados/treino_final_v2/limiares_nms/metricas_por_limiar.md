# Métricas por limiar de confiança (teste) (com NMS IoU 0.5)

Acerto = IoU ≥ 0.5 com uma caixa anotada da mesma classe. O AP não depende do limiar.

| Limiar | Classe | Precisão | Revocação | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| 0.25 | amassado | 0.202 | 0.507 | 0.289 | 114 | 450 | 111 |
| 0.25 | furo | 0.301 | 0.700 | 0.421 | 49 | 114 | 21 |
| 0.25 | ferrugem | 0.126 | 0.394 | 0.191 | 67 | 464 | 103 |
| 0.25 | todas | 0.183 | 0.495 | 0.267 | 230 | 1028 | 235 |
| 0.30 | amassado | 0.275 | 0.396 | 0.324 | 89 | 235 | 136 |
| 0.30 | furo | 0.385 | 0.643 | 0.481 | 45 | 72 | 25 |
| 0.30 | ferrugem | 0.187 | 0.294 | 0.228 | 50 | 218 | 120 |
| 0.30 | todas | 0.260 | 0.396 | 0.313 | 184 | 525 | 281 |
| 0.35 | amassado | 0.390 | 0.338 | 0.362 | 76 | 119 | 149 |
| 0.35 | furo | 0.512 | 0.586 | 0.547 | 41 | 39 | 29 |
| 0.35 | ferrugem | 0.256 | 0.200 | 0.224 | 34 | 99 | 136 |
| 0.35 | todas | 0.370 | 0.325 | 0.346 | 151 | 257 | 314 |

## Imagens sem dano

| Limiar | Com falso positivo | FP por imagem | Por fonte |
|---|---|---|---|
| 0.25 | 52/100 (52%) | 1.11 | campo 64%, catalogo 23%, render3d 67%, web 50% |
| 0.30 | 35/100 (35%) | 0.56 | campo 44%, catalogo 13%, render3d 50%, web 0% |
| 0.35 | 22/100 (22%) | 0.28 | campo 28%, catalogo 10%, render3d 28%, web 0% |

## Caixas previstas sobrepostas (IoU ≥ 0,5 com outra mais confiante)

| Limiar | Predições | Duplicadas (mesma classe) | Sobre outra classe |
|---|---|---|---|
| 0.25 | 1258 | 0 (0%) | 38 (3%) |
| 0.30 | 709 | 0 (0%) | 12 (2%) |
| 0.35 | 408 | 0 (0%) | 4 (1%) |
