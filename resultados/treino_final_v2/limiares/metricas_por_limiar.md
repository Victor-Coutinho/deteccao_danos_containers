# Métricas por limiar de confiança (teste)

Acerto = IoU ≥ 0.5 com uma caixa anotada da mesma classe. O AP não depende do limiar.

| Limiar | Classe | Precisão | Revocação | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| 0.25 | amassado | 0.078 | 0.551 | 0.137 | 124 | 1456 | 101 |
| 0.25 | furo | 0.087 | 0.729 | 0.156 | 51 | 533 | 19 |
| 0.25 | ferrugem | 0.053 | 0.424 | 0.095 | 72 | 1277 | 98 |
| 0.25 | todas | 0.070 | 0.531 | 0.124 | 247 | 3266 | 218 |
| 0.30 | amassado | 0.102 | 0.431 | 0.165 | 97 | 855 | 128 |
| 0.30 | furo | 0.110 | 0.657 | 0.189 | 46 | 372 | 24 |
| 0.30 | ferrugem | 0.078 | 0.318 | 0.126 | 54 | 635 | 116 |
| 0.30 | todas | 0.096 | 0.424 | 0.156 | 197 | 1862 | 268 |
| 0.35 | amassado | 0.145 | 0.378 | 0.209 | 85 | 502 | 140 |
| 0.35 | furo | 0.143 | 0.586 | 0.230 | 41 | 245 | 29 |
| 0.35 | ferrugem | 0.111 | 0.206 | 0.145 | 35 | 279 | 135 |
| 0.35 | todas | 0.136 | 0.346 | 0.195 | 161 | 1026 | 304 |

## Imagens sem dano

| Limiar | Com falso positivo | FP por imagem | Por fonte |
|---|---|---|---|
| 0.25 | 52/100 (52%) | 3.39 | campo 64%, catalogo 23%, render3d 67%, web 50% |
| 0.30 | 35/100 (35%) | 1.60 | campo 44%, catalogo 13%, render3d 50%, web 0% |
| 0.35 | 22/100 (22%) | 0.79 | campo 28%, catalogo 10%, render3d 28%, web 0% |

## Caixas previstas sobrepostas (IoU ≥ 0,5 com outra mais confiante)

| Limiar | Predições | Duplicadas (mesma classe) | Sobre outra classe |
|---|---|---|---|
| 0.25 | 3513 | 2396 (68%) | 37 (1%) |
| 0.30 | 2059 | 1415 (69%) | 12 (1%) |
| 0.35 | 1187 | 805 (68%) | 4 (0%) |
