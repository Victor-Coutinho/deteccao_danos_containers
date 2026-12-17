# RT-DETR sem NMS × com NMS (IoU 0.5), teste, todas as classes

| Limiar | Variante | Caixas previstas | Duplicadas | Precisão | Revocação | F1 | TP | FP |
|---|---|---|---|---|---|---|---|---|
| 0.25 | sem NMS | 3513 | 2396 | 0.070 | 0.531 | 0.124 | 247 | 3266 |
| 0.25 | com NMS (IoU 0.5) | 1258 | 0 | 0.183 | 0.495 | 0.267 | 230 | 1028 |
| 0.30 | sem NMS | 2059 | 1415 | 0.096 | 0.424 | 0.156 | 197 | 1862 |
| 0.30 | com NMS (IoU 0.5) | 709 | 0 | 0.260 | 0.396 | 0.313 | 184 | 525 |
| 0.35 | sem NMS | 1187 | 805 | 0.136 | 0.346 | 0.195 | 161 | 1026 |
| 0.35 | com NMS (IoU 0.5) | 408 | 0 | 0.370 | 0.325 | 0.346 | 151 | 257 |
