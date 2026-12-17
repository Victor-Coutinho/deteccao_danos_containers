# Resultado: experimento v2 (`v2_img960_frz10_aug2`), treino final e teste

Data: 16/12/2026. Arquivos originais no Drive, em
`deteccao_danos_containerss/runs/final/v2_img960_frz10_aug2/paper_neg10/`
(`summary.json`, `results.csv`, `coco_test.json`, `metricas_teste_coco.csv`,
`precisao_revocacao_teste.csv`, `val_teste/`, `gt_vs_pred/`, `weights/last.pt`).

## Configuração

| Item | Valor |
|---|---|
| Modelo | RT-DETR-L (`rtdetr-l.pt`, pré-treinado no COCO), Ultralytics 8.4.238 |
| Fine-tuning | backbone HGNetv2 congelado (`freeze=10`); encoder híbrido e decoder treinados |
| Resolução | 960 px |
| Otimizador | AdamW, lr0 1e-4, lrf 0.01, weight decay 1e-4, warmup 3 épocas, decaimento linear |
| Batch | 8 |
| Épocas | 40 (mosaic desligado nas 10 últimas) |
| Augmentation | online: mosaic 1.0, scale 0.5, flip horizontal 0.5; offline: 2 cópias por imagem com dano (recorte com zoom, flip, brilho, contraste, cor, desfoque) |
| Dados de treino | 1250 imagens: 375 com dano + 750 cópias aumentadas + 125 sem dano (fonte "campo", 10% do total) |
| Teste | 74 imagens com dano + 100 sem dano (nunca usadas no treino); avaliado uma vez, com o `last.pt` |
| Semente | 42 |
| Tempo de treino | 26,2 min (cerca de 38 s por época) |

## Métricas COCO no teste (pycocotools)

| Classe | AP (50:95) | AP50 | AP75 | AP pequeno | AP médio | AP grande | AR100 |
|---|---|---|---|---|---|---|---|
| **todas** | **0,074** | **0,165** | 0,061 | 0,085 | 0,096 | 0,064 | 0,416 |
| amassado | 0,054 | 0,143 | 0,028 | 0,103 | 0,059 | 0,043 | 0,339 |
| furo | 0,142 | 0,286 | 0,143 | 0,121 | 0,203 | 0,116 | 0,580 |
| ferrugem | 0,026 | 0,067 | 0,012 | 0,032 | 0,028 | 0,033 | 0,328 |

Objetos no teste por tamanho (pequeno < 32², médio até 96², grande > 96² pixels):

| Classe | pequeno | médio | grande | total |
|---|---|---|---|---|
| amassado | 40 | 139 | 46 | 225 |
| furo | 9 | 36 | 25 | 70 |
| ferrugem | 70 | 63 | 37 | 170 |

## Precisão e revocação por classe (validador do Ultralytics, no teste)

Medidas no limiar de confiança que maximiza o F1 médio (padrão do Ultralytics).

| Classe | Precisão | Revocação | AP50 | AP (50:95) |
|---|---|---|---|---|
| amassado | 0,220 | 0,267 | 0,147 | 0,055 |
| furo | 0,223 | 0,571 | 0,285 | 0,141 |
| ferrugem | 0,182 | 0,106 | 0,068 | 0,027 |
| **todas** | **0,208** | **0,315** | **0,167** | **0,075** |

## Falsos positivos nas imagens sem dano (confiança ≥ 0,25)

- 52 das 100 imagens sem dano (52%) têm pelo menos uma detecção falsa.
- Em média, 3,39 detecções falsas por imagem sem dano.
- Por classe prevista: ferrugem 192, amassado 103, furo 44.
- A maior confiança de uma detecção falsa foi 0,51.

| Fonte | Imagens | Com falso positivo | Taxa |
|---|---|---|---|
| campo | 50 | 32 | 64% |
| catálogo | 30 | 7 | 23% |
| render 3D | 18 | 12 | 67% |
| web | 2 | 1 | 50% |

## Leitura dos resultados

- **Furo** é a classe mais bem detectada (AP50 0,29, revocação 0,57).
- **Ferrugem** é a pior (AP50 0,07, revocação 0,11). Tem muitos objetos pequenos e limites pouco definidos. Também é a classe que o modelo mais inventa nas imagens sem dano.
- O AP75 é bem menor que o AP50: o modelo muitas vezes acha a região do dano, mas a caixa não coincide bem com a anotada.
- Há muitos falsos positivos em fotos reais de containers sem dano ("campo", 64%), embora o treino tenha incluído imagens dessa fonte.
- A curva de treino (`results.csv`) mostra a perda de treino caindo até o fim e um salto na perda de classificação quando o mosaic desliga (época 31). Como o treino final não valida a cada época, não há curva de validação.
- Comparação com o experimento anterior (v1: 640 px, backbone treinável, sem augmentation offline, 100 épocas): na validação dos folds, a v1 teve AP de 0,03 a 0,05 e AP50 de 0,08 a 0,14. Os conjuntos avaliados são diferentes (folds × teste), então a comparação é só indicativa.

## Limiar de confiança e caixas sobrepostas (NMS)

O limiar é só um filtro aplicado às predições: não exige retreino e não muda o AP.
Acerto = IoU ≥ 0,5 com uma caixa anotada da mesma classe. Todas as classes juntas, no teste:

| Limiar | Variante | Caixas previstas | Duplicadas | Precisão | Revocação | F1 | Sem dano com FP |
|---|---|---|---|---|---|---|---|
| 0,25 | sem NMS (RT-DETR puro) | 3513 | 2396 (68%) | 0,070 | 0,531 | 0,124 | 52% |
| 0,25 | com NMS (IoU 0,5) | 1258 | 0 | 0,183 | 0,495 | 0,267 | 52% |
| 0,30 | sem NMS | 2059 | 1415 (69%) | 0,096 | 0,424 | 0,156 | 35% |
| 0,30 | com NMS | 709 | 0 | 0,260 | 0,396 | 0,313 | 35% |
| 0,35 | sem NMS | 1187 | 805 (68%) | 0,136 | 0,346 | 0,195 | 22% |
| 0,35 | com NMS | 408 | 0 | 0,370 | 0,325 | 0,346 | 22% |

- O RT-DETR dispensa o NMS porque, no treino, cada objeto é associado a uma única query (pareamento húngaro): as
  demais queries aprendem a dar confiança baixa. Essa supressão é aprendida, e só funciona bem quando o modelo
  separa com clareza a caixa certa das duplicatas (no COCO, cerca de 0,8 contra menos de 0,1).
- Aqui o modelo é fraco (AP 0,07) e quase todas as predições ficam entre 0,25 e 0,5: caixa certa e duplicatas
  têm confiança parecida e passam juntas pelo limiar. Cerca de 68% das caixas previstas são duplicatas.
- As anotações não explicam isso: nenhuma caixa anotada tem IoU ≥ 0,5 com outra da mesma classe
  (7,4% das caixas estão dentro de uma caixa maior, como amassados pequenos dentro de um grande).
- NMS como pós-processamento elimina as duplicatas: a precisão sobe de 2,5 a 2,7 vezes e a revocação cai
  pouco (de 2 a 4 pontos). O melhor F1 é 0,35, com NMS e limiar 0,35.
- A taxa de imagens sem dano com falso positivo não muda com o NMS (ele só remove repetições). Ela cai com o
  limiar: 52% → 35% → 22%. Fotos reais (campo) e renders 3D são as fontes mais confundidas.

## Arquivos

Em `resultados/treino_final_v2/` (cópia da pasta do Drive; os pesos `.pt` não vão para o git):

- `metricas_teste_coco.csv`, `precisao_revocacao_teste.csv`, `coco_test.json`, `summary.json`, `results.csv`
- curvas e matriz de confusão do Ultralytics: `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix_normalized.png`, `results.png`
- `gt_vs_pred/`: GT × predição (conf 0,25), por imagem e painéis por classe
- `limiares/` e `limiares_nms/`: GT | 0,25 | 0,30 | 0,35, gráfico e tabela de métricas, sem e com NMS
- `nms_comparacao/`: gráfico sem × com NMS e exemplos com muitas duplicatas

Figuras do dataset em `resultados/figuras_dataset/`.
