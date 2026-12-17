# Detecção de danos em containers com RT-DETR: o que foi feito e resultados

Documento-base para montar os slides da parte aplicada. Cada seção indica as figuras e tabelas que a ilustram.
Os caminhos são relativos à pasta `resultados/`.

## 1. Objetivo

Avaliar o RT-DETR (detector baseado em transformer, sem NMS) na detecção de três tipos de dano em containers:
**amassado**, **furo** e **ferrugem**. O modelo é ajustado (fine-tuning) a partir de pesos pré-treinados no COCO.

## 2. Dataset

Fonte: `Guztavu/container-damage` (Hugging Face, acesso restrito). Duas partes: imagens com dano
(caixas anotadas nas três classes) e imagens sem dano (sem caixas).

### 2.1 Números

| Item | Valor |
|---|---|
| Imagens baixadas | 1240 |
| Cópias exatas removidas (todas sem dano) | 130 |
| Imagens após a limpeza | 1110 |
| Com dano | 449 |
| Sem dano | 661 |
| Caixas anotadas | 3499: amassado 1666, furo 515, ferrugem 1318 |

O README do dataset informa 2895 caixas; os números reais são maiores (provavelmente imagens adicionadas
depois sem atualizar o README).

Figuras: `figuras_dataset/01_exemplos_com_dano.png` (exemplos com as caixas anotadas, por classe) e
`figuras_dataset/03_composicao_dataset.png` (imagens por tipo e fonte, caixas por classe).

### 2.2 Problemas encontrados no dataset

- **Imagens sem dano de origens muito diferentes.** Pelo tamanho das imagens, elas vêm de quatro fontes:
  - **campo**: 333 fotos reais de containers em pátio, parecidas com as imagens com dano;
  - **catálogo**: 195 fotos de catálogo e propaganda, recortadas e giradas;
  - **render 3D**: 119 imagens sintéticas, container 3D sobre fundo liso;
  - **web**: 14 fotos variadas.

  Renders e catálogo são fáceis de distinguir das fotos com dano. O modelo poderia aprender "foto de pátio =
  dano" em vez de aprender o dano. Por isso, só as negativas de campo entram no treino; todas as fontes
  ficam no teste, com o resultado medido por fonte.
  Figura: `figuras_dataset/02_sem_dano_por_fonte.png`.
- **Duplicatas.** Além das 130 cópias exatas, há 241 pares de imagens quase iguais (redimensionadas ou
  espelhadas), encontrados por hash perceptual (pHash, distância de Hamming ≤ 6, também contra a imagem
  espelhada). Elas não foram removidas, mas cada grupo fica inteiro na mesma parte da divisão, para que uma
  cópia não apareça no treino e outra no teste. Figura: `figuras_dataset/04_quase_duplicatas.png`.
- **Anotações heterogêneas.** Algumas imagens têm caixas pequenas dentro de caixas maiores (7,4% das caixas),
  e o recorte da ferrugem (manchas sem borda definida) é pouco consistente entre imagens.

## 3. Metodologia

### 3.1 Divisão dos dados (semente 42)

- **Teste fixo de 15%**, separado antes de tudo e usado uma única vez, no fim: 74 imagens com dano e
  100 sem dano (50 campo, 30 catálogo, 18 render 3D, 2 web).
- Os 85% restantes foram divididos em **5 folds** para validação cruzada, estratificados por classe e
  sem duplicatas entre folds.
- O treino final usa os 5 folds juntos.

Figura: `figuras_dataset/05_divisao_treino_teste.png`.

### 3.2 Augmentation

- **Offline:** 2 cópias de cada imagem com dano do treino, gerando 750 imagens novas. Cada cópia usa:
  - um recorte com zoom (45% a 85% da imagem) que contém pelo menos um dano;
  - espelhamento horizontal;
  - variação de brilho, contraste e cor (±25%);
  - desfoque leve.

  Uma caixa é mantida se pelo menos 40% dela continua visível no recorte. O teste nunca é aumentado.
- **Online (Ultralytics):** mosaic (desligado nas 10 últimas épocas), escala e espelhamento horizontal.

| Treino final | Antes do augmentation | Depois |
|---|---|---|
| Imagens com dano | 375 | 1125 (375 originais + 750 cópias) |
| Imagens sem dano (só campo) | 125 | 125 (10% do total) |
| Total de imagens | 500 | 1250 |
| Caixas: amassado / furo / ferrugem | 1441 / 445 / 1148 | 3577 / 1167 / 2537 |

Das 561 imagens sem dano disponíveis no treino (283 campo, 165 catálogo, 101 render 3D, 12 web),
foram usadas 125, todas de campo.

Figuras: `figuras_dataset/06_treino_antes_depois_aug.png` e `figuras_dataset/07_exemplos_augmentation.png`.

### 3.3 Modelo e treino

| Item | Valor |
|---|---|
| Modelo | RT-DETR-L (`rtdetr-l.pt`, pré-treinado no COCO), biblioteca Ultralytics 8.4.238 |
| Fine-tuning | backbone HGNetv2 **congelado**; encoder híbrido (AIFI + CCFF) e decoder treinados; a camada de classes começa do zero (3 classes em vez de 80) |
| Resolução | 960 px (objetos de dano são pequenos; o RT-DETR perde em objetos pequenos) |
| Otimizador | AdamW, taxa de aprendizado 1e-4 (valor do artigo), weight decay 1e-4, warmup de 3 épocas, decaimento linear |
| Batch / épocas | 8 / 40 |
| Hardware / tempo | GPU A100 no Google Colab, 26 min (cerca de 38 s por época) |

### 3.4 Experimento anterior (v1) e o que mudou

A primeira versão usava 640 px, backbone treinável, nenhum augmentation offline e 100 épocas. Na validação
cruzada, deu AP de 0,03 a 0,05 e AP50 de 0,08 a 0,14 por fold, com o AP de validação parado enquanto a perda de
treino caía (sinal de poucos dados para um DETR). A v2 aplicou três mudanças: augmentation das imagens com
dano, resolução 960 px e backbone congelado.

Os conjuntos avaliados são diferentes (folds × teste), então a comparação é só indicativa.

### 3.5 Avaliação

- **Métricas COCO (pycocotools)**: AP (IoU 0,50:0,95), AP50, AP75, AP por tamanho de objeto e por classe.
- **Precisão, revocação e F1**: acerto = IoU ≥ 0,5 com uma caixa anotada da mesma classe, em três limiares
  de confiança (0,25, 0,30 e 0,35).
- **Falsos positivos** nas imagens sem dano, separados por fonte.

## 4. Resultados no teste

### 4.1 Métricas COCO

| Classe | AP (50:95) | AP50 | AP75 | AP pequeno | AP médio | AP grande |
|---|---|---|---|---|---|---|
| **todas** | **0,074** | **0,165** | 0,061 | 0,085 | 0,096 | 0,064 |
| amassado | 0,054 | 0,143 | 0,028 | 0,103 | 0,059 | 0,043 |
| furo | 0,142 | 0,286 | 0,143 | 0,121 | 0,203 | 0,116 |
| ferrugem | 0,026 | 0,067 | 0,012 | 0,032 | 0,028 | 0,033 |

Precisão e revocação do Ultralytics, no limiar que maximiza o F1:

| Classe | Precisão | Revocação |
|---|---|---|
| amassado | 0,22 | 0,27 |
| furo | 0,22 | 0,57 |
| ferrugem | 0,18 | 0,11 |
| todas | 0,21 | 0,31 |

- **Furo** é a classe mais bem detectada: buracos têm borda nítida e contraste alto.
- **Ferrugem** é a pior: manchas sem borda definida, muitas pequenas, anotação pouco consistente.
- **AP75 bem menor que AP50**: o modelo muitas vezes acha a região do dano, mas a caixa não coincide com a anotada.

Figuras: `treino_final_v2/BoxPR_curve.png`, `treino_final_v2/confusion_matrix_normalized.png` e
`treino_final_v2/results.png` (curvas de treino).

### 4.2 GT × predição

- `treino_final_v2/gt_vs_pred/`: GT ao lado da predição com confiança ≥ 0,25, com 4 imagens por classe e
  3 imagens sem dano. Há um painel por classe (`painel_*.png`) e a legenda de cores (`legenda.png`).
- Cores em todas as figuras: amassado em azul, furo em laranja e ferrugem em verde-água.

### 4.3 Limiar de confiança

O limiar só filtra as predições: não exige retreino e não muda o AP. A tabela abaixo mostra todas as classes,
sem NMS, ou seja, o RT-DETR puro:

| Limiar | Precisão | Revocação | F1 | Acertos | Falsos positivos | Sem dano com FP |
|---|---|---|---|---|---|---|
| 0,25 | 0,070 | 0,531 | 0,124 | 247 | 3266 | 52% |
| 0,30 | 0,096 | 0,424 | 0,156 | 197 | 1862 | 35% |
| 0,35 | 0,136 | 0,346 | 0,195 | 161 | 1026 | 22% |

Falsos positivos nas imagens sem dano, por fonte:

| Limiar | campo | catálogo | render 3D | web |
|---|---|---|---|---|
| 0,25 | 64% | 23% | 67% | 50% |
| 0,30 | 44% | 13% | 50% | 0% |
| 0,35 | 28% | 10% | 28% | 0% |

Fotos reais (campo) e renders 3D são as fontes mais confundidas com dano. O catálogo é a menos confundida.

Figuras: `treino_final_v2/limiares/grafico_limiares.png` e as comparações lado a lado (GT | 0,25 | 0,30 | 0,35):
`treino_final_v2/limiares/painel_*.png` e `comparacao_*.png`. Nelas, caixa contínua é acerto e tracejada é
falso positivo.

### 4.4 Caixas sobrepostas: o RT-DETR "sem NMS" na prática

Nas predições, muitas caixas aparecem sobrepostas sobre o mesmo dano, embora o RT-DETR seja apresentado como
dispensando o NMS.

- **Medida:** 68% das caixas previstas são duplicatas, isto é, têm IoU ≥ 0,5 com outra caixa da mesma classe
  mais confiante. As anotações não explicam isso: nenhuma caixa anotada tem IoU ≥ 0,5 com outra da mesma classe.
- **Explicação:** no treino do RT-DETR, cada objeto é associado a uma única query (pareamento húngaro, um-para-um).
  As outras queries sobre o mesmo objeto aprendem a dar confiança baixa. A supressão de duplicatas é, portanto,
  **aprendida**, e só funciona quando o modelo separa com clareza a caixa certa (no COCO, cerca de 0,8) das
  duplicatas (menos de 0,1). Com poucos dados e pouco treino, o nosso modelo dá confiança parecida (0,25 a 0,5)
  à caixa certa e às duplicatas, e o limiar não as separa.
- **Teste com NMS** (pós-processamento, IoU 0,5):

| Limiar | Variante | Caixas | Precisão | Revocação | F1 |
|---|---|---|---|---|---|
| 0,25 | sem NMS | 3513 | 0,070 | 0,531 | 0,124 |
| 0,25 | com NMS | 1258 | 0,183 | 0,495 | 0,267 |
| 0,30 | sem NMS | 2059 | 0,096 | 0,424 | 0,156 |
| 0,30 | com NMS | 709 | 0,260 | 0,396 | 0,313 |
| 0,35 | sem NMS | 1187 | 0,136 | 0,346 | 0,195 |
| 0,35 | com NMS | 408 | 0,370 | 0,325 | 0,346 |

A precisão sobe de 2,5 a 2,7 vezes e a revocação cai só de 2 a 4 pontos. O melhor resultado é com NMS e limiar
0,35: F1 0,35, com precisão 0,37 e revocação 0,32. Por classe, nesse ponto:

| Classe | Precisão | Revocação | F1 |
|---|---|---|---|
| amassado | 0,39 | 0,34 | 0,36 |
| furo | 0,51 | 0,59 | 0,55 |
| ferrugem | 0,26 | 0,20 | 0,22 |

O NMS não muda a taxa de imagens sem dano com falso positivo, porque só remove repetições.

Figuras: `treino_final_v2/nms_comparacao/nms_metricas.png` e `nms_exemplo_*.png`. Num dos exemplos, 124 caixas
viram 32 com os mesmos 9 acertos. Também há `treino_final_v2/limiares_nms/`.

## 5. Conclusões

1. O pipeline completo funciona de ponta a ponta:
   - download e limpeza do dataset;
   - divisão sem vazamento;
   - augmentation;
   - fine-tuning do RT-DETR;
   - avaliação COCO;
   - análise por fonte e por limiar.
2. O desempenho ainda é baixo (AP 0,074, AP50 0,165), o que é esperado para um DETR com 375 imagens originais e
   40 épocas: transformers de detecção precisam de muitos dados e de treino longo.
3. Furo é detectável (F1 0,55 com NMS); ferrugem é o maior desafio.
4. O dataset tem problemas relevantes: negativas de origens diferentes, duplicatas e anotações heterogêneas.
   Separar as negativas por fonte mostrou que fotos reais e renders 3D geram mais falsos positivos.
5. A vantagem "sem NMS" do RT-DETR depende de o modelo estar bem treinado. Neste cenário de poucos dados, um NMS
   simples ainda dobra o F1.

## 6. Limitações e próximos passos

- **Treino:** uma única rodada de treino final, sem validação cruzada completa da v2 e sem busca de
  hiperparâmetros. A infraestrutura de ambas está pronta: 5 folds e Optuna com poda.
- **Ablação** do número de imagens sem dano no treino (0%, 10% ou todas) e da inclusão de outras fontes de
  negativas. A infraestrutura também está pronta.
- **Mais épocas** ou descongelar o backbone na fase final do treino.
- **Comparar** com um detector com NMS (por exemplo, YOLO) no mesmo protocolo, como referência.
- **Revisar as anotações** da ferrugem e das caixas aninhadas.

## 7. Sugestão de roteiro dos slides

| Slide | Conteúdo | Figura |
|---|---|---|
| 1 | Objetivo e classes | `figuras_dataset/01_exemplos_com_dano.png` |
| 2 | Composição do dataset | `figuras_dataset/03_composicao_dataset.png` |
| 3 | Problema: negativas de origens diferentes | `figuras_dataset/02_sem_dano_por_fonte.png` |
| 4 | Problema: duplicatas | `figuras_dataset/04_quase_duplicatas.png` |
| 5 | Divisão sem vazamento | `figuras_dataset/05_divisao_treino_teste.png` |
| 6 | Augmentation | `figuras_dataset/07_exemplos_augmentation.png` e `06_treino_antes_depois_aug.png` |
| 7 | Modelo e configuração do treino | tabela da seção 3.3 |
| 8 | Métricas no teste, por classe | tabela 4.1 e `treino_final_v2/BoxPR_curve.png` |
| 9 | GT × predição | `treino_final_v2/gt_vs_pred/painel_*.png` |
| 10 | Efeito do limiar de confiança | `treino_final_v2/limiares/grafico_limiares.png` e um `painel_*.png` |
| 11 | Falsos positivos por fonte | tabela da seção 4.3 e `treino_final_v2/limiares/painel_sem_dano.png` |
| 12 | Caixas sobrepostas e NMS | `treino_final_v2/nms_comparacao/nms_exemplo_*.png` e `nms_metricas.png` |
| 13 | Conclusões e próximos passos | seções 5 e 6 |

## 8. Como reproduzir

- **Código:** `scripts/`.
- **Notebook do Colab:** `notebooks/treino_colab.ipynb`. O plano rápido está descrito no topo do notebook.
- **Figuras do dataset**, geradas localmente: `python scripts/slides_dataset.py --out resultados/figuras_dataset`.
- **Comparação de limiares**, no Colab: `python scripts/slides_limiares.py --weights .../last.pt --out .../limiares`
  (acrescente `--nms 0.5` para a versão com NMS).
- **Comparação sem × com NMS**, a partir das predições salvas:
  `python scripts/slides_nms.py --preds resultados/treino_final_v2/limiares/predicoes.json --out resultados/treino_final_v2/nms_comparacao`.
- **Semente:** 42 em todas as etapas.
