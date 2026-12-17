# Números do dataset

## Limpeza

| Item | Imagens |
|---|---|
| baixadas | 1240 |
| cópias exatas removidas (todas sem dano) | 130 |
| após a limpeza | 1110 |
| com dano | 449 |
| sem dano | 661 |
| pares quase duplicados (mantidos, na mesma parte da divisão) | 241 |

## Sem dano por fonte

| Fonte | Total | Disponíveis no treino | Usadas no treino final | No teste |
|---|---|---|---|---|
| campo (fotos reais) | 333 | 283 | 125 | 50 |
| catálogo | 195 | 165 | 0 | 30 |
| render 3D | 119 | 101 | 0 | 18 |
| web | 14 | 12 | 0 | 2 |

## Caixas anotadas por classe (todas as imagens)

| Classe | Caixas |
|---|---|
| amassado | 1666 |
| furo | 515 |
| ferrugem | 1318 |
| total | 3499 |

## Treino final (trainval_neg10.txt)

| | Antes do augmentation | Depois |
|---|---|---|
| imagens com dano | 375 | 1125 (375 originais + 750 cópias) |
| imagens sem dano (campo) | 125 | 125 |
| total de imagens | 500 | 1250 |
| caixas de amassado | 1441 | 3577 |
| caixas de furo | 445 | 1167 |
| caixas de ferrugem | 1148 | 2537 |

As cópias aumentadas saem só das imagens com dano do treino; o teste nunca é aumentado.

## Teste

| com dano | 74 |
|---|---|
| sem dano, campo (fotos reais) | 50 |
| sem dano, catálogo | 30 |
| sem dano, render 3D | 18 |
| sem dano, web | 2 |
