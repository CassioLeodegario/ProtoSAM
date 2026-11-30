# Exp. 0 (exemplo) — VMamba-Tiny pré-treinado × EFT-SP 256 px, 20 suportes

Conjunto V, CCA desligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. Pré-treinado [IC 95%] (med; p) | Δ dice_sam vs. Pré-treinado [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| Pré-treinado | 20 | 0,351 ± 0,063 | 0,375 ± 0,110 | — | — | — |
| EFT-SP 256, passo 2000 | 20 | 0,399 ± 0,114 | 0,436 ± 0,149 | +0,048 [+0,013; +0,081] (med +0,065; p=0,0136) | +0,061 [+0,014; +0,105] (med +0,048; p=0,0136) | 16/20 |

Registros usados: R0042 a R0081 (40 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
