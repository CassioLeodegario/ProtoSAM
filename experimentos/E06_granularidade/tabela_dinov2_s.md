# Exp. 6 — DINOv2-S congelado: grade nativa 48x48 vs. Grade do ALP 32x32 (20 suportes, validação)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-S nativo (672 px, grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-S nativo (672 px, grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-S nativo (672 px, grade 48x48) | 20 | 0,552 ± 0,114 | 0,617 ± 0,177 | — | — | — |
| DINOv2-S reamostrado (672 px, grade 32x32) | 20 | 0,550 ± 0,113 | 0,604 ± 0,176 | -0,002 [-0,009; +0,004] (med -0,001; p=0,7562) | -0,012 [-0,020; -0,005] (med -0,011; p=0,0037) | 5/20 |

Registros usados: R0446 a R0585 (40 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
