# Exp. 6 — DINOv2-L congelado: grade nativa 48x48 vs. Grade do ALP 32x32 (20 suportes, validação)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L nativo (672 px, grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L nativo (672 px, grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L nativo (672 px, grade 48x48) | 20 | 0,587 ± 0,119 | 0,668 ± 0,177 | — | — | — |
| DINOv2-L reamostrado (672 px, grade 32x32) | 20 | 0,590 ± 0,121 | 0,657 ± 0,174 | +0,003 [-0,007; +0,012] (med +0,006; p=0,4304) | -0,010 [-0,022; +0,000] (med -0,005; p=0,0973) | 7/20 |

Registros usados: R0146 a R0565 (40 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
