# Exp. 1 — DINOv2-L com a CCA desligada e ligada (20 suportes, validação)

Conjunto V, CCA indicada em cada linha. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. CCA desligada [IC 95%] (med; p) | Δ dice_sam vs. CCA desligada [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| CCA desligada | 20 | 0,587 ± 0,119 | 0,616 ± 0,189 | — | — | — |
| CCA ligada | 20 | 0,587 ± 0,119 | 0,668 ± 0,177 | +0,000 [+0,000; +0,000] (med +0,000; p=1,0000) | +0,052 [+0,038; +0,066] (med +0,049; p=9,5e-06) | 19/20 |

Registros usados: R0085 a R0165 (40 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
