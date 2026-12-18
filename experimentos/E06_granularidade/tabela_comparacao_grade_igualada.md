# Exp. 6 — Comparação sob Grade do ALP igualada em 32x32 (672 px, CCA=1, 20 suportes)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade 32x32) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade 32x32) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade 32x32) | 20 | 0,590 ± 0,121 | 0,657 ± 0,174 | — | — | — |
| DINOv2-S congelado (grade 32x32) | 20 | 0,550 ± 0,113 | 0,604 ± 0,176 | -0,039 [-0,062; -0,019] (med -0,040; p=0,0020) | -0,053 [-0,085; -0,025] (med -0,044; p=0,0020) | 3/20 |
| VMamba-T congelado (grade 32x32) | 20 | 0,447 ± 0,075 | 0,536 ± 0,140 | -0,143 [-0,176; -0,105] (med -0,172; p=1,3e-05) | -0,121 [-0,168; -0,071] (med -0,143; p=0,0003) | 3/20 |
| VMamba-T EFT-SAM s1234 (grade 32x32) | 20 | 0,566 ± 0,098 | 0,646 ± 0,133 | -0,024 [-0,049; +0,003] (med -0,035; p=0,1054) | -0,012 [-0,047; +0,030] (med -0,028; p=0,1429) | 5/20 |

Registros usados: R0186 a R0585 (80 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
