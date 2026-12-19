# Exp. 7 — Tríade controlada ImageNet-1k congelada (e2/sem_norm, 672 px, grade 32x32, CCA=1, 20 suportes)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T congelado (e2/sem_norm) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T congelado (e2/sem_norm) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T congelado (e2/sem_norm) | 20 | 0,447 ± 0,075 | 0,536 ± 0,140 | — | — | — |
| ConvNeXt-T congelado (e2/sem_norm) | 20 | 0,372 ± 0,085 | 0,442 ± 0,140 | -0,076 [-0,102; -0,050] (med -0,074; p=4,8e-05) | -0,094 [-0,143; -0,045] (med -0,094; p=0,0023) | 4/20 |
| Swin-T congelado (e2/sem_norm) | 20 | 0,434 ± 0,060 | 0,537 ± 0,126 | -0,013 [-0,029; +0,003] (med -0,013; p=0,1429) | +0,001 [-0,032; +0,036] (med -0,006; p=0,7562) | 8/20 |
| MambaOut-T congelado (e2/sem_norm) | 20 | 0,380 ± 0,063 | 0,444 ± 0,119 | -0,067 [-0,086; -0,049] (med -0,060; p=3,8e-06) | -0,092 [-0,124; -0,062] (med -0,086; p=1,9e-05) | 1/20 |

Registros usados: R0486 a R0685 (80 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
