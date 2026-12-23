# Exp. 14 — Confirmação cega da tríade H1 em T (Kvasir, 100 imgs, S00-S19, s1234 vs. s1234, 672 px, grade 32x32, CCA=1)

Conjunto T, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,591 ± 0,099 | 0,667 ± 0,123 | — | — | — |
| ConvNeXt-T EFT-SAM s1234 vencedor (p=2000, e3/ln_unitaria) | 20 | 0,587 ± 0,102 | 0,665 ± 0,123 | -0,004 [-0,034; +0,026] (med -0,009; p=0,7012) | -0,002 [-0,038; +0,033] (med -0,001; p=0,9854) | 10/20 |
| Swin-T EFT-SAM s1234 vencedor (p=10000, e3/checkpoint) | 20 | 0,601 ± 0,092 | 0,659 ± 0,121 | +0,010 [-0,016; +0,034] (med +0,014; p=0,2162) | -0,008 [-0,036; +0,020] (med -0,007; p=0,6215) | 8/20 |
| VMamba-T congelado (e2/sem_norm) | 20 | 0,472 ± 0,077 | 0,559 ± 0,142 | -0,119 [-0,144; -0,093] (med -0,132; p=1,9e-06) | -0,109 [-0,146; -0,073] (med -0,102; p=1,9e-06) | 0/20 |

Registros usados: R0940 a R1059 (80 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
