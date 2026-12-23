# Exp. 14 — Confirmação cega do Exp. 8 em T (Kvasir, 100 imgs, S00-S19): Sementes individuais (1234, 2026, 3037) de VMamba-T vs. MambaOut-T (672 px, grade 32x32, CCA=1)

Conjunto T, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,591 ± 0,099 | 0,667 ± 0,123 | — | — | — |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,566 ± 0,098 | 0,649 ± 0,129 | -0,025 [-0,032; -0,017] (med -0,027; p=1,9e-05) | -0,018 [-0,031; -0,005] (med -0,022; p=0,0192) | 6/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,563 ± 0,096 | 0,643 ± 0,125 | -0,029 [-0,038; -0,019] (med -0,025; p=1,3e-05) | -0,024 [-0,038; -0,011] (med -0,024; p=0,0032) | 5/20 |
| MambaOut-T EFT-SAM s1234 (p=7000, e3/ln_unitaria) | 20 | 0,612 ± 0,103 | 0,679 ± 0,116 | +0,021 [-0,007; +0,050] (med +0,032; p=0,1536) | +0,011 [-0,023; +0,048] (med +0,008; p=0,5706) | 11/20 |
| MambaOut-T EFT-SAM s2026 (p=7000, e3/ln_unitaria) | 20 | 0,613 ± 0,110 | 0,673 ± 0,118 | +0,022 [-0,005; +0,051] (med +0,023; p=0,1536) | +0,006 [-0,030; +0,043] (med +0,009; p=1,0000) | 11/20 |
| MambaOut-T EFT-SAM s3037 (p=7000, e3/ln_unitaria) | 20 | 0,603 ± 0,115 | 0,660 ± 0,127 | +0,012 [-0,017; +0,042] (med +0,030; p=0,6215) | -0,007 [-0,041; +0,026] (med -0,001; p=0,5217) | 10/20 |

Registros usados: R0960 a R1119 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
