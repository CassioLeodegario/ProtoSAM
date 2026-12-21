# Exp. 8 — Sementes individuais (1234, 2026, 3037): VMamba-T vs. MambaOut-T EFT-SAM (672 px, grade 32x32, CCA=1, 20 suportes)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,566 ± 0,098 | 0,646 ± 0,133 | — | — | — |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,537 ± 0,097 | 0,617 ± 0,136 | -0,029 [-0,037; -0,021] (med -0,032; p=9,5e-06) | -0,029 [-0,041; -0,017] (med -0,024; p=0,0002) | 2/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,536 ± 0,096 | 0,620 ± 0,134 | -0,030 [-0,039; -0,021] (med -0,033; p=1,9e-06) | -0,025 [-0,037; -0,014] (med -0,029; p=0,0006) | 4/20 |
| MambaOut-T EFT-SAM s1234 (p=7000, e3/ln_unitaria) | 20 | 0,592 ± 0,087 | 0,665 ± 0,109 | +0,026 [-0,006; +0,060] (med +0,025; p=0,1536) | +0,019 [-0,023; +0,063] (med +0,008; p=0,5217) | 11/20 |
| MambaOut-T EFT-SAM s2026 (p=7000, e3/ln_unitaria) | 20 | 0,585 ± 0,089 | 0,654 ± 0,110 | +0,019 [-0,010; +0,051] (med +0,015; p=0,1769) | +0,008 [-0,029; +0,049] (med -0,003; p=1,0000) | 10/20 |
| MambaOut-T EFT-SAM s3037 (p=7000, e3/ln_unitaria) | 20 | 0,581 ± 0,095 | 0,650 ± 0,113 | +0,015 [-0,014; +0,045] (med +0,026; p=0,3884) | +0,004 [-0,035; +0,046] (med -0,001; p=1,0000) | 10/20 |

Registros usados: R0186 a R0899 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
