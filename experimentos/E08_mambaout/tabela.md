# Exp. 8 — Controle estrutural sem SS2D: VMamba-T vs. MambaOut-T (672 px, grade 32x32, CCA=1, 20 suportes)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,566 ± 0,098 | 0,646 ± 0,133 | — | — | — |
| MambaOut-T EFT-SAM s1234 vencedor (p=7000, e3/ln_unitaria) | 20 | 0,592 ± 0,087 | 0,665 ± 0,109 | +0,026 [-0,006; +0,060] (med +0,025; p=0,1536) | +0,019 [-0,023; +0,063] (med +0,008; p=0,5217) | 11/20 |
| MambaOut-T EFT-SAM s1234 leitura fixa (p=7000, e2/sem_norm) | 20 | 0,566 ± 0,097 | 0,651 ± 0,140 | +0,000 [-0,025; +0,028] (med -0,005; p=0,7285) | +0,005 [-0,036; +0,048] (med -0,001; p=0,9854) | 10/20 |
| VMamba-T congelado (e2/sem_norm) | 20 | 0,447 ± 0,075 | 0,536 ± 0,140 | -0,119 [-0,142; -0,094] (med -0,125; p=1,9e-06) | -0,110 [-0,146; -0,073] (med -0,103; p=1,9e-06) | 0/20 |
| MambaOut-T congelado (e2/sem_norm) | 20 | 0,380 ± 0,063 | 0,444 ± 0,119 | -0,186 [-0,219; -0,152] (med -0,183; p=1,9e-06) | -0,202 [-0,250; -0,155] (med -0,190; p=1,9e-06) | 0/20 |

Registros usados: R0186 a R0859 (100 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
