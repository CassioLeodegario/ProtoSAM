# Exp. 14 — Conjunto de teste T_etis (ETIS-LaribPolypDB, 196 imgs, S00-S19, OOD): Núcleo DINOv2-L/S e VMamba-T congelado vs. EFT-SAM 3 sementes (672 px, CCA=1)

Conjunto T_etis, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade 48x48) | 20 | 0,367 ± 0,135 | 0,441 ± 0,188 | — | — | — |
| DINOv2-S congelado (grade 48x48) | 20 | 0,280 ± 0,102 | 0,318 ± 0,148 | -0,087 [-0,118; -0,059] (med -0,076; p=1,9e-05) | -0,123 [-0,168; -0,081] (med -0,107; p=1,9e-05) | 1/20 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 20 | 0,218 ± 0,065 | 0,278 ± 0,106 | -0,149 [-0,187; -0,110] (med -0,159; p=2,7e-05) | -0,163 [-0,214; -0,110] (med -0,157; p=6,3e-05) | 3/20 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,341 ± 0,116 | 0,398 ± 0,162 | -0,026 [-0,062; +0,008] (med -0,021; p=0,2162) | -0,043 [-0,094; +0,010] (med -0,062; p=0,1769) | 7/20 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,316 ± 0,115 | 0,369 ± 0,159 | -0,051 [-0,089; -0,015] (med -0,037; p=0,0192) | -0,072 [-0,126; -0,016] (med -0,079; p=0,0192) | 5/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,320 ± 0,116 | 0,370 ± 0,161 | -0,048 [-0,087; -0,009] (med -0,053; p=0,0296) | -0,071 [-0,125; -0,014] (med -0,074; p=0,0153) | 5/20 |

Registros usados: R1480 a R1599 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
