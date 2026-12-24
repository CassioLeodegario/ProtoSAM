# Exp. 14 — Conjunto de teste T_colondb (CVC-ColonDB, 380 imgs, S00-S19, OOD): Núcleo DINOv2-L/S e VMamba-T congelado vs. EFT-SAM 3 sementes (672 px, CCA=1)

Conjunto T_colondb, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade 48x48) | 20 | 0,408 ± 0,119 | 0,492 ± 0,176 | — | — | — |
| DINOv2-S congelado (grade 48x48) | 20 | 0,371 ± 0,110 | 0,419 ± 0,165 | -0,037 [-0,058; -0,017] (med -0,024; p=0,0023) | -0,074 [-0,106; -0,044] (med -0,051; p=4,8e-05) | 1/20 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 20 | 0,278 ± 0,075 | 0,347 ± 0,121 | -0,130 [-0,163; -0,096] (med -0,140; p=3,8e-06) | -0,145 [-0,194; -0,095] (med -0,153; p=0,0001) | 4/20 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,387 ± 0,095 | 0,446 ± 0,130 | -0,021 [-0,053; +0,011] (med -0,018; p=0,1769) | -0,047 [-0,100; +0,006] (med -0,069; p=0,1327) | 7/20 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,352 ± 0,090 | 0,403 ± 0,126 | -0,056 [-0,090; -0,023] (med -0,050; p=0,0064) | -0,089 [-0,144; -0,038] (med -0,109; p=0,0037) | 6/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,362 ± 0,093 | 0,409 ± 0,129 | -0,046 [-0,081; -0,013] (med -0,044; p=0,0192) | -0,084 [-0,139; -0,031] (med -0,093; p=0,0083) | 5/20 |

Registros usados: R1360 a R1479 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
