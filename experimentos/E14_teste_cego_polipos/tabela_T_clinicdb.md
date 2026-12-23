# Exp. 14 — Conjunto de teste T_clinicdb (CVC-ClinicDB, 62 imgs, S00-S19): Núcleo DINOv2-L/S e VMamba-T congelado vs. EFT-SAM 3 sementes (672 px, CCA=1)

Conjunto T_clinicdb, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade 48x48) | 20 | 0,481 ± 0,120 | 0,549 ± 0,170 | — | — | — |
| DINOv2-S congelado (grade 48x48) | 20 | 0,449 ± 0,119 | 0,512 ± 0,183 | -0,032 [-0,056; -0,011] (med -0,030; p=0,0153) | -0,037 [-0,072; -0,005] (med -0,022; p=0,0759) | 6/20 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 20 | 0,353 ± 0,073 | 0,431 ± 0,124 | -0,129 [-0,160; -0,096] (med -0,142; p=9,5e-06) | -0,119 [-0,164; -0,071] (med -0,145; p=0,0003) | 3/20 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,480 ± 0,105 | 0,565 ± 0,139 | -0,001 [-0,026; +0,023] (med -0,002; p=0,7841) | +0,016 [-0,017; +0,053] (med +0,010; p=0,5706) | 11/20 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,450 ± 0,098 | 0,536 ± 0,134 | -0,031 [-0,057; -0,008] (med -0,024; p=0,0362) | -0,013 [-0,047; +0,021] (med -0,008; p=0,4091) | 9/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,460 ± 0,099 | 0,547 ± 0,133 | -0,021 [-0,049; +0,008] (med -0,009; p=0,2024) | -0,002 [-0,038; +0,037] (med -0,013; p=0,7012) | 9/20 |

Registros usados: R1240 a R1359 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
