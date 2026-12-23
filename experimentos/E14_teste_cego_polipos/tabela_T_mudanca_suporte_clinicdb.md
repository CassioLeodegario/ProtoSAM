# Exp. 14 — Mudança de fonte do suporte (C00-C19 do CVC-ClinicDB -> T Kvasir, 100 imgs, 672 px, CCA=1)

Conjunto T, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade 48x48) | 20 | 0,512 ± 0,114 | 0,597 ± 0,145 | — | — | — |
| DINOv2-S congelado (grade 48x48) | 20 | 0,516 ± 0,122 | 0,578 ± 0,170 | +0,004 [-0,029; +0,042] (med -0,017; p=0,8124) | -0,019 [-0,066; +0,028] (med -0,012; p=0,3488) | 7/20 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 20 | 0,368 ± 0,116 | 0,447 ± 0,177 | -0,144 [-0,184; -0,104] (med -0,128; p=5,7e-06) | -0,149 [-0,210; -0,090] (med -0,131; p=0,0002) | 2/20 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,503 ± 0,142 | 0,575 ± 0,179 | -0,008 [-0,048; +0,034] (med -0,020; p=0,5217) | -0,021 [-0,074; +0,030] (med -0,010; p=0,4980) | 9/20 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,478 ± 0,137 | 0,546 ± 0,182 | -0,034 [-0,071; +0,007] (med -0,043; p=0,0696) | -0,050 [-0,101; -0,000] (med -0,033; p=0,0583) | 6/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,482 ± 0,127 | 0,547 ± 0,170 | -0,030 [-0,066; +0,010] (med -0,046; p=0,0759) | -0,049 [-0,099; +0,001] (med -0,033; p=0,0240) | 5/20 |

Registros usados: R1120 a R1239 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
