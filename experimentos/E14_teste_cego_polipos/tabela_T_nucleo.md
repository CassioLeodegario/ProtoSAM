# Exp. 14 — Conjunto de teste T (Kvasir, 100 imgs, S00-S19): Núcleo DINOv2-L/S e VMamba-T congelado vs. EFT-SAM 3 sementes (672 px, CCA=1)

Conjunto T, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade 48x48) | 20 | 0,616 ± 0,124 | 0,690 ± 0,174 | — | — | — |
| DINOv2-S congelado (grade 48x48) | 20 | 0,586 ± 0,121 | 0,642 ± 0,170 | -0,030 [-0,051; -0,012] (med -0,021; p=0,0064) | -0,048 [-0,080; -0,021] (med -0,021; p=0,0056) | 6/20 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 20 | 0,472 ± 0,077 | 0,559 ± 0,142 | -0,144 [-0,174; -0,109] (med -0,163; p=1,3e-05) | -0,131 [-0,183; -0,076] (med -0,135; p=0,0003) | 2/20 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,591 ± 0,099 | 0,667 ± 0,123 | -0,025 [-0,052; +0,002] (med -0,028; p=0,0441) | -0,022 [-0,058; +0,020] (med -0,048; p=0,0328) | 4/20 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 20 | 0,566 ± 0,098 | 0,649 ± 0,129 | -0,050 [-0,078; -0,022] (med -0,054; p=0,0027) | -0,041 [-0,081; +0,004] (med -0,050; p=0,0532) | 6/20 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 20 | 0,563 ± 0,096 | 0,643 ± 0,125 | -0,054 [-0,085; -0,022] (med -0,048; p=0,0037) | -0,047 [-0,088; -0,001] (med -0,067; p=0,0362) | 5/20 |

Registros usados: R0900 a R1019 (120 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
