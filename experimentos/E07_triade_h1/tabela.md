# Exp. 7 — Tríade controlada ImageNet-1k: VMamba-T vs. ConvNeXt-T e Swin-T (672 px, grade 32x32, CCA=1, 20 suportes)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,566 ± 0,098 | 0,646 ± 0,133 | — | — | — |
| ConvNeXt-T EFT-SAM s1234 vencedor (p=2000, e3/ln_unitaria) | 20 | 0,570 ± 0,089 | 0,654 ± 0,114 | +0,004 [-0,027; +0,035] (med -0,006; p=0,9854) | +0,009 [-0,032; +0,053] (med -0,011; p=0,9854) | 8/20 |
| Swin-T EFT-SAM s1234 vencedor (p=10000, e3/checkpoint) | 20 | 0,577 ± 0,097 | 0,641 ± 0,116 | +0,011 [-0,017; +0,038] (med +0,022; p=0,3683) | -0,005 [-0,035; +0,030] (med -0,009; p=0,6215) | 9/20 |
| ConvNeXt-T EFT-SAM s1234 leitura fixa (p=2000, e2/sem_norm) | 20 | 0,428 ± 0,142 | 0,497 ± 0,191 | -0,138 [-0,185; -0,091] (med -0,128; p=4,8e-05) | -0,149 [-0,214; -0,083] (med -0,140; p=0,0005) | 3/20 |
| Swin-T EFT-SAM s1234 leitura fixa (p=10000, e2/sem_norm) | 20 | 0,569 ± 0,089 | 0,655 ± 0,137 | +0,003 [-0,016; +0,026] (med -0,007; p=0,9273) | +0,009 [-0,020; +0,042] (med +0,011; p=0,7285) | 12/20 |
| VMamba-T congelado (e2/sem_norm) | 20 | 0,447 ± 0,075 | 0,536 ± 0,140 | -0,119 [-0,142; -0,094] (med -0,125; p=1,9e-06) | -0,110 [-0,146; -0,073] (med -0,103; p=1,9e-06) | 0/20 |
| ConvNeXt-T congelado (e2/sem_norm) | 20 | 0,372 ± 0,085 | 0,442 ± 0,140 | -0,194 [-0,230; -0,155] (med -0,197; p=1,9e-06) | -0,203 [-0,259; -0,145] (med -0,193; p=1,3e-05) | 2/20 |
| Swin-T congelado (e2/sem_norm) | 20 | 0,434 ± 0,060 | 0,537 ± 0,126 | -0,132 [-0,161; -0,101] (med -0,143; p=9,5e-06) | -0,109 [-0,150; -0,064] (med -0,124; p=0,0001) | 2/20 |

Registros usados: R0186 a R0821 (160 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
