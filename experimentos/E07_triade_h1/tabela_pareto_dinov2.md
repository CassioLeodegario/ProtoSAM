# Exp. 7 e 8 — Fronteira de qualidade em V frente ao DINOv2-L congelado (672 px, CCA=1, 20 suportes)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. DINOv2-L congelado (grade nativa 48x48) [IC 95%] (med; p) | Δ dice_sam vs. DINOv2-L congelado (grade nativa 48x48) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| DINOv2-L congelado (grade nativa 48x48) | 20 | 0,587 ± 0,119 | 0,668 ± 0,177 | — | — | — |
| DINOv2-L congelado (grade 32x32) | 20 | 0,590 ± 0,121 | 0,657 ± 0,174 | +0,003 [-0,007; +0,012] (med +0,006; p=0,4304) | -0,010 [-0,022; +0,000] (med -0,005; p=0,0973) | 7/20 |
| DINOv2-S congelado (grade nativa 48x48) | 20 | 0,552 ± 0,114 | 0,617 ± 0,177 | -0,035 [-0,056; -0,016] (med -0,035; p=0,0027) | -0,051 [-0,087; -0,020] (med -0,043; p=0,0064) | 4/20 |
| DINOv2-S congelado (grade 32x32) | 20 | 0,550 ± 0,113 | 0,604 ± 0,176 | -0,037 [-0,060; -0,017] (med -0,026; p=0,0027) | -0,063 [-0,101; -0,031] (med -0,041; p=0,0020) | 4/20 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 20 | 0,566 ± 0,098 | 0,646 ± 0,133 | -0,021 [-0,048; +0,006] (med -0,028; p=0,1231) | -0,022 [-0,063; +0,024] (med -0,028; p=0,0973) | 6/20 |
| ConvNeXt-T EFT-SAM s1234 vencedor (p=2000, e3/ln_unitaria) | 20 | 0,570 ± 0,089 | 0,654 ± 0,114 | -0,017 [-0,058; +0,027] (med -0,021; p=0,1650) | -0,013 [-0,070; +0,052] (med -0,036; p=0,1231) | 7/20 |
| Swin-T EFT-SAM s1234 vencedor (p=10000, e3/checkpoint) | 20 | 0,577 ± 0,097 | 0,641 ± 0,116 | -0,011 [-0,042; +0,021] (med -0,017; p=0,7285) | -0,026 [-0,071; +0,021] (med -0,022; p=0,2024) | 7/20 |
| MambaOut-T EFT-SAM s1234 vencedor (p=7000, e3/ln_unitaria) | 20 | 0,592 ± 0,087 | 0,665 ± 0,109 | +0,005 [-0,034; +0,048] (med -0,005; p=0,8124) | -0,003 [-0,056; +0,062] (med -0,032; p=0,2611) | 7/20 |
| VMamba-T congelado (e2/sem_norm) | 20 | 0,447 ± 0,075 | 0,536 ± 0,140 | -0,140 [-0,170; -0,105] (med -0,169; p=1,3e-05) | -0,131 [-0,178; -0,080] (med -0,154; p=0,0002) | 3/20 |
| ConvNeXt-T congelado (e2/sem_norm) | 20 | 0,372 ± 0,085 | 0,442 ± 0,140 | -0,216 [-0,255; -0,172] (med -0,237; p=5,7e-06) | -0,225 [-0,295; -0,147] (med -0,224; p=0,0001) | 2/20 |
| Swin-T congelado (e2/sem_norm) | 20 | 0,434 ± 0,060 | 0,537 ± 0,126 | -0,153 [-0,189; -0,112] (med -0,178; p=1,9e-05) | -0,130 [-0,188; -0,068] (med -0,141; p=0,0012) | 3/20 |
| MambaOut-T congelado (e2/sem_norm) | 20 | 0,380 ± 0,063 | 0,444 ± 0,119 | -0,207 [-0,248; -0,161] (med -0,218; p=5,7e-06) | -0,224 [-0,284; -0,157] (med -0,253; p=3,6e-05) | 2/20 |

Registros usados: R0146 a R0840 (240 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
