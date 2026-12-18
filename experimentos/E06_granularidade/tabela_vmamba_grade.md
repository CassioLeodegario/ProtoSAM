# Exp. 6 — VMamba-Tiny adaptado (EFT-SAM, passo 4000, semente 1234): Grade do ALP 32x32 vs. 42x42 e 48x48 (gatilho H3a)

Conjunto V, CCA ligada. Gerado de resultados/registro.csv; não edite à mão.

| Configuração | Suportes | dice_alp (média ± dp) | dice_sam (média ± dp) | Δ dice_alp vs. VMamba-T EFT-SAM (672 px, grade 32x32) [IC 95%] (med; p) | Δ dice_sam vs. VMamba-T EFT-SAM (672 px, grade 32x32) [IC 95%] (med; p) | Suportes em que ganha |
|---|---|---|---|---|---|---|
| VMamba-T EFT-SAM (672 px, grade 32x32) | 20 | 0,566 ± 0,098 | 0,646 ± 0,133 | — | — | — |
| VMamba-T EFT-SAM (672 px, grade nativa 42x42) | 20 | 0,553 ± 0,093 | 0,648 ± 0,136 | -0,013 [-0,024; -0,001] (med -0,015; p=0,0094) | +0,002 [-0,012; +0,020] (med -0,008; p=0,6215) | 8/20 |
| VMamba-T EFT-SAM (768 px, grade nativa 48x48) | 20 | 0,544 ± 0,085 | 0,637 ± 0,128 | -0,022 [-0,033; -0,010] (med -0,026; p=0,0073) | -0,009 [-0,025; +0,013] (med -0,015; p=0,0136) | 3/20 |

Registros usados: R0186 a R0625 (60 linhas).
Diferença pareada nos suportes comuns; IC 95% por bootstrap (10000 reamostras, semente 20261111); p por Wilcoxon pareado bilateral. "Suportes em que ganha" refere-se a dice_sam.
