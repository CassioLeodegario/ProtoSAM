# Exp. 6 — Granularidade espacial do mapa entregue ao ALP (`Grade do ALP`: `32×32`, `42×42`, `48×48`)

Escrita em 16/12/2026, antes de rodar, copiando estritamente as regras de `protocolo/hipoteses_v1.md` (§3.H1 e §3.H3a).

- **Pergunta**: quanto da diferença entre `DINOv2` congelado (grade nativa `48×48` a `672 px`) e `VMamba-Tiny` adaptado (grade `32×32` por interpolação da grade nativa `42×42` do estágio 2 a `672 px`) decorre da `Grade do ALP` e não da arquitetura — e subir o `VMamba-Tiny` adaptado de `32×32` para `42×42` cumpre o gatilho único de promoção para `protocolo/finais.yaml`?
- **Hipótese que testa**: controle complementar de **H1** (granularidade espacial igualada) e gatilho único pré-registrado de `Grade do ALP` de **H3a**.
- **O que é comparado** (4 configurações novas na validação `V`, `CCA=1`, 20 suportes `S00`–`S19`, comparadas às linhas já registradas em `resultados/registro.csv` com `CCA=1`):
  1. `DINOv2-L` congelado reamostrado para `Grade do ALP = 32×32` (contra `DINOv2-L` nativo `48×48` já registrado):
     `python scripts/avaliar.py --modelo dinov2_l14 --grade 32 --cca --suportes todos --sem-mascaras --obs Exp06_grade32`
  2. `DINOv2-S` congelado reamostrado para `Grade do ALP = 32×32` (contra `DINOv2-S` nativo `48×48` já registrado em `R0446`–`R0465`):
     `python scripts/avaliar.py --modelo dinov2_s14 --grade 32 --cca --suportes todos --sem-mascaras --obs Exp06_grade32`
  3. `VMamba-Tiny` adaptado (`EFT-SAM`, semente `1234`, passo `4000`, `estágio 2`, `sem_norm`) na grade nativa `42×42` a `672 px` (contra a linha `32×32` já registrada):
     `python scripts/avaliar.py --modelo vmamba_tiny --pesos ../ProtoSAM-repro/reproducao/eft_SAM_vs_SP256_1231_20261021T194500705194Z/treino_SAM/checkpoint_4000.pt --treino-desc 3 checkpoint 672 --estagio 2 --norm sem_norm --grade 42 --cca --suportes todos --sem-mascaras --obs Exp06_grade42`
  4. `VMamba-Tiny` adaptado (mesmo checkpoint) em `Grade do ALP = 48×48` nativa a `768 px` (`768 / 16 = 48`, igualando a grade nativa do `DINOv2` a `672 px` sem interpolação):
     `python scripts/avaliar.py --modelo vmamba_tiny --pesos ../ProtoSAM-repro/reproducao/eft_SAM_vs_SP256_1231_20261021T194500705194Z/treino_SAM/checkpoint_4000.pt --treino-desc 3 checkpoint 672 --estagio 2 --norm sem_norm --resolucao 768 --grade 48 --cca --suportes todos --sem-mascaras --obs Exp06_r768_g48`
- **O que fica fixo**: conjunto `V` (`145` imagens: `96 Kvasir + 49 CVC-ClinicDB`), 20 suportes `S00`–`S19`, `CCA=1`, `point_mode="both"`, `dt_scale=1`, `NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)`.
- **Métrica**: `Dice ALP` e `Dice SAM` nos 20 suportes pareados (`S00`–`S19`), média ± dp, diferença pareada `Δ̄`, mediana pareada, vitórias `k/20`, IC 95% por bootstrap pareado (`10.000` reamostras, semente `20261111`) e Wilcoxon pareado bilateral (`α = 0,05`).
- **Regra de decisão** (pré-registrada em `protocolo/hipoteses_v1.md` §3.H1 e §3.H3a):
  - **Controle de H1:** reportar as comparações em `Grade do ALP` igualada (`32×32` e `48×48`) na tabela complementar de H1, sem alterar o veredito binário oficial de H1 (que é decidido em `Grade do ALP = 32×32` contra `ConvNeXt-T` e `Swin-T`).
  - **Gatilho único para `protocolo/finais.yaml` (H3a):** promover a receita final do `VMamba-Tiny` de `Grade do ALP = 32×32` para `42×42` (`672 px`) **somente se** a linha `42×42` superar `32×32` pela **regra tripla** em `Dice SAM` (`Δ̄_SAM ≥ +0,03`, IC 95% `> 0` e Wilcoxon bilateral `p < 0,05`). Caso contrário, `Grade do ALP = 32×32` permanece congelada em `finais.yaml`. *(Se e somente se o gatilho disparar, avaliam-se também as sementes `2026` e `3037` em `42×42` na validação `V` para manter a média das 3 sementes consistente).*
- **Máximo de execuções**: `0` treinos; `80` avaliações no pacote base (`4` configurações × `20` suportes, `~3,6 h` de GPU), com teto máximo de `120` avaliações somente se o gatilho `32 → 42` disparar para as outras 2 sementes (`+40`).

## Resultado

Tabela a ser gerada por `python scripts/gerar_tabelas.py experimentos/E06_granularidade` (apontar para `tabela.md`). Registros usados: a preencher.

## Decisão

A preencher após a execução.

## Adendo de 16/12/2026 (antes de rodar — revisão `F5`)

- **Identificação exata do checkpoint do `VMamba-Tiny` adaptado nos comandos 3 e 4 (`F5`):**
  - Arquivo: `../ProtoSAM-repro/reproducao/eft_SAM_vs_SP256_1231_20261021T194500705194Z/treino_SAM/checkpoint_4000.pt`
  - **`SHA-256` esperado:** `11bca98aad7f3b15c8b2d7f64fd8d1e563b7e7ff506c377ef210ba399485eb8a` (`passo = 4000`, semente `1234`, o mesmo verificado em `protocolo/referencias_v1.json` caso `R0086`).
- **Séries exatas de referência já registradas em `resultados/registro.csv` (`V`, `CCA=1`, `20` suportes `S00`–`S19`, `estado=novo`) usadas nas diferenças pareadas:**
  - Comando 1 (`dinov2_l14 --grade 32`) vs. **`R0146`–`R0165`** (`dinov2_l14`, `pre_treinado`, `672 px`, `grade=48`, `CCA=1`);
  - Comando 2 (`dinov2_s14 --grade 32`) vs. **`R0446`–`R0465`** (`dinov2_s14`, `pre_treinado`, `672 px`, `grade=48`, `CCA=1`);
  - Comandos 3 (`--grade 42`, `672 px`) e 4 (`--resolucao 768 --grade 48`) vs. **`R0186`–`R0205`** (`vmamba_tiny`, `eft:eft_SAM_vs_SP256_1231_20261021T194500705194Z/treino_SAM`, `passo=4000`, `estagio=2`, `sem_norm`, `672 px`, `grade=32`, `CCA=1`, mesmo checkpoint `SHA-256 = 11bca98aad7f3b15c8b2d7f64fd8d1e563b7e7ff506c377ef210ba399485eb8a`).

