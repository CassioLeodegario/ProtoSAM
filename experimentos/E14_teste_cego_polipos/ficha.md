# Exp. 14 — Avaliação cega única nos 4 conjuntos travados de pólipos (`H3a`, confirmação cega de `H1`/`Exp. 8` em `T` e `Mudança de fonte do suporte`)

Escrita em 22/12/2026, antes de qualquer leitura dos conjuntos de teste travados (`T`, `T_clinicdb`, `T_colondb`, `T_etis`), seguindo estritamente `protocolo/hipoteses_v1.md` (§3.H1 e §3.H3a), `protocolo/polipos_v2.json` e `protocolo/finais.yaml`.

- **Pergunta**:
  1. (**H3a — confirmatória cega nos `738` casos de teste**) A adaptação auto-supervisionada offline `EFT-SAM` do `VMamba-Tiny` (`p=4000`, `estágio 2`, `sem_norm`, `Grade do ALP = 32×32`, média das 3 sementes `1234`, `2026`, `3037` por suporte em `S00`–`S19`) produz `Ganho de adaptação (EFT)` relevante nas fontes clínicas presentes no pool não rotulado (`G_in`: `Kvasir` `T` + `CVC-ClinicDB` `T_clinicdb`, `162` imagens), mas sofre `Queda de ganho fora de domínio` material nas fontes clínicas ausentes do pool (`G_ood`: `CVC-ColonDB` `T_colondb` + `ETIS-LaribPolypDB` `T_etis`, `576` imagens; `Q(s) = G_in(s) − G_ood(s)`)?
  2. (**Confirmação cega em `T` `Kvasir`, `100` imagens, `S00`–`S19`**) Os vereditos obtidos na validação `V` mantêm-se fora de `V` para a tríade `H1` (`s1234` vs `s1234`: `VMamba-Tiny` vs `ConvNeXt-Tiny` `p=2000 e3/ln_unitaria` e `Swin-Tiny` `p=10000 e3/checkpoint`) e para o controle estrutural `Exp. 8` em agregação simétrica `3×3` (`VMamba-Tiny` `s1234/s2026/s3037` vs `MambaOut-Tiny` `p=7000 e3/ln_unitaria` `s1234/s2026/s3037`)?
  3. (**`Mudança de fonte do suporte`, `C00`–`C19` → `T` `Kvasir`**) Trocar a fonte clínica do suporte de `Kvasir` (`S00`–`S19`) para `CVC-ClinicDB` (`C00`–`C19`, ambos presentes no pool EFT) altera o desempenho e o ganho do `VMamba-Tiny` sobre `T` (`Kvasir`)?
- **Hipótese que testa**: **H3a** (100% confirmatória cega) + confirmação cega complementar de **H1** e **Exp. 8** em `T` (`Kvasir`) + análise complementar de `Mudança de fonte do suporte` (`C00`–`C19` → `T`).
  - *Nota de transparência (`A1`, `STEP_06a_REVIEW.md`):* `T` (`Kvasir`) com o suporte `S00` foi lido para encoders congelados na reprodução do `ProtoSAM` (`out/2026`, `R0001`–`R0014`, `estado=importado`, antes do protocolo); essas leituras não orientaram nenhuma escolha de `finais.yaml` e não entram em nenhuma tabela do `Exp. 14` (`incluir_importados: false` e filtro por `obs`). `T` permanece 100% inédito para todos os modelos adaptados (`EFT`), para `S01`–`S19` e `C00`–`C19`, assim como `T_clinicdb`, `T_colondb` e `T_etis` permanecem 100% inéditos para todas as configurações.
- **O que é comparado** (exclusivamente os `11` itens pré-registrados e commitados em `protocolo/finais.yaml`, todos em `R_op = 672 px`, `CCA=1`, `point_mode="both"`, `dt_scale = 1.0`, exigindo `--final <nome>`):
  1. **Núcleo nos 4 conjuntos travados (`T` `100` imgs, `T_clinicdb` `62` imgs, `T_colondb` `380` imgs, `T_etis` `196` imgs = `738` imgs × `S00`–`S19`) + `T` (`100` imgs) × `C00`–`C19`:**
     - `dinov2_l14_congelado` (`grade=48`);
     - `dinov2_s14_congelado` (`grade=48`);
     - `vmamba_tiny_congelado` (`estagio=2, norm=sem_norm, grade=32` — base congelada de `H3a`);
     - `vmamba_tiny_eft_sam_s1234`, `vmamba_tiny_eft_sam_s2026`, `vmamba_tiny_eft_sam_s3037` (`p=4000, estagio=2, norm=sem_norm, grade=32`).
  2. **Confirmação cega da tríade `H1` (`s1234 vs s1234`) e do `Exp. 8` (`3×3`) apenas em `T` (`Kvasir`, `100` imgs × `S00`–`S19`):**
     - `convnext_tiny_eft_sam_s1234` (`p=2000, estagio=3, norm=ln_unitaria, grade=32`);
     - `swin_t_eft_sam_s1234` (`p=10000, estagio=3, norm=checkpoint, grade=32`);
     - `mambaout_tiny_eft_sam_s1234`, `mambaout_tiny_eft_sam_s2026`, `mambaout_tiny_eft_sam_s3037` (`p=7000, estagio=3, norm=ln_unitaria, grade=32`).
- **Divisão operacional em 2 lotes sem qualquer decisão intermediária (`STEP 06a` + `STEP 06b`):**
  - `STEP 06a` (fontes *in-domain*): commita `protocolo/finais.yaml` (todos os 11 itens) + `protocolo/finais_abdome.yaml` (todos os 34 itens abdominais) + travas de código, e executa `T` (`S00`–`S19` nos 11 itens + `C00`–`C19` nos 6 itens-núcleo) e `T_clinicdb` (`S00`–`S19` nos 6 itens-núcleo) = `460` linhas em `resultados/registro.csv`.
  - `STEP 06b` (fontes *out-of-domain*): sem tocar em código nem em `finais.yaml`, executa `T_colondb` (`S00`–`S19` nos 6 itens-núcleo) e `T_etis` (`S00`–`S19` nos 6 itens-núcleo) = `240` linhas em `resultados/registro.csv` (totalizando `700` linhas cegas novas) e emite o veredito oficial completo de `H3a`.
- **O que fica fixo**: `protocolo/polipos_v2.json` (`738` imagens de teste disjuntas do `pool_eft` e de `V`; `CVC-300` excluído conforme `PolypDataset.py` e Tabela 4 do `ProtoSAM`), `R_op = 672 px`, `CCA=1`, `Grade do ALP = 32×32` nos hierárquicos e `48×48` no `DINOv2`, `SAM-H` (`1024 px`) fixo, `dt_scale = 1.0`, `NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)`. Nenhuma decisão de receita ou hiperparâmetro é tomada olhando `T*`.
- **Métrica**:
  - **H3a (primária: `Ganho de adaptação (EFT)` em `Dice SAM` nos `n = 20` suportes `S00`–`S19`, usando a média das 3 sementes do `VMamba-Tiny` adaptado por suporte contra `vmamba_tiny_congelado`):**
    - `G_D(s) = (1/3) · Σ_{k ∈ {1234,2026,3037}} Dice_SAM(vmamba_eft_k, D, s) − Dice_SAM(vmamba_congelado, D, s)`
    - `G_in(s) = 0,5 · G_T(s) + 0,5 · G_T_clinicdb(s)` (macro-média por fonte clínica *in-domain*)
    - `G_ood(s) = 0,5 · G_T_colondb(s) + 0,5 · G_T_etis(s)` (macro-média por fonte clínica *out-of-domain*)
    - `Q(s) = G_in(s) − G_ood(s)` (`Queda de ganho fora de domínio`)
    - Reportam-se também `Dice ALP` em paralelo, cada semente separada + média ± dp entre sementes, cada um dos 4 conjuntos, a micro-média ponderada nas `738` imagens (`(100·T + 62·ClinicDB + 380·ColonDB + 196·ETIS) / 738`, coluna "Todos" da Tabela 4 do `ProtoSAM`) e subtabela isolada de `S00` para comparabilidade direta com a Tabela 4 do `ProtoSAM`.
  - **Confirmação cega da tríade `H1` em `T`:** `Dice ALP` (primária) e `Dice SAM` em `S00`–`S19`, comparando **`s1234` contra `s1234`** (`vmamba_tiny_eft_sam_s1234` vs `convnext_tiny_eft_sam_s1234` e `swin_t_eft_sam_s1234`).
  - **Confirmação cega do `Exp. 8` em `T`:** `Dice ALP` (primária) e `Dice SAM` em `S00`–`S19`, usando **agregação simétrica `3×3`** (média das 3 sementes `1234/2026/3037` do `VMamba-Tiny` por suporte vs média das 3 sementes `1234/2026/3037` do `MambaOut-Tiny` por suporte).
- **Regra de decisão** (`protocolo/hipoteses_v1.md` §3.H3a, regra tripla com `δ = 0,03`, IC 95% bootstrap `10.000` reamostras semente `20261111` e Wilcoxon pareado bilateral `α = 0,05`):
  - **H3a Corroborada** se e somente se ocorrerem simultaneamente:
    1. `Ḡ_in ≥ +0,03`, IC 95% `> 0` e Wilcoxon `p < 0,05`; **E**
    2. `Q̄ ≥ +0,03`, IC 95% `> 0` e Wilcoxon `p < 0,05`.
  - **H3a Rejeitada** caso contrário.
- **Máximo de execuções**: `0` treinos; exatamente `700` avaliações registradas em `resultados/registro.csv` (`460` no `STEP 06a` + `240` no `STEP 06b`, total `110.560` inferências de query, `~33,8 h` de GPU livre).

## Resultado

Tabelas geradas automaticamente em `experimentos/E14_teste_cego_polipos/` a partir de `resultados/registro.csv`.

## Decisão

A preencher após a conclusão dos 4 conjuntos (`STEP 06a` + `STEP 06b`).
