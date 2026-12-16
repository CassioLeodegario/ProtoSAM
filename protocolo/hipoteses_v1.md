# Pré-Registro Experimental — Pergunta de Pesquisa, Hipóteses e Critérios de Decisão (v1)

- **Data:** 16/12/2026 *(consolidado após alinhamento com o orientador; commitado antes de qualquer execução dos controles da tríade `H1`, das medições de custo `H2` na GPU definitiva ou dos conjuntos de teste cegos de pólipos e abdome)*
- **Hardware único oficial:** `NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)` (`PyTorch 2.7.1+cu128`, `fp32` *eager*, `allow_tf32=False` em `matmul`, `batch = 1`)
- **Protocolos congelados de teste:** pólipos em `protocolo/polipos_v2.json` (`TRAVADOS = ('T', 'T_clinicdb', 'T_colondb', 'T_etis')`, 738 imagens de teste da Tabela 4 do ProtoSAM, excluindo `CVC-300`) + `protocolo/finais.yaml`; abdome nos pacientes reservados do Fold 0 (`RM 0–4` e `CT 0–6`, avaliados em rodada única final só de inferência)
- **Status:** Pré-registro v1 **aprovado** para execução imediata de `Exp. 6`, `Exp. 7/8` (`H1`), `Exp. 13` (`H2`) e da rodada única cega em pólipos e abdome.

---

## 1. Pergunta de Pesquisa (RQ) e Delimitação de Escopo

> *"Em um pipeline de segmentação semântica 2D 1-way one-shot baseado em protótipos (`ProtoSAM`) com o `SAM-Refinador` fixo, qual é o trade-off medido — em qualidade de segmentação e custo computacional real — ao substituir o encoder ViT de atenção global (`DINOv2`) por um encoder de varredura seletiva linear (`VMamba-T`), e sob quais condições de domínio, ancoragem espacial e adaptação auto-supervisionada offline (`EFT`) essa substituição se sustenta ou falha?"*

- **Escopo estrito:** substituição isolada do encoder com o **`SAM-Refinador` (`SAM-H`, `1024 px`) fixo** como controle experimental e limite estrutural do ganho ponta a ponta.
- **Fora do escopo experimental:** substituição do refinador (antiga H2 da qualificação formalmente retirada), destilação por pseudo-rótulos (removida integralmente) e novos ciclos de treino `EFT` no abdome.
- **Protocolo operacional padrão congelado:** `R_op = 672 px`, `CCA=1` (`use_cca=True`), `point_mode="both"` (`use_bbox=True`, `use_points=True`, `num_points_for_sam=1`), `dt_scale = 1` nos vereditos binários de `H1`–`H3` (com `dt_scale` e `pos_can` avaliados formalmente como ablações causais sem treino na Seção 4 e na rodada única de teste abdominal).

---

## 2. Definição Operacional de *Trade-Off* e Motor Estatístico

- **Trade-off operacional (dominância de Pareto em 3 camadas de custo):** cada configuração é representada pelo vetor observável de:
  1. **Qualidade:** `Dice SAM` e `Dice ALP` (média ± dp nos 20 suportes `S00`–`S19` em pólipos; 5 pacientes-suporte em RM/CT), diferença pareada, mediana pareada, IC 95% bootstrap e *p*-valor de Wilcoxon frente à referência `DINOv2-L` congelado.
  2. **Custo medido em 3 camadas:**
     - *Camada 1 — Encoder isolado (`E1`):* parâmetros, FLOPs (`fvcore`, zero ops não contabilizadas), latência mediana/IQR (`ms/img`, `batch = 1`, `30 warmup + 100 repetições`) e **`Pico de VRAM total`** (`VRAM de pesos + VRAM de ativações`, MiB) em `{256, 384, 512, 672, 768, 1024} px`, com **`Truncamento físico de estágio`** no estágio 2 aplicado simetricamente a todos os encoders hierárquicos em `R_op = 672 px`;
     - *Camada 2 — Pipeline ponta a ponta (`E2`):* latência por etapa (`Encoder`, `ALP`, `Prompts/CCA`, `SAM-H`, `Total`, `% encoder`) e pico de VRAM total em passagem única sobre `V` (`145` imgs, `S00`, `CCA=1`) a `672` e `1024 px`;
     - *Camada 3 — `Custo offline de adaptação`:* tempo de parede e pico de VRAM de geração de propostas `SAM-AMG` (`51,6 min` em pólipos) + treino `EFT`, contrastados com `0` nos encoders congelados.
- **Banimento de termos qualitativos:** termos como *"competitivo"* ou *"comparável"* são banidos das hipóteses. Na leitura descritiva do Pareto contra `DINOv2-L` congelado, usa-se exclusivamente **`Não-inferioridade prática`** (`Δ̄_Dice ≥ −δ = −0,03`, acompanhado de IC 95% e Wilcoxon).
- **Margem prática única:** **`δ = 0,03`** (3 pontos percentuais de Dice) para qualidade e **`10%`** para latência e `Pico de VRAM total`.
- **Motor estatístico padrão (`n = 20` suportes pareados, implementado em `protovm/tabelas.py`):**
  - Diferença pareada `d_s = a[s] − b[s]`, média `Δ̄`, **mediana pareada**, contagem de vitórias `k/20`, **IC 95% por bootstrap pareado (10.000 reamostras, semente fixa `20261111`)** e **teste pareado dos postos sinalizados de Wilcoxon (bilateral, `α = 0,05`)**.
- **Regra tripla de corroboração (`n = 20`):** uma diferença na direção prevista é **corroborada** se e somente se ocorrerem simultaneamente:
  1. `|Δ̄| ≥ δ = 0,03`;
  2. IC 95% bootstrap excluindo zero;
  3. Wilcoxon pareado bilateral `p < 0,05`.

---

## 3. Hipóteses Falsificáveis e Regras Binárias de Decisão

### H1 — Contexto global no casamento de protótipos (100% confirmatória)
- **Enunciado conceitual:** *"No casamento de protótipos (`ALP`), mantidos equivalentes o pré-treino, o porte, a granularidade espacial e o regime de adaptação, um encoder de mistura espacial global de complexidade linear produz máscaras de protótipo superiores (`Dice ALP`) às de encoders de mistura local ou em janelas."*
- **Operacionalização:** tríade supervisionada `ImageNet-1k` de mesma pirâmide `4/8/16/32` (`VMamba-T` × **`ConvNeXt-T`** × **`Swin-T`**) sob a mesma receita `EFT-SAM` (`672 px`, `Grade do ALP = 32×32`, `semente=1234`, `plano_SAM` de 1.231 imagens) nos 20 suportes `S00`–`S19` em pólipos (`V`).
- **Métrica primária:** **`Dice ALP`** no regime adaptado (`EFT-SAM`) (`Dice SAM` e condição congelada reportados em paralelo).
- **Regra justa em 2 níveis para os controles (`ConvNeXt-T`, `Swin-T`, `MambaOut-Tiny`):**
  - *Nível 1 (padrão — 1 treino por controle):* receita idêntica ao `VMamba-T` (`estágio 3 + norm checkpoint`, `lr=1e-5`, `wd=0,01`, `10.000` passos, `semente=1234`). Triagem simétrica em `S00` sobre `[1000, 2000, 4000, 7000, 10000]` × `{estágio 2 (sem_norm, ln_unitaria), estágio 3 (checkpoint, ln_unitaria)}` escolhida por **`Dice ALP`**, levando o vencedor aos 20 suportes e reportando também a linha `estágio 2 (sem_norm)` fixa.
  - *Nível 2 (resgate limitado — máx. 2 treinos extras de `lr`):* **somente se** um controle falhar em ganhar `≥ +0,03` em `Dice ALP` sobre sua versão congelada em `S00` (ou divergir) com `lr=1e-5`, permite-se testar apenas `lr=3e-6` e `lr=3e-5` (tudo o resto fixo) e encerrar ali.
  - *Gatilho de sementes extras:* expandir de 1 para 3 sementes nos controles **apenas se** `|Δ̄_ALP|` contra `VMamba-T` cair na zona de fronteira `[0,02; 0,04]`.
- **Veredito binário estrito:** **Corroborada** se e somente se `VMamba-T` superar **ambos** (`ConvNeXt-T` **e** `Swin-T`) pela regra tripla em `Dice ALP` adaptado (`Δ̄_ALP ≥ +0,03`, IC 95% `> 0`, `p < 0,05`). **Rejeitada** caso contrário (sem categoria *post-hoc* de "aceitação parcial").
- **Controles complementares na mesma tabela (sem alterar o veredito oficial de H1):**
  - **`MambaOut-Tiny` (CVPR 2025, `Exp. 8`):** controle estrutural externo dos "97% dos FLOPs / macro-bloco *Gated CNN* sem SSM", sob a mesma regra justa em 2 níveis (complementado pela prova causal interna de `Δ_t` na Seção 4, demonstrando que os ~3% de FLOPs do `SS2D` não são inertes e que o `VMamba` não se reduz a convoluções);
  - **Granularidade (`Exp. 6`):** 4 avaliações em `V` (`CCA=1`, 20 suportes): `DINOv2-L` e `DINOv2-S` congelados em `Grade do ALP = 32×32`, `VMamba-T` adaptado em `42×42` (`672 px`) e `48×48` (`768 px`).

### H2 — Complexidade assintótica linear vs. custo computacional medido
- **Enunciado:** *"Na resolução operacional da tarefa (`R_op = 672 px`, `batch = 1`, PyTorch eager `fp32`, `TF32=off`), substituir um encoder ViT de atenção quadrática de porte comparável (`DINOv2-S`, 22 M) por um encoder de varredura seletiva de complexidade assintótica linear (`VMamba-T`, completo `29,94 M` ou fisicamente truncado no estágio 2 `11,83 M`) reduz simultaneamente a latência mediana por imagem e o `Pico de VRAM total` (`pesos + ativações`) do encoder isolado (`R_cruz ≤ 672 px` nos dois eixos)."*
- **Veredito binário estrito:** **Corroborada** se e somente se, em `R_op = 672 px` (`batch = 1`, *eager* `fp32`, RTX 5090 Laptop 24 GB), o `VMamba-T` (completo ou truncado no estágio 2) reduzir em **`≥ 10%`** tanto a latência mediana quanto o `Pico de VRAM total` frente ao `DINOv2-S`. **Rejeitada** caso contrário.
- **Diagnósticos complementares (sem alterar o veredito oficial de H2):** `e1b_launchbound` em `672 px` (`batch ∈ {1, 2, 4, 8}`), perfil de memória por estágio e subcomponente `SS2D` (`672` e `1024 px`), ablação simétrica `CUDA Graphs` (caixa de tempo 1–2 h eng.), `E2` ponta a ponta e tabela de `Custo offline de adaptação`.

### H3 — Especialização do `EFT` e condições de contorno de domínio e classe (`H3a` + `H3b`)
- **Enunciado:** *"A adaptação auto-supervisionada offline (`EFT-SAM`) especializa o encoder ao domínio e à classe presentes no pool não rotulado (`One-shot in-class`): ela gera ganho relevante dentro do domínio de origem, mas esse ganho se reduz materialmente em fontes externas não vistas na adaptação (**H3a**, teste confirmatório cego em pólipos) e não se transfere para classes nunca vistas em radiologia abdominal (**H3b**, `Setting 2` em CT e RM, eixo diagnóstico)."*
- **Métrica primária:** `Ganho de adaptação (EFT)` pareado por suporte em **`Dice SAM`**: `G(D, s) = Dice_SAM(adaptado, s) − Dice_SAM(congelado, s)` (`Dice ALP` reportado em paralelo).

#### H3a (confirmatória cega nos 4 conjuntos travados de `polipos_v2.json`, `738` imagens)
- **Receita congelada do `VMamba-T` final:** `EFT-SAM`, `672 px`, leitura `estágio 2 (sem_norm)`, `passo 4000` fixo, **3 sementes (`1234`, `2026`, `3037`)**, `CCA=1`, `Grade do ALP = 32×32`.
  - *Gatilho único pré-registrado para `Grade do ALP`:* promover de `32×32` para `42×42` em `finais.yaml` **somente se** a avaliação do `Exp. 6` em `V` (`CCA=1`, 20 suportes) superar `32×32` pela regra tripla em `Dice SAM` (`Δ̄_SAM ≥ +0,03`, IC 95% `> 0`, `p < 0,05`).
- **Fórmula pré-registrada de agregação (macro-média por fonte clínica sobre a média das 3 sementes por suporte nos 20 suportes `S00`–`S19`):**
  - `G_in(s) = 0,5 · G_Kvasir(s) + 0,5 · G_ClinicDB(s)` (`100` + `62` = `162` imgs)
  - `G_ood(s) = 0,5 · G_ColonDB(s) + 0,5 · G_ETIS(s)` (`380` + `196` = `576` imgs)
  - `Q(s) = G_in(s) − G_ood(s)` (`Queda de ganho fora de domínio`)
  - Reportar também: cada semente separada + média ± dp entre sementes, cada um dos 4 datasets, micro-média ponderada nas `738` imagens (coluna "Todos" da Tabela 4), subtabela de `S00` isolado para comparabilidade direta com a Tabela 4 do `ProtoSAM`, **`Mudança de fonte do suporte`** (`C00`–`C19` do `CVC-ClinicDB` sobre `T` `Kvasir`) e confirmação cega da tríade `H1` em `T` (`Kvasir`).
- **Veredito binário estrito de H3a:** **Corroborada** se e somente se **(1)** `Ḡ_in ≥ +0,03`, IC 95% `> 0`, `p < 0,05` **E (2)** `Q̄ ≥ +0,03`, IC 95% `> 0`, `p < 0,05`. **Rejeitada** caso contrário.

#### H3b (abdome `Setting 2`, validação `RM 5–9`/`CT 7–14` + confirmação cega final em `RM 0–4`/`CT 0–6`, `n = 5` suportes)
- **Nota estatística explícita:** para `n = 5` pares, o piso exato do teste de Wilcoxon bilateral é `2 × (1/2)^5 = 0,0625 > 0,05`. Portanto, H3b aplica a regra pré-estabelecida em `experimentos/E12c_abdome_oficial/ficha.md`: falha de transferência **corroborada** quando nenhum par `(modalidade, pseudo-máscara)` do `VMamba-T` atinge `Ḡ_SAM ≥ +0,03` em `≥ 4/5` suportes (reportando IC bootstrap descritivo e *p* exato de Wilcoxon).
- **Zero novos treinos `EFT` abdominais e confirmação única no conjunto de teste (`RM 0–4` e `CT 0–6`):** não haverá novos ciclos de treino no abdome. Os controles da tríade (`ConvNeXt-T`, `Swin-T`, `MambaOut-Tiny`) são avaliados **apenas congelados** em RM/CT (`pos_can = 0,20` condicional se déficit `≥ 0,10` frente ao `DINOv2-L`). Na janela final de teste cego, os pacientes reservados do Fold 0 — **`RM 0–4`** (`5` pacientes, `P00–P04` como 5 suportes, incluindo o suporte oficial `P04 → 0..3`) e **`CT 0–6`** (`7` pacientes, `P02–P06` como 5 suportes sobre os outros 6 pacientes, incluindo o suporte oficial `P06 → 0..5`) — serão avaliados em **rodada única só de inferência** para confirmar fora da validação tanto `H3b` (checkpoints canônicos `EFT-SP` e `EFT-SAM` passos `500`/`1000` do `E12c`) quanto as ablações causais da Seção 4 *(com nota explícita na Metodologia de que `RM 0–4`/`CT 0–6` só haviam sido lidos no piloto descartado de superpixels a `256 px` em out/2026, permanecendo 100% inéditos para `EFT-SAM 672 px`, `pos_can`, `Δ_t` e controles)*.

---

## 4. Ablações Causais Pré-Registradas (Sem Treino): Seletividade `Δ_t` ("Não é só Convolução") e Ancoragem Posicional 2D (`pos_can`)

Mesmo sem constituírem uma quarta hipótese confirmatória (*post-hoc*), duas intervenções cirúrgicas **em tempo de inferência (zero pesos alterados, zero treino)** entram como bloco experimental formal de Metodologia e Resultados, respondendo diretamente à questão causal sobre o papel real do operador `SS2D` (~3% dos FLOPs) vs. convoluções/projeções (~97% dos FLOPs) e à decomposição do déficit abdominal:

1. **Prova causal interna do operador `SS2D` via reescalonamento de `Δ_t` (`dt_scale`):**
   - Mantendo 100% fixas todas as convoluções *depthwise*, projeções lineares e *gates* do `VMamba-T` congelado, reescala-se apenas o passo de discretização $\Delta_t$ dentro do scan seletivo (`dt_scale ∈ {1/2, 1/3}`, onde `1/3 = 224/672` compensa a extrapolação de resolução do pré-treino). Se o bloco VSS operasse apenas como uma *Gated CNN* (convolução local), alterar $\Delta_t$ seria inócuo; deslocamentos expressivos de `Dice ALP`/`Dice SAM` provam causalmente que a recorrência seletiva governa o alcance espacial entregue ao `ALP`, em interação com contraste e escala do domínio.
2. **Decomposição fatorial `2 × 2` (`pos_can × Δ_t`) em RM e CT (validação e teste cego `RM 0–4` / `CT 0–6`):**
   - Avalia-se nos 5 suportes de validação (`RM 5–9`, `CT 7–14`) e, ao final, na rodada única cega de teste (`RM 0–4`, `CT 0–6`), a matriz fatorial completa sem treino no `VMamba-T` congelado: **(i)** `Base` (`pos_can = 0`, `dt_scale = 1`), **(ii)** `Só Δ_t` (`pos_can = 0`, `dt_scale = 1/3` e `1/2`), **(iii)** `Só posição 2D` (`pos_can = 0,20`, `dt_scale = 1`) e **(iv)** `Combinado` (`pos_can = 0,20`, `dt_scale = 1/3`), lado a lado com `DINOv2-L` congelado (`pos_can ∈ {0, 0,20}`).
