# Exp. 8 — Controle estrutural sem SSM (`MambaOut-Tiny`, CVPR 2025): papel dos 97% de FLOPs (*Gated CNN*) vs. `SS2D`

Escrita em 16/12/2026, antes de rodar, copiando estritamente as regras de `protocolo/hipoteses_v1.md` (§3.H1 e §3.H3b).

- **Pergunta**: um encoder hierárquico de mesmo porte, pré-treino (`ImageNet-1k`) e macro-bloco *Gated CNN* (projeções lineares + convolução *depthwise* + *gate* multiplicativo, correspondentes a ~97% dos FLOPs do bloco VSS), porém **sem o operador de varredura seletiva `SS2D`** (`MambaOut-Tiny`), atinge o mesmo `Dice ALP` adaptado do `VMamba-Tiny` em pólipos?
- **Hipótese que testa**: controle causal estrutural complementar de **H1** (**fora do veredito binário oficial de H1**, fazendo par com a prova causal interna de `Δ_t` da Seção 4 de `protocolo/hipoteses_v1.md`) + controle congelado na validação abdominal (**H3b**).
- **O que é comparado** (exatamente a mesma regra justa em 2 níveis do `Exp. 7` aplicada ao `mambaout_tiny`):
  1. **Pólipos `V` — Congelado (`CCA=1`, `672 px`, `grade=32`):** triagem em `S00` sobre `{estágio 2 (sem_norm, ln_unitaria), estágio 3 (checkpoint, ln_unitaria)}` por `Dice ALP`, levando o vencedor e a linha fixa `estágio 2 (sem_norm)` aos 20 suportes `S00`–`S19`.
  2. **Pólipos `V` — Adaptado (`EFT-SAM`):**
     - *Nível 1:* `python scripts/treinar_regioes.py configs/eft_regioes/mambaout_tiny_sam.yaml` (`estágio 3 + checkpoint`, `lr=1e-5`, `wd=0,01`, `10.000` passos, `semente=1234`, `plano_SAM` de `1.231` imgs); triagem em `S00` por `Dice ALP` sobre `[1000, 2000, 4000, 7000, 10000]` × `{estágio 2 (sem_norm, ln_unitaria), estágio 3 (checkpoint, ln_unitaria)}` (`20` avaliações em `S00`) → vencedor nos 20 suportes `S00`–`S19` (+ linha fixa `estágio 2 sem_norm` se distinta).
     - *Nível 2 (resgate limitado):* somente se falhar em ganhar `≥ +0,03` em `Dice ALP` sobre sua base congelada em `S00` (ou divergir) com `lr=1e-5`, testar apenas `lr ∈ {3e-6, 3e-5}` (máx. 2 treinos extras) e encerrar.
     - *Gatilho de sementes extras:* expandir para 3 sementes (`2026`, `3037`) somente se `|Δ̄_ALP|` contra `VMamba-Tiny` nos 20 suportes cair em `[0,02; 0,04]`.
  3. **Abdome validação (`RM 5–9` e `CT 7–14`, protocolo `oficial`, `CCA=1`, `672 px`, `grade=32`, 5 suportes — zero treino EFT):** `mambaout_tiny` congelado (`estágio 2`, `sem_norm`), com `--pos-can 0.20` condicional apenas se o déficit em `Dice SAM` frente ao `DINOv2-L` congelado for `≥ 0,10`.
- **O que fica fixo**: `R_op = 672 px`, `Grade do ALP = 32×32`, `CCA=1`, `point_mode="both"`, `dt_scale = 1`, `plano_SAM` (`1.231` imgs), conjunto `V` (`145` imgs, `S00`–`S19`) e validação abdominal oficial (`5` suportes), `NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)`.
- **Métrica**: `Dice ALP` (primária) e `Dice SAM` nos 20 suportes `S00`–`S19`, diferença pareada `Δ̄` (`VMamba-Tiny − MambaOut-Tiny`), mediana pareada, `k/20`, IC 95% bootstrap (`10.000`, semente `20261111`) e Wilcoxon pareado bilateral (`α = 0,05`).
- **Regra de decisão** (`protocolo/hipoteses_v1.md` §3.H1):
  - **Não altera o veredito binário oficial de H1** (decidido exclusivamente contra `{ConvNeXt-Tiny, Swin-Tiny}`).
  - Leitura diagnóstica pela regra tripla em `Dice ALP` adaptado: se `VMamba-Tiny` superar `MambaOut-Tiny` pela regra tripla (`Δ̄_ALP ≥ +0,03`, IC 95% `> 0`, `p < 0,05`), atribui-se ganho aditivo direto à presença do `SS2D` em pólipos; se empatar/perder, conclui-se que em lesões locais de endoscopia após `EFT-SAM` o macro-bloco *Gated CNN* já explica o ganho local, enquanto o efeito causal direto do `SS2D` manifesta-se na extrapolação espacial medida pela ablação de `Δ_t` (Seção 4).
- **Máximo de execuções**:
  - *Pacote Nível 1:* `1` treino `EFT-SAM` (`10k` passos) + `24` triagens `S00` (`4` congeladas + `20` adaptadas) + até `80` avaliações nos 20 suportes em `V` + `2` a `4` avaliações abdominais (`10` a `20` linhas em `abdome.csv`) ≈ `~6–8 h` de GPU.
  - *Teto absoluto (com gatilhos Nível 2 e +2 sementes):* até `5` treinos, `64` triagens `S00`, `120` avaliações de 20 suportes em `V` e `4` avaliações abdominais.

## Resultado

Tabela a ser gerada por `python scripts/gerar_tabelas.py experimentos/E08_mambaout` (apontar para `tabela.md`). Registros usados: a preencher.

## Decisão

A preencher após a execução.

## Adendo de 16/12/2026 (antes de rodar — revisões `F4`, `F6` e `F7`)

- **Simetria na leitura do modelo congelado (`F4` — opção (a)):**
  - Não há triagem de leitura no modelo congelado: `mambaout_tiny` congelado é avaliado exclusivamente na **leitura fixa `estágio 2`, `sem_norm`, `672 px`, `grade=32`, `CCA=1`** nos `20` suportes `S00`–`S19` em `V` e nos `5` suportes da validação abdominal (`RM`/`CT`). A triagem em `S00` aplica-se apenas ao modelo adaptado (`EFT-SAM`).
  - **Atualização do máximo de execuções:** no pacote Nível 1, `1` treino `EFT-SAM` (`10k` passos), `20` triagens adaptadas em `S00` (`0` congeladas), `20` avaliações congeladas + até `40` adaptadas nos 20 suportes em `V` (até `60` avaliações de 20 suportes) e `2` a `4` avaliações abdominais (`10` a `20` linhas em `abdome.csv`). No teto absoluto: até `5` treinos, `60` triagens `S00`, `100` avaliações de 20 suportes em `V` e `4` avaliações abdominais.
- **Redação da leitura diagnóstica (`F6`):**
  - Na regra de decisão acima, caso a regra tripla **não** seja satisfeita, reporta-se que o `MambaOut-Tiny` não difere materialmente do `VMamba-Tiny` em pólipos, e a evidência causal sobre o operador `SS2D` fica com a ablação de `Δ_t` (Seção 4 de `protocolo/hipoteses_v1.md`).
- **Presença de `S00` nos 20 suportes (`F7`):**
  - Mesma nota de *Ameaças à Validade* do `Exp. 7` sobre `S00` compor `1/20` da média `S00`–`S19` na semente `1234`.

