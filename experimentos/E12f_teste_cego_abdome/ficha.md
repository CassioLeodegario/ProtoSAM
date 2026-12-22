# Exp. 12f — Confirmação cega única nos pacientes reservados do Fold 0 abdominal (`RM 0–4` e `CT 0–6`: `H3b`, matriz fatorial `pos_can × Δ_t` e controles congelados)

Escrita em 22/12/2026, antes de qualquer leitura dos pacientes reservados `RM 0–4` e `CT 0–6` no protocolo oficial a `672 px`, seguindo estritamente `protocolo/hipoteses_v1.md` (§3.H3b e §4), `CHECKLIST_ERROS.md` (§H e §K) e `protocolo/finais_abdome.yaml`.

- **Pergunta**: nos pacientes reservados do Fold 0 oficial — **`RM 0–4`** (`CHAOS-T2`, 5 pacientes, suportes `P00`–`P04` sobre os outros 4 pacientes, incluindo o suporte oficial `P04 → 0..3`) e **`CT 0–6`** (`SABS`, 7 pacientes, 5 suportes `P02`–`P06` sobre os outros 6 pacientes, incluindo o suporte oficial `P06 → 0..5`) — mantêm-se fora da validação:
  1. (**H3b**) a ausência de transferência útil (`Ḡ_SAM ≥ +0,03` em `≥ 4/5` suportes) da adaptação `EFT-SAM` e `EFT-SP` do `VMamba-Tiny` (checkpoints canônicos `E12c` nos passos `500` e `1000`);
  2. (**Seção 4 — ablações causais sem treino**) o efeito consistente de `pos_can = 0,20` nas duas modalidades e a assimetria por modalidade de `dt_scale ∈ {1/2, 1/3}` (consistente e aditivo sobre `pos_can = 0,20` em `RM`, porém não consistente em `CT`);
  3. (**Controles congelados**) a generalidade do `Déficit de representação congelada` nos controles hierárquicos `ImageNet-1k` (`ConvNeXt-Tiny`, `Swin-Tiny`, `MambaOut-Tiny`) e sua resposta a `pos_can = 0,20`?
- **Hipótese que testa**: confirmação cega fora da validação de **H3b** e das ablações causais da **Seção 4** de `protocolo/hipoteses_v1.md` *(com nota transparente na Metodologia de que `RM 0–4`/`CT 0–6` só haviam sido lidos no piloto descartado de superpixels a `256 px` em out/2026, permanecendo inéditos para `EFT-SAM 672 px`, `pos_can`, `dt_scale` e controles)*.
- **O que é comparado** (exclusivamente os `34` itens = `17 MR + 17 CT` pré-registrados e commitados em `protocolo/finais_abdome.yaml`, exigindo `--conjunto teste --final <nome>` em `scripts/abdome.py`, todos em `protocolo=oficial`, `CCA=1`, `mascara=indice0`, `672 px`, `entrada=zscore` em `MR` e `imagenet` em `CT`):
  1. **Referência `DINOv2-L` congelado (`grade=48`):** `pos_can = 0` e `pos_can = 0,20` (`2 × 2 = 4` itens);
  2. **Matriz fatorial `2×2` (`pos_can × Δ_t`) + `dt_scale = 1/2` no `VMamba-Tiny` congelado (`e2/sem_norm, grade=32`):** `(pos_can=0, dt_scale=1)` [base de `H3b`], `(0, 1/2)`, `(0, 1/3)`, `(0,20, 1)` e `(0,20, 1/3)` (`5 × 2 = 10` itens);
  3. **Checkpoints canônicos `E12c` do `VMamba-Tiny` (`e2/sem_norm, grade=32, pos_can=0, dt_scale=1`):** `mr_sam_afim` / `ct_sam_afim` passos `500` e `1000`, e `mr_sp_afim` / `ct_sp_afim` passos `500` e `1000`, conferidos por `pesos_sha256` (`4 × 2 = 8` itens);
  4. **Controles hierárquicos `ImageNet-1k` congelados (`e2/sem_norm, grade=32, dt_scale=1`):** `convnext_tiny`, `swin_t` e `mambaout_tiny` com `pos_can = 0` e `pos_can = 0,20` (`6 × 2 = 12` itens).
- **O que fica fixo**: zero treino novo; disjunção total entre `teste` (`MR 0..4`, `CT 0..6`), `validacao` (`MR 5..9`, `CT 7..14`) e `ajuste` (`MR 10..19`, `CT 15..29`), verificada por `tests/test_travas.py`; mesma normalização de intensidade da validação; coluna `conjunto='teste'` em `resultados/abdome.csv` para nunca misturar com `validacao`.
- **Métrica**:
  - Primária: **`Dice SAM` 2D por fatia no protocolo oficial (`dice_sam`)** nos `n = 5` pacientes-suporte (`P00`–`P04` em `MR`; `P02`–`P06` em `CT`), reportando também o suporte único oficial do Fold 0 (`P04` em `MR` e `P06` em `CT`), `dice_alp`, `dice_vol` (3D) e diagnósticos de erro a partir de `fatias.csv` (`err0`, confusão contralateral `outro/pred` e razão de área `pred/gt`).
- **Regra de decisão** (`protocolo/hipoteses_v1.md` §3.H3b e `E12c`/`E12e`, considerando o piso `p = 0,0625` de Wilcoxon para `n = 5`):
  - **H3b (falha de transferência):** confirmada no teste quando nenhum par `(modalidade, pseudo-máscara)` do `VMamba-Tiny` atinge `Ḡ_SAM ≥ +0,03` com ganho individual em `≥ 4/5` pacientes-suporte nos passos `500` e `1000`.
  - **Consistência das intervenções sem treino (`F1`):** efeito consistente na modalidade se e somente se `|Δ̄_SAM| ≥ 0,03` com pelo menos `4/5` pacientes-suporte na mesma direção de `Δ̄_SAM`.
- **Máximo de execuções**: `0` treinos; `34` avaliações (`17` em `MR` + `17` em `CT` = `170` linhas `conjunto=teste` em `resultados/abdome.csv`, executadas no lote `STEP 06c`, `~10,8 h` de GPU livre).

## Resultado

Tabelas e resumo gerados automaticamente a partir de `resultados/abdome.csv` (`conjunto == 'teste'`).

## Decisão

A preencher após a execução do `STEP 06c`.
