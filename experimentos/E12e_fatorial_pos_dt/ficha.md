# Exp. 12e — Ablação causal fatorial sem treino na validação abdominal (`pos_can × Δ_t`)

Escrita em 16/12/2026, antes de rodar, copiando estritamente as regras de `protocolo/hipoteses_v1.md` (§3.H3b e §4).

- **Pergunta**: na validação abdominal oficial (`RM 5–9` e `CT 7–14`, `n = 5` pacientes-suporte, zero treino), como se combinam os dois mecanismos causais em tempo de inferência no `VMamba-Tiny` congelado — o reescalonamento pós-softplus do passo de discretização `Δ_t` do `SS2D` (`dt_scale ∈ {1/2, 1/3}`, onde `1/3 = 224/672` compensa a extrapolação de resolução sem alterar pesos nem convoluções) e a ancoragem posicional 2D de pipeline (`pos_can = 0,20`)?
- **Hipótese que testa**: ablação causal formal pré-registrada (Seção 4 de `protocolo/hipoteses_v1.md`, apoio causal à não-inércia dos ~3% de FLOPs do `SS2D` e decomposição mecanística de **H3b**; mantém `dt_scale = 1` congelado nos vereditos binários de `H1`–`H3`).
- **O que é comparado** (em `RM` e `CT`, protocolo `oficial`, `CCA=1`, `672 px`, `grade=32`, `estágio 2`, `sem_norm` no `VMamba-Tiny`, registrando todas as linhas com `estado = novo` em `resultados/abdome.csv`):
  - **Linhas já registradas em `resultados/abdome.csv` (`dt_scale = 1`, reaproveitadas sem reexecutar):**
    - `VMamba-Tiny` base (`pos_can = 0`, `dt_scale = 1`): `Exp. 12c` (`RM`: `0,504`; `CT`: `0,350`);
    - `VMamba-Tiny` só posição 2D (`pos_can = 0,20`, `dt_scale = 1`): `Exp. 12d` (`RM`: `0,728`; `CT`: `0,511`);
    - `DINOv2-L` congelado sem e com posição 2D (`pos_can ∈ {0; 0,20}`): `Exp. 12c` e Adendo `Exp. 12d` (`A1200`–`A1209`).
  - **Linhas novas a registrar em `resultados/abdome.csv` pelo código commitado (`protovm`):**
    1. `VMamba-Tiny` só `Δ_t = 1/2` (`pos_can = 0`, `dt_scale = 1/2`), em `RM` e `CT`:
       `python scripts/abdome.py avaliar --modalidade <MR|CT> --modelo vmamba_tiny --estagio 2 --norm sem_norm --protocolo oficial --dt-scale 1/2 --obs E12e_dt0.5`
    2. `VMamba-Tiny` só `Δ_t = 1/3` (`pos_can = 0`, `dt_scale = 1/3`), em `RM` e `CT`:
       `python scripts/abdome.py avaliar --modalidade <MR|CT> --modelo vmamba_tiny --estagio 2 --norm sem_norm --protocolo oficial --dt-scale 1/3 --obs E12e_dt0.333`
    3. `VMamba-Tiny` combinado (`pos_can = 0,20` + `dt_scale = 1/3`), fechando a fatorial `2 × 2` `{pos_can ∈ (0; 0,20)} × {dt_scale ∈ (1; 1/3)}` em `RM` e `CT`:
       `python scripts/abdome.py avaliar --modalidade <MR|CT> --modelo vmamba_tiny --estagio 2 --norm sem_norm --protocolo oficial --pos-can 0.20 --dt-scale 1/3 --obs E12e_pos0.2_dt0.333`
- **O que fica fixo**: pacientes reservados `RM 0–4` e `CT 0–6` **não lidos** neste experimento (permanecem travados até a rodada única final de teste); validação `RM 5–9` (`5` suportes `P05`–`P09`) e `CT 7–14` (`5` suportes `P07`–`P11`); entrada `zscore` em `RM` e `imagenet` em `CT`; `CCA=1`, `3` fatias de suporte por rim, todas as fatias com rim, máscara `indice0`, `NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)`.
- **Métrica**: `dice_alp`, `dice_sam` (2D por fatia) e `dice_vol` (3D volumétrico) nos 5 pacientes-suporte; diferença pareada `Δ̄` contra a base correspondente (`pos_can = 0, dt_scale = 1` para efeitos individuais e `pos_can = 0,20, dt_scale = 1` para o ganho aditivo de `Δ_t = 1/3` sobre `pos_can`), contagem de vitórias `k/5`, IC 95% bootstrap pareado descritivo e *p* exato de Wilcoxon bilateral (com nota explícita do piso `p = 0,0625` para `n = 5`), além das métricas diagnósticas de confusão contralateral (`outro/pred`), fatias `Dice = 0` (`err0`) e razão de área `pred/gt` a partir de `fatias.csv`.
- **Regra de decisão** (copiada de `protocolo/hipoteses_v1.md` §3.H3b / §4 e `E12c`, para `n = 5`):
  - Um efeito (principal ou aditivo na matriz `2 × 2`) é considerado **consistente** na modalidade quando atinge **`|Δ̄_SAM| ≥ 0,03`** (ou `|Δ̄_ALP| ≥ 0,03` na análise da máscara grossa) na mesma direção em **`≥ 4/5` pacientes-suporte**.
  - `dt_scale = 1` permanece congelado nos vereditos binários de `H1`–`H3`; todas as células da matriz `2 × 2` (+ `dt_scale = 1/2`) e `DINOv2-L` (`pos_can ∈ {0; 0,20}`) seguem congeladas, sem seleção oportunista de novos valores, para confirmação única posterior no conjunto de teste `RM 0–4` / `CT 0–6`.
- **Máximo de execuções**: `0` treinos; **`6` avaliações novas** (`3` em `RM` + `3` em `CT` = `30` linhas em `resultados/abdome.csv`, `~2,2 h` de GPU).

## Resultado

Resumo gerado por `python scripts/abdome.py resumo` a partir de `resultados/abdome.csv` (linhas `A....` a `A....`).

## Decisão

A preencher após a execução.
