# Exp. 7 — Tríade controlada `ImageNet-1k` (`VMamba-Tiny` vs. `ConvNeXt-Tiny` e `Swin-Tiny`) — Teste de H1

Escrita em 16/12/2026, antes de rodar, copiando estritamente as regras de `protocolo/hipoteses_v1.md` (§3.H1 e §3.H3b).

- **Pergunta**: mantidos equivalentes o pré-treino supervisionado (`ImageNet-1k`), o porte (`~28–30 M`), a pirâmide hierárquica (`4/8/16/32`), a `Grade do ALP` (`32×32`) e a receita `EFT-SAM`, o `VMamba-Tiny` (mistura espacial global linear) supera simultaneamente `ConvNeXt-Tiny` (convolucional local `7×7`) e `Swin-Tiny` (atenção em janelas) em `Dice ALP` adaptado nos 20 suportes de pólipos?
- **Hipótese que testa**: **H1** (100% confirmatória) + controle congelado de apoio na validação abdominal (**H3b**).
- **O que é comparado**:
  1. **Pólipos `V` — Congelados (`CCA=1`, `672 px`, `grade=32`):**
     - Triagem em `S00` sobre `{estágio 2 (sem_norm, ln_unitaria), estágio 3 (checkpoint, ln_unitaria)}` escolhida por `Dice ALP`, levando o vencedor e a linha fixa `estágio 2 (sem_norm)` aos 20 suportes `S00`–`S19` para `convnext_tiny` e `swin_t` (`python scripts/avaliar.py --modelo <m> --estagio <e> --norm <n> --cca --suportes ...`).
  2. **Pólipos `V` — Adaptados (`EFT-SAM`, regra justa em 2 níveis):**
     - *Nível 1 (padrão — 1 treino por controle):* `python scripts/treinar_regioes.py configs/eft_regioes/convnext_tiny_sam.yaml` e `swin_t_sam.yaml` (`estágio 3 + checkpoint`, `lr=1e-5`, `wd=0,01`, `10.000` passos, `semente=1234`, mesmo `plano_SAM` de `1.231` imagens). Triagem simétrica apenas em `S00` sobre `[1000, 2000, 4000, 7000, 10000]` × `{estágio 2 (sem_norm, ln_unitaria), estágio 3 (checkpoint, ln_unitaria)}` (`20` avaliações de 1 suporte por modelo) escolhida por **`Dice ALP`**, levando o vencedor aos 20 suportes `S00`–`S19` (e medindo também a linha `estágio 2 (sem_norm)` fixa nos 20 suportes quando distinta do vencedor).
     - *Nível 2 (resgate limitado — máx. 2 treinos extras por controle):* **somente se** um controle falhar em ganhar `≥ +0,03` em `Dice ALP` sobre sua própria base congelada em `S00` (ou divergir) com `lr=1e-5`, testar exclusivamente `lr=3e-6` e `lr=3e-5` (demais hiperparâmetros idênticos), repetir a mesma triagem em `S00` e encerrar ali.
     - *Gatilho de sementes extras:* expandir de 1 para 3 sementes (`2026` e `3037` com `embaralhar_plano: true`, avaliadas no passo/leitura vencedores da semente `1234`) **somente se** `|Δ̄_ALP|` contra `VMamba-Tiny` nos 20 suportes cair na zona de fronteira `[0,02; 0,04]`.
  3. **Abdome validação (`RM 5–9` e `CT 7–14`, protocolo `oficial`, `CCA=1`, `672 px`, `grade=32`, 5 suportes — zero treino EFT):**
     - `convnext_tiny` e `swin_t` congelados (`estágio 2`, `sem_norm`), adicionando `--pos-can 0.20` condicional **apenas se** o controle congelado apresentar déficit `≥ 0,10` em `Dice SAM` frente ao `DINOv2-L` congelado na respectiva modalidade.
- **O que fica fixo**: `R_op = 672 px`, `Grade do ALP = 32×32`, `CCA=1`, `point_mode="both"`, `dt_scale = 1`, `plano_SAM` (`1.231` imagens), conjunto `V` (`145` imgs, `S00`–`S19`) em pólipos e validação oficial (`5` suportes) no abdome, `NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)`.
- **Métrica**: **Métrica primária de H1:** **`Dice ALP`** no regime adaptado (`EFT-SAM`) nos 20 suportes `S00`–`S19` em `V` (`VMamba-Tiny` semente `1234` vs. controle semente `1234`, ou média de 3 sementes caso o gatilho `[0,02; 0,04]` dispare). `Dice SAM` e condição congelada reportados em paralelo, com diferença pareada `Δ̄`, mediana pareada, `k/20`, IC 95% bootstrap (`10.000`, semente `20261111`) e Wilcoxon pareado bilateral (`α = 0,05`).
- **Regra de decisão** (veredito binário estrito de `protocolo/hipoteses_v1.md` §3.H1):
  - **H1 é Corroborada** se e somente se o `VMamba-Tiny` superar **ambos** (`ConvNeXt-Tiny` **e** `Swin-Tiny`) simultaneamente pela **regra tripla** em `Dice ALP` adaptado (`Δ̄_ALP ≥ +0,03`, IC 95% `> 0` e Wilcoxon bilateral `p < 0,05`).
  - **H1 é Rejeitada** caso contrário (sem categoria *post-hoc* de "aceitação parcial", detalhando separadamente os dois subcontrastes no texto).
- **Máximo de execuções**:
  - *Pacote Nível 1 (padrão):* `2` treinos `EFT-SAM` (`10k` passos cada) + `48` avaliações de triagem em `S00` (`8` congeladas + `40` adaptadas) + até `160` avaliações nos 20 suportes em `V` (`2` modelos × até `2` leituras congeladas + `2` adaptadas × `20` sup) + `4` a `8` avaliações abdominais (`20` a `40` linhas em `abdome.csv`) ≈ `~13–16 h` de GPU.
  - *Teto absoluto (se todos os gatilhos Nível 2 e +2 sementes dispararem nos 2 controles):* até `10` treinos `EFT-SAM` (`2 + 4` resgate + `4` sementes), `128` triagens `S00`, `240` avaliações de 20 suportes em `V` e `8` avaliações abdominais.

## Resultado

Tabela a ser gerada por `python scripts/gerar_tabelas.py experimentos/E07_triade_h1` (apontar para `tabela.md`). Registros usados: a preencher.

## Decisão

A preencher após a execução.

## Adendo de 16/12/2026 (antes de rodar — revisões `F4` e `F7`)

- **Simetria na leitura dos modelos congelados (`F4` — adotada a opção (a), fiel a `protocolo/hipoteses_v1.md` §3.H1):**
  - Nos **modelos congelados** (em pólipos `V` e na validação abdominal `RM`/`CT`), **não há triagem de leitura em `S00`**: `convnext_tiny` e `swin_t` congelados são avaliados exclusivamente na **leitura fixa `estágio 2`, `sem_norm`, `672 px`, `grade=32`, `CCA=1`** nos `20` suportes `S00`–`S19` em `V` (e nos `5` suportes na validação abdominal), simetricamente ao `vmamba_tiny` congelado (`R0486`–`R0505`).
  - A triagem em `S00` na grade `{1000, 2000, 4000, 7000, 10000} × {estágio 2 (sem_norm, ln_unitaria), estágio 3 (checkpoint, ln_unitaria)}` por `Dice ALP` aplica-se **exclusivamente aos modelos adaptados (`EFT-SAM`)**.
  - **Atualização do máximo de execuções:** no pacote Nível 1, são `2` treinos `EFT-SAM` (`10k` passos), `40` triagens adaptadas em `S00` (`0` triagens congeladas), `40` avaliações congeladas nos 20 suportes em `V` (`2` modelos × `20`) + até `80` avaliações adaptadas nos 20 suportes em `V` (`2` modelos × até `2` leituras × `20`, totalizando até `120` avaliações de 20 suportes em `V`) e `4` a `8` avaliações abdominais (`20` a `40` linhas em `abdome.csv`). No teto absoluto (com gatilhos Nível 2 e +2 sementes): até `10` treinos, `120` triagens `S00`, `200` avaliações de 20 suportes em `V` e `8` avaliações abdominais.
- **Presença de `S00` nos 20 suportes (`F7` — registro para Ameaças à Validade):**
  - Como `S00` é usado na triagem do adaptado e integra os `20` suportes (`S00`–`S19`) na semente `1234`, há um pequeno viés otimista (`1/20` da amostra), idêntico ao da semente `1234` do `VMamba-Tiny` (`R0186`–`R0205`), a ser registrado explicitamente em *Ameaças à Validade* (além da confirmação cega em `T` `Kvasir`).

