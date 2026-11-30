# Sondas diagnósticas baratas (sem treino) — Pólipos × Abdome (`E12d` / Pós-qualificação)

Executadas em 29/11/2026 na VM (NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB) conforme o ticket
`11-executar-sondas-diagnosticas-abdome-e-sync-e12d.md`. Sem novos treinos e sem alteração do código
oficial (`models/vmamba.py` intacto; `scripts/abdome_diag.py` recebeu `--pos-can` com padrão `0.0`).

---

## 0. Sincronização do `E12d`

- `resultados/abdome.csv` sincronizado da VM para o clone local (`1.210` linhas = cabeçalho + `A0001`–`A1209`,
  SHA-256 `2b8205e4ca83b04f0fdab00a0cc4a740f9127999e997ca3348e1809d5fbc6917`).
- Adendo de 16/11 (`DINOv2-L + pos_can 0,20`, linhas `A1200`–`A1209`) preenchido em `ficha.md` (local e VM).

---

## 1. Sonda 1 (CPU, zero GPU) — Auditoria dos caches do `SAM-AMG`

### 1.1 Verificação de procedência (`custom_points="false"`)

| Cache | Código utilizado na geração | SHA-256 do `automatic_mask_generator.py` | Afetado por `custom_points="false"`? |
|---|---|---|---|
| **Pólipos** (`dados_SAM_EFT512_20261021T...`, out/2026) | `site-packages/segment_anything` (Meta oficial) | `c818960c61c4f51d3f5a2286034d4b5f491e05ab1e84f3155756d9d031375d01` | **Não** (`has_custom_points = False`) |
| **Abdome RM/CT** (`dados_eft/abdome_sam/{MR,CT}`, nov/2026) | `models/segment_anything` (vendorizado do fork ProtoSAM) | `5fd0186482a167855a82ebb1835c78556ed2fffbf970c90aabe4b99e61be4afd` | **Sim** (`custom_points: bool = "false"` em L52/L280) |

Mecanismo observado do bug no abdome: com `points_per_side=32` e `points_per_batch=16`, a segunda metade
de cada lote de 16 pontos horizontais recebe `label=0` (`x ∈ [0,25; 0,50)` e `[0,75; 1,0)`), deslocando os
centróides das propostas para a metade direita da imagem axial (`59,8%` em RM; `60,6%` em CT; vs. `48,0%` em
pólipos) e penalizando fortemente estruturas na metade esquerda (`RK` e fígado em RM), enquanto `LK` fica
na faixa positiva `[0,50; 0,75)`.

### 1.2 Volume de propostas, melhor sobreposição com GT e precisão por proposta

| Domínio / Recorte | Unidades avaliadas | Propostas válidas / unid. (média / med. / IQR) | % sem proposta (`0`) | Melhor `Dice` c/ alvo (média / med. / `≥0,50` / `==0`) | Melhor `IoU` c/ alvo (média / med.) | Taxa de acerto por proposta (`Dice ≥ 0,50` / `≥ 0,70`) |
|---|---|---|---|---|---|---|
| **Pólipos (candidatas filtradas)** | `1.304` imgs (`3.948` props) | `3,03` / `3,0` / `[2, 4]` | `5,6%` (`73/1.304`) | `0,582` / `0,880` / `60,9%` / `19,9%` | `0,536` / `0,786` | **`24,1%`** (`950/3.948`) / `21,5%` *(alvo = pólipo)* |
| **Pólipos (AMG bruto, pré-filtro)** | `1.304` imgs | `36,48` / `36,0` / `[21, 50]` | `0,0%` | `0,672` / `0,886` / `66,3%` / `0,0%` | `0,597` / `0,795` | — |
| **RM CHAOS — todas fatias (`p10–19`)** | `374` fatias (`1.563` props) | `4,18` / `4,0` / `[2, 6]` | `7,5%` (`28/374`) | Rins: `0,703` / `0,926` / `76,0%` / `21,9%`<br>Todos 4 órgãos: `0,455` / `0,218` / `49,2%` / `41,9%` | Rins: `0,653` / `0,863`<br>Todos: `0,421` / `0,122` | `22,0%` (`344/1.563`) / `21,0%` *(qualquer órgão)* |
| **RM CHAOS — `Setting 2` (sem rim)** | `220` fatias (`642` props) | `2,92` / `3,0` / `[1, 4]` | **`12,7%`** (`28/220`) | *(rins excluídos; fígado `0,096`, baço `0,550`)* | — | **`10,9%`** (`70/642`) *(qualquer órgão)* |
| **CT SABS — todas fatias (`p15–29`, passo 3)** | `592` fatias (`5.551` props) | `9,38` / `9,0` / `[6, 12]` | `0,0%` (`0/592`) | Rins: `0,677` / `0,901` / `73,5%` / `19,0%`<br>Todos 13 órgãos: `0,379` / `0,028` / `39,8%` / `38,4%` | Rins: `0,626` / `0,819`<br>Todos: `0,340` / `0,014` | `15,5%` (`861/5.551`) / `13,5%` *(qualquer órgão)* |
| **CT SABS — `Setting 2` (sem rim)** | `431` fatias (`3.665` props) | `8,50` / `8,0` / `[6, 10]` | `0,0%` (`0/431`) | *(rins excluídos; maioria dos órgãos <0,25)* | — | **`8,1%`** (`298/3.665`) *(qualquer órgão)* |

- **Detalhe por órgão em RM:** `LK` média `0,786` (med. `0,933`, `==0: 11,0%`), `RK` média `0,614` (med. `0,909`, `==0: 33,6%`), `Spleen` `0,550` (med. `0,812`, `==0: 34,6%`), `Liver` **`0,096`** (med. `0,000`, `==0: 70,7%`).
- **Detalhe por órgão em CT:** `LK` média `0,849` (med. `0,921`, `==0: 4,3%`), `RK` média `0,502` (med. `0,827`, `==0: 34,1%`), `Liver` `0,546`, `Spleen` `0,534`, `Stomach` `0,536`, `Aorta` `0,535`, enquanto órgãos de baixo contraste/pequenos colapsam (`Pancreas 0,240`, `Gallbladder 0,197`, `PS_Vein 0,104`, `Esophagus 0,079`, `IVC 0,061`, `AG_R 0,001`, `AG_L 0,008`).
- **Custo offline recuperado de `indice.json` (bônus para H2/Exp. 13):** geração do cache `SAM-AMG` nas `1.304` imagens de pólipos levou **`3.098,0 s` (`51,6 min`, `2,38 s/img`)** na RTX 5090.

---

## 2. Sonda 2 — Mecanismo do `pos_can = 0,20` na métrica do `E12b` (simétrica nos dois encoders)

Comparação pareada nos **3 suportes do `E12b`** (`RM: P05–P07`, `n = 367` fatias; `CT: P07–P09`, `n = 1.169` fatias), protocolo oficial (`partes`, `CCA=1`), combinando `rascunho/E12b_diag/*.csv` (sem `pos_can`), os `fatias.csv` dos runs `E12d` (`pos_can = 0,20`, idênticos em `0,000000` ao `E12b`) e o complemento GPU de `outro_alp` (`max_diff = 0,00e+00`, `0` pixels de diferença em `5.184` fatias).

### 2.1 Saída final do pipeline (`SAM`, `CCA=1`)

| Modalidade | Encoder | `pos_can` | `Dice` fatia | Fatias `Dice = 0` (`err0`) | Área no alvo (`tp/pred`) | **Área no outro rim (`outro/pred`)** | **Razão `pred/gt`** |
|---|---|---|---|---|---|---|---|
| **RM** (`3 sup`, `n=367`) | `DINOv2-L` | `0,00` | `0,738` | `11,4%` | `66,1%` | `0,3%` | `1,35` |
| **RM** (`3 sup`, `n=367`) | `DINOv2-L` | `0,20` | `0,775` (`+0,037`) | `8,4%` | `72,3%` | `0,0%` | `1,27` |
| **RM** (`3 sup`, `n=367`) | `VMamba-T` | `0,00` | `0,507` | **`35,4%`** | `44,0%` | **`11,5%`** | `1,50` |
| **RM** (`3 sup`, `n=367`) | `VMamba-T` | `0,20` | `0,726` (`+0,219`) | **`8,7%`** *(−4,1×)* | `62,0%` | **`1,8%`** *(−6,4×)* | `1,46` |
| **CT** (`3 sup`, `n=1.169`) | `DINOv2-L` | `0,00` | `0,568` | `22,3%` | `56,3%` | `1,2%` | `1,27` |
| **CT** (`3 sup`, `n=1.169`) | `DINOv2-L` | `0,20` | `0,612` (`+0,044`) | `16,3%` | `60,4%` | `0,4%` | `1,27` |
| **CT** (`3 sup`, `n=1.169`) | `VMamba-T` | `0,00` | `0,337` | **`44,5%`** | `21,0%` | **`8,8%`** | **`2,58`** |
| **CT** (`3 sup`, `n=1.169`) | `VMamba-T` | `0,20` | `0,506` (`+0,169`) | **`20,1%`** *(−2,2×)* | `36,6%` | **`2,2%`** *(−4,0×)* | **`2,13`** |

*(Confirmação nos **5 suportes completos** com `pos_can = 0,20`: RM `DINOv2-L` `Dice=0,780`, `err0=7,7%`, `outro=0,0%`, `pred/gt=1,27` vs. `VMamba-T` `Dice=0,728`, `err0=9,2%`, `outro=1,5%`, `pred/gt=1,38`; CT `DINOv2-L` `Dice=0,642`, `err0=14,2%`, `outro=0,2%`, `pred/gt=1,44` vs. `VMamba-T` `Dice=0,512`, `err0=16,5%`, `outro=1,7%`, `pred/gt=2,55`.)*

### 2.2 Máscara grossa intermediária (`ALP`, antes do `CCA` e `SAM`)

| Modalidade | Encoder | `pos_can` | `Dice ALP` | Fatias `Dice = 0` (`err0`) | Área no alvo (`tp/pred`) | **Área no outro rim (`outro/pred`)** | **Razão `pred/gt`** |
|---|---|---|---|---|---|---|---|
| **RM** (`3 sup`, `n=367`) | `DINOv2-L` | `0,00` | `0,590` | `4,6%` | `51,7%` | `6,8%` | `1,49` |
| **RM** (`3 sup`, `n=367`) | `DINOv2-L` | `0,20` | `0,679` | `3,8%` | `61,6%` | `2,1%` | `1,40` |
| **RM** (`3 sup`, `n=367`) | `VMamba-T` | `0,00` | `0,392` | `5,7%` | `29,1%` | **`16,3%`** | `2,32` |
| **RM** (`3 sup`, `n=367`) | `VMamba-T` | `0,20` | `0,557` | `3,0%` | `43,3%` | **`5,7%`** *(−2,9×)* | `2,00` |
| **CT** (`3 sup`, `n=1.169`) | `DINOv2-L` | `0,00` | `0,420` | `7,7%` | `37,7%` | `8,6%` | `1,54` |
| **CT** (`3 sup`, `n=1.169`) | `DINOv2-L` | `0,20` | `0,473` | `7,0%` | `44,8%` | `4,1%` | `1,38` |
| **CT** (`3 sup`, `n=1.169`) | `VMamba-T` | `0,00` | `0,241` | `16,2%` | `15,1%` | **`11,5%`** | **`4,19`** |
| **CT** (`3 sup`, `n=1.169`) | `VMamba-T` | `0,20` | `0,329` | `10,8%` | `22,3%` | **`8,1%`** | **`3,33`** |

**Leitura mecanística:** sem `pos_can`, o `VMamba-T` congelado ativa ambos os rins no `ALP` (`16,3%` RM / `11,5%` CT no contralateral), fazendo o `CCA` selecionar o componente errado e derrubando o `SAM` em erro total (`35,4%` RM / `44,5%` CT). Com `pos_can = 0,20`, a confusão contralateral no `SAM` cai `6,4×` em RM e `4,0×` em CT, e o `err0` do `VMamba-T` em RM (`8,7%`) praticamente empata com o do `DINOv2-L` (`8,4%`). Em CT, porém, a razão `pred/gt` do `VMamba-T` permanece elevada (`3,33` no `ALP` e `2,13` no `SAM`, vs. `1,38` e `1,27` no `DINOv2-L`), quantificando diretamente o déficit residual de aparência/semântica em tecidos moles de baixo contraste.

---

## 3. Sonda 3 (~27 min GPU, sem treino) — Passo de discretização `Δ_t` (`dt_scale`) no `VMamba-T` congelado

Configuração: `VMamba-T` congelado (estágio 2, `sem_norm`, `672 px`, `grade=32`, **sem `pos_can`**), escalando
$\Delta_t = \text{softplus}(\text{dts} + b_\Delta)$ por `dt_scale ∈ {1/3, 1/2, 1, 2}` via wrapper temporário em
`models.vmamba.selective_scan_fn` (verificação de identidade para `dt_scale = 1`: `min_cos_sim = 0,999999`
nos 1.024 tokens do estágio 2; código oficial intacto). Saída bruta salva na VM em `rascunho/sonda3_dt_scale/resumo.json`.

| `dt_scale` | Pólipos `V (S00)` `ALP` (Δ) | Pólipos `V (S00)` `SAM CCA=1` (Δ) | Pólipos `V (S00)` `SAM CCA=0` (Δ) | RM `P05` `ALP` (Δ) | RM `P05` `SAM CCA=1` (Δ) | RM `P05` `RK` / `LK` (`SAM`) | RM `P05` `Dice 3D` | RM `P05` `outro_rim` | RM `P05` `err0` |
|---|---|---|---|---|---|---|---|---|---|
| **`1/3`** (`224/672`) | `0,4528` (`+0,0035`) | `0,5192` (`−0,0034`) | `0,4989` (`−0,0107`) | `0,4262` (`+0,0292`) | **`0,6522` (`+0,1072`)** | `0,623` / `0,681` | **`0,6793`** | `10,5%` | **`23,2%`** |
| **`1/2`** | **`0,4718` (`+0,0225`)** | **`0,5748` (`+0,0522`)** | **`0,5544` (`+0,0447`)** | **`0,4359` (`+0,0390`)** | **`0,6349` (`+0,0899`)** | `0,656` / `0,614` | **`0,6739`** | `9,5%` | **`24,8%`** |
| **`1`** *(padrão)* | `0,4493` *(ref)* | `0,5226` *(ref)* | `0,5097` *(ref)* | `0,3969` *(ref)* | `0,5450` *(ref)* | `0,550` / `0,540` | `0,5775` | `7,4%` | `32,8%` |
| **`2`** | `0,4181` (`−0,0313`) | `0,5582` (`+0,0356`) | `0,5287` (`+0,0191`) | `0,2892` (`−0,1077`) | `0,3849` (`−0,1601`) | `0,355` / `0,414` | `0,4109` | `9,9%` | `44,0%` |

### Leitura e verificação da trava dura (`≥ +0,03`)

- **A trava dura NÃO foi disparada:** `dt_scale = 1/2` ultrapassou `+0,03` simultaneamente em pólipos (`+0,0522` em `SAM CCA=1`, `+0,0447` em `SAM CCA=0`, `+0,0225` em `ALP`) e em RM `P05` (`+0,0390` em `ALP`, `+0,0899` em `SAM`), e `dt_scale = 1/3` (exatamente a razão `224 / 672` entre a resolução de pré-treino e a de avaliação) atingiu **`+0,1072` em `SAM`** (`+0,1018` em `Dice 3D`) em RM `P05`, enquanto `dt_scale = 2` derrubou RM `P05` em **`−0,1601`**.
- **Dois significados científicos imediatos:**
  1. **Decaimento de estado sob extrapolação de resolução (`224 → 672 px`):** corrobora a previsão teórica de *DeciMamba*/*LongMamba* — ao triplicar o lado da imagem (9× mais tokens), o decaimento exponencial $\exp(\Delta_t A)$ encolhe o campo receptivo efetivo do `VMamba-T` congelado; reduzir $\Delta_t$ restaura contexto global sem alterar pesos nem eliminar a confusão contralateral (`outro_rim` permanece `9,5–10,5%`, mecanismo ortogonal ao `pos_can`).
  2. **Causalidade do operador `SS2D` (3% dos FLOPs):** variar apenas $\Delta_t$ dentro do scan seletivo produz uma faixa dinâmica de **`26,7 p.p.`** em RM `P05` (`0,385 → 0,652`) e `+5,2 p.p.` em pólipos `S00`, demonstrando empiricamente que a recorrência seletiva não é inerte na representação entregue ao `ALP`.
- **Decisão pendente (sem expandir escopo automaticamente):** o protocolo principal congelado (`dt_scale = 1`) permanece inalterado; decidir com o Cássio/Prof. Alexei se `dt_scale` fica como achado diagnóstico de destaque na Discussão + Trabalho Futuro ou se merece uma verificação rápida multi-suporte sem treino (5 suportes RM/CT e/ou 20 suportes `V`).

### 3.1 Checagem multi-suporte sem treino (`30/11/2026`, protocolo congelado `dt_scale = 1` inalterado)

Para evitar a armadilha de suporte único (`S00` e `RM P05`), executamos a checagem multi-suporte sem treino
(`VMamba-T` congelado, estágio 2 `sem_norm`, `672 px`, `grade=32`, `CCA=1`, sem `pos_can`; saída em
`rascunho/sonda3_dt_scale_multisup/resumo_multisup.json`):

| Domínio / Escala | Suportes (`n`) | `ALP` (base → `dt`) | `Δ ALP` [IC 95%] (`ganha`, `p`) | `SAM` (base → `dt`) | `Δ SAM` [IC 95%] (`ganha`, `p`) | `outro_sam` / `err0` / `pred/gt` |
|---|---|---|---|---|---|---|
| **Pólipos `V` — `dt = 1/2`** | `20` (`S00–S19`) | `0,447 → 0,429` | **`−0,018`** `[−0,032; −0,005]` (`6/20`, `p=0,033`) | `0,536 → 0,502` | **`−0,034`** `[−0,063; −0,005]` (`6/20`, `p=0,036`) | — |
| **RM CHAOS — `dt = 1/2`** | `5` (`P05–P09`) | `0,385 → 0,427` | **`+0,042`** `[+0,034; +0,049]` (`5/5`, `p=0,0625`) | `0,504 → 0,577` | **`+0,073`** `[+0,037; +0,109]` (`5/5`, `p=0,0625`) | `12,3%` / `27,9%` / `1,50` (`3D: 0,612`) |
| **RM CHAOS — `dt = 1/3`** | `5` (`P05–P09`) | `0,385 → 0,426` | **`+0,041`** `[+0,023; +0,060]` (`5/5`, `p=0,0625`) | `0,504 → 0,608` | **`+0,104`** `[+0,051; +0,165]` (`5/5`, `p=0,0625`) | `11,5%` / `25,0%` / `1,56` (`3D: 0,639`) |
| **CT SABS — `dt = 1/2`** | `5` (`P07–P11`) | `0,239 → 0,230` | `−0,008` `[−0,033; +0,013]` (`3/5`, `p=0,81`) | `0,350 → 0,372` | `+0,023` `[−0,028; +0,080]` (`3/5`, `p=0,63`) | `4,1%` / `22,6%` / **`5,31`** (`3D: 0,336`) |
| **CT SABS — `dt = 1/3`** | `5` (`P07–P11`) | `0,239 → 0,204` | **`−0,035`** `[−0,058; −0,016]` (`0/5`, `p=0,0625`) | `0,350 → 0,342` | `−0,008` `[−0,060; +0,044]` (`2/5`, `p=0,81`) | `3,7%` / `19,0%` / **`6,67`** (`3D: 0,290`) |

- **Veredito multi-suporte (lição metodológica + mecanismo dependente do domínio):**
  1. **Em pólipos (`20 suportes`):** o `+0,052` observado em `S00` era um **falso positivo de suporte único** — nos 20 suportes, `dt_scale = 1/2` **piora** tanto `ALP` (`−0,018`, `6/20`, `p = 0,033`) quanto `SAM` (`−0,034`, `6/20`, `p = 0,036`), reforçando a necessidade de avaliação multi-suporte e mantendo `dt_scale = 1` no protocolo principal.
  2. **Em RM CHAOS (`5/5`):** o ganho sem treino se confirma integralmente nos 5 suportes — `dt_scale = 1/3` (`224/672`) eleva `SAM` em **`+0,104`** (`0,504 → 0,608`, `5/5`, `3D = 0,639`), preservando `outro_sam = 11,5%` (mecanismo de campo receptivo ortogonal ao `pos_can`).
  3. **Em CT SABS (`5 suportes`):** expandir o campo receptivo via redução de `Δ_t` agrava a super-segmentação em baixo contraste (`pred/gt` sobe para `5,31` em `dt=1/2` e `6,67` em `dt=1/3`, derrubando `ALP` em `0/5` para `dt=1/3`), corroborando que em CT o gargalo dominante é a separabilidade de aparência entre tecidos moles.
