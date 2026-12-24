# Exp. 14 — Síntese Consolidada `H3a`, Micro-Média nas `738` Imagens de Teste e Subtabela `S00` (Tabela 4 `ProtoSAM`)

Gerado automaticamente de `resultados/registro.csv` (`R0900`–`R1599`, `CCA=1`, `672 px`); não edite à mão.

## 1. Veredito Binário Oficial de `H3a` (`S00`–`S19`, média das 3 sementes do `VMamba-T`): **REJEITADA**

| Componente | Domínio (Imagens) | `Ganho de adaptação (EFT)` em `Dice SAM` `[IC 95%] (med; p; vitórias)` | Paralelo em `Dice ALP` `[IC 95%] (med; p; vitórias)` | Cumpre regra tripla (`≥ +0,03`, IC `> 0`, `p < 0,05`) em `Dice SAM`? |
|---|---|---|---|---|
| `G_T` (`Kvasir`) | In-domain (`100`) | +0,094 [+0,059; +0,132] (med +0,079; p=2,7e-05; 18/20) | +0,102 [+0,077; +0,125] (med +0,097; p=2,0e-06; 20/20) | Sim |
| `G_T_clinicdb` (`CVC-ClinicDB`) | In-domain (`62`) | +0,119 [+0,078; +0,158] (med +0,114; p=4,8e-05; 17/20) | +0,111 [+0,081; +0,142] (med +0,112; p=2,0e-06; 20/20) | Sim |
| **`G_in = 0,5·G_T + 0,5·G_ClinicDB`** | **Macro In-domain (`162`)** | **+0,107 [+0,070; +0,142] (med +0,094; p=3,6e-05; 17/20)** | +0,106 [+0,080; +0,133] (med +0,106; p=2,0e-06; 20/20) | **Sim (Condição 1 OK)** |
| `G_T_colondb` (`CVC-ColonDB`) | Out-of-domain (`380`) | +0,072 [+0,046; +0,098] (med +0,079; p=4,8e-05; 19/20) | +0,089 [+0,071; +0,107] (med +0,081; p=4,0e-06; 19/20) | Sim |
| `G_T_etis` (`ETIS-LaribPolypDB`) | Out-of-domain (`196`) | +0,101 [+0,061; +0,144] (med +0,066; p=2,7e-05; 18/20) | +0,108 [+0,076; +0,141] (med +0,089; p=6,0e-06; 19/20) | Sim |
| **`G_ood = 0,5·G_ColonDB + 0,5·G_ETIS`** | **Macro OOD (`576`)** | **+0,086 [+0,058; +0,115] (med +0,073; p=1,0e-05; 19/20)** | +0,098 [+0,075; +0,122] (med +0,102; p=4,0e-06; 19/20) | Sim |
| **`Q = G_in − G_ood` (`Queda fora de domínio`)** | **Contraste In − OOD (`738`)** | **+0,020 [-0,006; +0,047] (med +0,012; p=0,2162; 13/20)** | +0,008 [-0,004; +0,020] (med +0,009; p=0,2305; 12/20) | **Não (Condição 2 falha)** |

## 2. Micro-Média Ponderada nas `738` Imagens de Teste (`S00`–`S19`, `(100·T + 62·ClinicDB + 380·ColonDB + 196·ETIS) / 738`)

| Configuração | `Dice ALP` `738` (média ± dp, `n=20`) | `Dice SAM` `738` (média ± dp, `n=20`) |
|---|---|---|
| DINOv2-L congelado (grade 48x48) | 0,431 ± 0,122 | 0,510 ± 0,175 |
| DINOv2-S congelado (grade 48x48) | 0,382 ± 0,109 | 0,430 ± 0,160 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 0,295 ± 0,067 | 0,365 ± 0,113 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 0,410 ± 0,100 | 0,473 ± 0,134 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 0,380 ± 0,096 | 0,438 ± 0,132 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 0,386 ± 0,098 | 0,442 ± 0,133 |
| **VMamba-T EFT-SAM (média 3 sementes por suporte)** | 0,392 ± 0,098 | 0,451 ± 0,132 |

- **Ganho `EFT-SAM` (média 3 sem.) vs. `VMamba-T` congelado na micro-média `738` (`Dice SAM`):** +0,087 [+0,061; +0,113] (med +0,087; p=6,0e-06; 19/20)
- **Diferença `VMamba-T EFT-SAM` (média 3 sem.) vs. `DINOv2-L` congelado na micro-média `738` (`Dice SAM`):** -0,059 [-0,105; -0,013] (med -0,072; p=0,0362; 5/20)
- **Diferença `VMamba-T EFT-SAM` (média 3 sem.) vs. `DINOv2-S` congelado na micro-média `738` (`Dice SAM`):** +0,021 [-0,018; +0,060] (med +0,013; p=0,3488; 12/20)

## 3. Subtabela Isolada do Suporte `S00` (`Dice SAM`, Comparabilidade Direta com a Tabela 4 do `ProtoSAM`, `CCA=1`, `672 px`)

| Configuração (`S00` isolado) | `T` (`Kvasir`, `100`) | `T_clinicdb` (`62`) | `T_colondb` (`380`) | `T_etis` (`196`) | `Todos` (`738`, micro) |
|---|---:|---:|---:|---:|---:|
| DINOv2-L congelado (grade 48x48) | 0,802 | 0,696 | 0,679 | 0,652 | 0,690 |
| DINOv2-S congelado (grade 48x48) | 0,768 | 0,618 | 0,546 | 0,391 | 0,541 |
| VMamba-T congelado (e2/sem_norm, grade 32x32) | 0,519 | 0,386 | 0,435 | 0,276 | 0,400 |
| VMamba-T EFT-SAM s1234 (p=4000, e2/sem_norm) | 0,740 | 0,678 | 0,586 | 0,562 | 0,608 |
| VMamba-T EFT-SAM s2026 (p=4000, e2/sem_norm) | 0,735 | 0,686 | 0,558 | 0,564 | 0,595 |
| VMamba-T EFT-SAM s3037 (p=4000, e2/sem_norm) | 0,716 | 0,708 | 0,519 | 0,529 | 0,564 |
| **VMamba-T EFT-SAM (média das 3 sementes)** | 0,731 | 0,691 | 0,554 | 0,552 | 0,589 |
