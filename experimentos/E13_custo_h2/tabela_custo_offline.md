# Exp. 13 (Camada 3) — `Custo offline de adaptação` na `RTX 5090 Laptop GPU (24 GB)`

Gerado automaticamente de `custo_offline_adaptacao.csv`; não edite à mão.

| Etapa / Configuração | Pseudo-máscara | Passo op. (`p*`) | Tempo até `p*` (min) | Tempo 10k / total (min) | Mediana log (`s/p`) | Pico VRAM log (GiB / MiB) | Calib. GPU livre ≥22 GiB (`s/p` / MiB) | Observação |
|---|---|---:|---:|---:|---:|---|---|---|
| DINOv2-L / DINOv2-S congelados (training-free) | nenhuma | 0 | 0.00 | 0.00 | 0.0000 | 0.000 GiB (0 MiB) | — | Zero custo offline de propostas ou treino EFT. |
| Geração de propostas SAM-AMG (1.304 imgs, 512 px -> 1.231 úteis) | SAM-AMG | 1304 | 51.60 | 48.96 | 2.2528 | 5.597 GiB (5731 MiB) | 2.2528 s / 5731 MiB | Tempo log histórico (hipoteses_v1.md:51.6m); amostra 20 imgs: 2.253s/img (×1304 = 49.0 min), VRAM pesos=2510 + ativ=3222 MiB. |
| Superpixels de Felzenszwalb em CPU (1.304 imgs, 256 px -> 1.231 úteis) | SP256 | 1304 | — | — | — | 0.000 GiB (0 MiB) | — | Extração em CPU (sem GPU); zero VRAM de propostas. |
| VMamba-T EFT-SAM s1234 (10k) | SAM-AMG | 4000 | 7.10 | 17.93 | 0.1061 | 3.966 GiB (4061 MiB) | 0.1081 s / 4054 MiB | Ponto operacional congelado p=4000 (out/2026). |
| VMamba-T EFT-SAM s2026 (4k) | SAM-AMG | 4000 | 7.22 | 7.22 | 0.1067 | 3.960 GiB (4055 MiB) | 0.1081 s / 4054 MiB | Semente extra s2026 treinada direto até p=4000. |
| VMamba-T EFT-SAM s3037 (4k) | SAM-AMG | 4000 | 7.16 | 7.16 | 0.1057 | 3.961 GiB (4056 MiB) | 0.1081 s / 4054 MiB | Semente extra s3037 treinada direto até p=4000. |
| ConvNeXt-T EFT-SAM s1234 (10k) | SAM-AMG | 2000 | 8.83 | 44.24 | 0.1599 | 2.248 GiB (2302 MiB) | 0.1200 s / 2292 MiB | STEP 03 rodou com 19,19 GiB livres; ver colunas calib_livre (>=22 GiB). |
| Swin-T EFT-SAM s1234 (10k) | SAM-AMG | 10000 | 36.19 | 36.19 | 0.1323 | 2.196 GiB (2249 MiB) | 0.0942 s / 2242 MiB | STEP 03 rodou com 19,19 GiB livres; ver colunas calib_livre (>=22 GiB). |
| MambaOut-T EFT-SAM s1234 (10k) | SAM-AMG | 7000 | 15.26 | 21.75 | 0.1286 | 2.754 GiB (2820 MiB) | 0.1281 s / 2809 MiB | STEP 03 (19,19 GiB livres); comparar com s2026/s3037 (23,15 GiB livres). |
| MambaOut-T EFT-SAM s2026 (10k, GPU livre) | SAM-AMG | 7000 | 15.16 | 21.66 | 0.1280 | 2.754 GiB (2820 MiB) | 0.1281 s / 2809 MiB | STEP 04b com 23,15 GiB livres (custo_contaminado=False). |
| MambaOut-T EFT-SAM s3037 (10k, GPU livre) | SAM-AMG | 7000 | 15.25 | 21.79 | 0.1288 | 2.755 GiB (2821 MiB) | 0.1281 s / 2809 MiB | STEP 04b com 23,15 GiB livres (custo_contaminado=False). |
| DINOv2-S EFT-SAM s1234 (Exp. 15, 10k) | SAM-AMG | 10000 | 25.63 | 25.63 | 0.1521 | 1.812 GiB (1855 MiB) | 0.1515 s / 1830 MiB | Exp. 15 (p*=10000 selecionado em S00). |
| DINOv2-L EFT-SAM s1234 (Exp. 15, 10k) | SAM-AMG | 10000 | 180.33 | 180.33 | 1.0800 | 11.197 GiB (11466 MiB) | — | Exp. 15 (p*=10000 selecionado em S00). |
| VMamba-T EFT-SP s1234 (contraste SP256, 10k) | SP256 | 1000 | 1.81 | 18.00 | 0.1062 | 3.963 GiB (4058 MiB) | 0.1081 s / 4054 MiB | Contraste descritivo EFT-SP (p*=1000 em E15b; zero GPU nas propostas, -8 a -10 p.p. Dice). |
