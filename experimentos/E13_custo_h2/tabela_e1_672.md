# Exp. 13 (`E1`) — Custo do Encoder Isolado (`alp.get_features`) em `R_op = 672 px` (`batch = 1`, PyTorch *eager* `fp32`) e Veredito Oficial de `H2`

Gerado automaticamente de `e1_encoder_isolado.csv` e `e1_repeticao_672.csv`; não edite à mão.

> **Definição simétrica do ponto medido:** `encoder isolado = alp.get_features` (inclui interpolação da entrada, *forward* do encoder e interpolação para a `Grade do ALP`, de forma idêntica para todos os modelos).

- **Veredito binário oficial de `H2` (1ª passada, `protocolo/hipoteses_v1.md` §3.H2):** **`REJEITADA`** *(2ª passada em ordem invertida `A1`: `REJEITADA`, concordam: `True`)*
  - Backend de atenção observado no `DINOv2-S @ 672 px` (`A2`): `pytorch_sdpa_mem_efficient` (`flags={'flash_sdp_enabled': True, 'mem_efficient_sdp_enabled': True, 'math_sdp_enabled': True, 'cudnn_sdp_enabled': True, 'xformers_instalado': None}`).
  - Referência `DINOv2-S @ 672 px`: latência `24.368 ms` (limiar `-10%` `<= 21.931 ms`) | `Pico de VRAM total` `128.4 MiB` (limiar `-10%` `<= 115.5 MiB`).
  - `VMamba-T completo (e3)`: `10.701 ms` (`+56.09%`, passa latência: `True`) | `488.7 MiB` (`-280.73%`, passa VRAM: `False`) | `R_cruz` latência: `384 px`, `R_cruz` VRAM: `>1024 px`.
  - `VMamba-T truncado e2`: `9.508 ms` (`+60.98%`, passa latência: `True`) | `418.4 MiB` (`-225.95%`, passa VRAM: `False`) | `R_cruz` latência: `384 px`, `R_cruz` VRAM: `>1024 px`.

| Configuração | Res. | Params (M) | Grade nativa → ALP | GFLOPs | Latência mediana [p25–p75] (ms) | VRAM pesos (MiB) | VRAM ativações (MiB) | Pico de VRAM total (MiB) | Δ lat. vs DINOv2-S | Δ VRAM total vs DINOv2-S |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| DINOv2-L (ViT-L/14, 304M) | 672 | 304.37 | `48² → 48²` | 959.203 | 228.454 [227.977–229.080] | 1161.1 | 104.2 | **1265.3** | +837.5% | +885.7% |
| DINOv2-B (ViT-B/14, 87M) | 672 | 86.58 | `48² → 48²` | 294.971 | 63.717 [62.800–64.515] | 330.3 | 81.4 | **411.7** | +161.5% | +220.7% |
| DINOv2-S (ViT-S/14, 22M) | 672 | 22.06 | `48² → 48²` | 98.545 | 24.368 [23.850–24.974] | 85.1 | 43.3 | **128.4** | +0.0% | +0.0% |
| VMamba-T completo (e3/checkpoint, g=32) | 672 | 29.94 | `21² → 32²` | 43.721 | 10.701 [10.612–11.057] | 117.1 | 371.7 | **488.7** | -56.1% | +280.7% |
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 672 | 11.83 | `42² → 32²` | 35.692 | 9.508 [9.396–9.868] | 46.4 | 372.0 | **418.4** | -61.0% | +225.9% |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 672 | 27.82 | `21² → 32²` | 40.237 | 12.371 [12.309–12.754] | 106.1 | 109.8 | **216.0** | -49.2% | +68.2% |
| Swin-T completo (e3/checkpoint, g=32) | 672 | 27.52 | `21² → 32²` | 40.584 | 13.971 [13.871–14.498] | 106.2 | 131.2 | **237.4** | -42.7% | +84.9% |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 672 | 22.91 | `21² → 32²` | 40.350 | 13.507 [13.410–14.148] | 88.6 | 186.5 | **275.1** | -44.6% | +114.3% |
| VMamba-T e2 sem truncamento físico (e2/sem_norm, g=32) | 672 | 29.94 | `42² → 32²` | 35.692 | 9.494 [9.399–9.874] | 117.1 | 371.4 | **488.5** | -61.0% | +280.6% |
| VMamba-T truncado e2 grade nativa (e2/sem_norm, g=42) | 672 | 11.83 | `42² → 42²` | 35.690 | 9.793 [9.692–10.142] | 46.4 | 372.0 | **418.4** | -59.8% | +225.9% |
| ConvNeXt-T truncado e2 (e2/sem_norm, g=32) | 672 | 12.35 | `42² → 32²` | 33.412 | 10.678 [10.531–11.188] | 47.1 | 109.8 | **156.9** | -56.2% | +22.3% |
| Swin-T truncado e2 (e2/sem_norm, g=32) | 672 | 12.15 | `42² → 32²` | 33.742 | 12.157 [12.091–12.610] | 47.2 | 130.8 | **178.0** | -50.1% | +38.7% |
| MambaOut-T truncado e2 (e2/sem_norm, g=32) | 672 | 12.85 | `42² → 32²` | 35.917 | 12.510 [12.357–12.921] | 49.9 | 186.5 | **236.4** | -48.7% | +84.1% |
| SAM-H image_encoder (ViT-H/16, ref. fixa) | 1024 | 637.03 | `64² → 64²` | 2982.219 | 888.955 [888.149–889.536] | 2494.1 | 3206.5 | **5700.6** | — | — |

## Checagem de Estabilidade Térmica (`A1` — 2ª Passada em Ordem Invertida em `672 px`)

| Célula (`672 px`) | Ordem 2ª passada | Latência 1ª passada (ms) | Latência 2ª passada (ms) | Deriva rel. latência (%) | VRAM total 1ª (MiB) | VRAM total 2ª (MiB) | Deriva rel. VRAM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 1 | 9.508 | 9.583 | +0.79% | 418.4 | 418.4 | +0.00% |
| VMamba-T completo (e3/checkpoint, g=32) | 2 | 10.701 | 11.164 | +4.33% | 488.7 | 488.7 | +0.00% |
| DINOv2-S (ViT-S/14, 22M) | 3 | 24.368 | 24.745 | +1.55% | 128.4 | 128.4 | +0.00% |
