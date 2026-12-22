# Exp. 13 (`E1b`) — Diagnóstico `Regime limitado por lançamento (launch-bound)` em `R_op = 672 px`

Gerado automaticamente de `e1b_launchbound_672.csv`; não edite à mão.

| Configuração | Batch | Latência parede total (ms) | Latência por imagem (ms/img) | `CUDA/Wall` (mesma janela CUPTI) | GPU ociosa (%) | Kernels / iter | Kernels / img |
|---|---:|---:|---:|---:|---:|---:|---:|
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 1 | 9.43 | **9.43** | 1.146 | n/d | 349 | 349 |
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 2 | 19.49 | **9.74** | 1.094 | n/d | 349 | 174 |
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 4 | 41.02 | **10.26** | 1.069 | n/d | 349 | 87 |
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 8 | 85.78 | **10.72** | 1.044 | 0.0% | 349 | 44 |
| VMamba-T completo (e3/checkpoint, g=32) | 1 | 10.60 | **10.60** | 1.162 | n/d | 470 | 470 |
| VMamba-T completo (e3/checkpoint, g=32) | 2 | 22.32 | **11.16** | 1.104 | n/d | 473 | 236 |
| VMamba-T completo (e3/checkpoint, g=32) | 4 | 45.03 | **11.26** | 1.077 | n/d | 468 | 117 |
| VMamba-T completo (e3/checkpoint, g=32) | 8 | 92.34 | **11.54** | 1.056 | n/d | 452 | 56 |
| DINOv2-S (ViT-S/14, 22M) | 1 | 23.58 | **23.58** | 0.996 | 0.4% | 297 | 297 |
| DINOv2-S (ViT-S/14, 22M) | 2 | 45.30 | **22.65** | 0.997 | 0.3% | 297 | 148 |
| DINOv2-S (ViT-S/14, 22M) | 4 | 90.16 | **22.54** | 0.999 | 0.2% | 297 | 74 |
| DINOv2-S (ViT-S/14, 22M) | 8 | 193.56 | **24.20** | 0.999 | 0.1% | 297 | 37 |
| DINOv2-L (ViT-L/14, 304M) | 1 | 233.10 | **233.10** | 0.999 | 0.1% | 585 | 585 |
| DINOv2-L (ViT-L/14, 304M) | 2 | 480.17 | **240.08** | 1.000 | 0.0% | 585 | 292 |
| DINOv2-L (ViT-L/14, 304M) | 4 | 975.36 | **243.84** | 1.000 | 0.0% | 585 | 146 |
| DINOv2-L (ViT-L/14, 304M) | 8 | 1983.97 | **248.00** | 1.000 | 0.0% | 585 | 73 |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 1 | 12.43 | **12.43** | 0.983 | 1.7% | 268 | 268 |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 2 | 26.47 | **13.24** | 0.986 | 1.4% | 268 | 134 |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 4 | 56.39 | **14.10** | 0.990 | 1.1% | 274 | 69 |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 8 | 122.71 | **15.34** | 0.999 | 0.1% | 297 | 37 |
| Swin-T completo (e3/checkpoint, g=32) | 1 | 13.93 | **13.93** | 0.951 | 4.9% | 570 | 570 |
| Swin-T completo (e3/checkpoint, g=32) | 2 | 29.56 | **14.78** | 0.988 | 1.2% | 569 | 285 |
| Swin-T completo (e3/checkpoint, g=32) | 4 | 62.62 | **15.66** | 0.996 | 0.4% | 578 | 144 |
| Swin-T completo (e3/checkpoint, g=32) | 8 | 136.86 | **17.11** | 0.994 | 0.6% | 604 | 76 |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 1 | 13.38 | **13.38** | 0.981 | 1.9% | 310 | 310 |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 2 | 29.68 | **14.84** | 0.996 | 0.4% | 322 | 161 |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 4 | 63.64 | **15.91** | 0.988 | 1.2% | 325 | 81 |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 8 | 135.23 | **16.90** | 0.999 | 0.1% | 339 | 42 |
