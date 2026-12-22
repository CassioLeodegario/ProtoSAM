# Exp. 13 — Ablação Diagnóstica Simétrica com `CUDA Graphs` (`512` e `672 px`, `batch = 1`, `fp32`)

Gerado automaticamente de `cuda_graphs_ablacao.csv`; não edite à mão. *(Diagnóstico estrito fora do veredito binário oficial de `H2`, que permanece em PyTorch eager.)*

| Configuração | Res. (px) | Status | Latência *eager* med. [p25–p75] (ms) | Latência `CUDAGraph` med. [p25–p75] (ms) | Speedup (`eager/graph`) | Redução (%) | `max |Δ|` vs *eager* |
|---|---:|---|---|---|---|---:|---:|
| DINOv2-S (ViT-S/14, 22M) | 512 | `OK` | 12.517 [12.403–12.622] | 12.477 [12.400–12.620] | 1.00× | 0.3% | 0.00e+00 |
| DINOv2-L (ViT-L/14, 304M) | 512 | `OK` | 101.189 [100.666–101.485] | 101.517 [101.212–101.807] | 1.00× | -0.3% | 0.00e+00 |
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 512 | `OK` | 5.691 [5.575–6.288] | 5.796 [5.725–5.833] | 0.98× | -1.9% | 0.00e+00 |
| VMamba-T completo (e3/checkpoint, g=32) | 512 | `OK` | 6.720 [6.656–6.788] | 6.895 [6.875–6.932] | 0.97× | -2.6% | 0.00e+00 |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 512 | `OK` | 6.876 [6.850–6.886] | 6.838 [6.834–6.849] | 1.00× | 0.6% | 0.00e+00 |
| Swin-T completo (e3/checkpoint, g=32) | 512 | `OK` | 8.395 [8.356–8.624] | 8.280 [8.264–8.543] | 1.01× | 1.4% | 0.00e+00 |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 512 | `OK` | 7.900 [7.883–8.374] | 8.293 [7.919–8.439] | 0.95× | -5.0% | 0.00e+00 |
| DINOv2-S (ViT-S/14, 22M) | 672 | `OK` | 24.301 [23.852–24.959] | 24.373 [24.031–24.712] | 1.00× | -0.3% | 0.00e+00 |
| DINOv2-L (ViT-L/14, 304M) | 672 | `OK` | 234.956 [234.137–235.435] | 236.057 [235.738–236.292] | 0.99× | -0.5% | 0.00e+00 |
| VMamba-T truncado e2 (e2/sem_norm, g=32) | 672 | `OK` | 9.916 [9.463–10.091] | 9.834 [9.662–10.041] | 1.01× | 0.8% | 0.00e+00 |
| VMamba-T completo (e3/checkpoint, g=32) | 672 | `OK` | 11.153 [10.723–11.290] | 10.963 [10.809–11.148] | 1.02× | 1.7% | 0.00e+00 |
| ConvNeXt-T completo (e3/ln_unitaria, g=32) | 672 | `OK` | 12.473 [12.415–12.967] | 12.648 [12.563–12.924] | 0.99× | -1.4% | 0.00e+00 |
| Swin-T completo (e3/checkpoint, g=32) | 672 | `OK` | 14.242 [13.970–14.688] | 14.228 [14.074–14.463] | 1.00× | 0.1% | 0.00e+00 |
| MambaOut-T completo (e3/ln_unitaria, g=32) | 672 | `OK` | 13.641 [13.470–14.141] | 13.878 [13.587–14.280] | 0.98× | -1.7% | 0.00e+00 |
