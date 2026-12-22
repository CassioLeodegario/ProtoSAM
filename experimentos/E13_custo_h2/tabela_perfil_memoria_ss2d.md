# Exp. 13 — Perfil de Memória de Ativações por Estágio e por Subcomponente Interno do `SS2D` (`672` e `1024 px`)

Gerado automaticamente de `perfil_memoria_ss2d.csv`; não edite à mão.

| Escopo | Configuração | Res. (px) | Estágio / Subcomponente | Shape saída | Ativ. residente antes (MiB) | Pico local acima do residente global (MiB) | Salto local no componente (MiB) | Ativ. após componente (MiB) |
|---|---|---:|---|---|---:|---:|---:|---:|
| `estagio` | `vmamba_tiny_e3` | 672 | `patch_embed` | `[1, 96, 168, 168]` | 5.4 | **68.2** | 62.9 | 15.7 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[0].blocks` | `[1, 96, 168, 168]` | 15.7 | **371.7** | 355.9 | 26.0 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[0].downsample` | `[1, 192, 84, 84]` | 26.0 | **42.8** | 16.8 | 31.2 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[1].blocks` | `[1, 192, 84, 84]` | 20.9 | **198.9** | 178.0 | 26.0 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[1].downsample` | `[1, 384, 42, 42]` | 15.7 | **28.5** | 12.8 | 18.3 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[2].blocks` | `[1, 384, 42, 42]` | 13.1 | **101.8** | 88.6 | 15.7 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[2].downsample` | `[1, 768, 21, 21]` | 10.5 | **34.7** | 24.1 | 12.5 |
| `estagio` | `vmamba_tiny_e3` | 672 | `layers[3].blocks` | `[1, 768, 21, 21]` | 10.0 | **55.0** | 45.0 | 11.2 |
| `estagio` | `vmamba_tiny_e3` | 672 | `outnorm3` | `[1, 768, 21, 21]` | 8.7 | **10.0** | 1.3 | 10.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 672 | `patch_embed` | `[1, 96, 168, 168]` | 5.2 | **68.0** | 62.9 | 15.5 |
| `estagio` | `vmamba_tiny_e2_trunc` | 672 | `layers[0].blocks` | `[1, 96, 168, 168]` | 15.5 | **372.0** | 356.5 | 25.8 |
| `estagio` | `vmamba_tiny_e2_trunc` | 672 | `layers[0].downsample` | `[1, 192, 84, 84]` | 25.8 | **42.6** | 16.8 | 31.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 672 | `layers[1].blocks` | `[1, 192, 84, 84]` | 20.7 | **198.2** | 177.5 | 25.8 |
| `estagio` | `vmamba_tiny_e2_trunc` | 672 | `layers[1].downsample` | `[1, 384, 42, 42]` | 15.5 | **28.3** | 12.8 | 18.1 |
| `estagio` | `vmamba_tiny_e2_trunc` | 672 | `layers[2].blocks` | `[1, 384, 42, 42]` | 12.9 | **101.6** | 88.6 | 15.5 |
| `estagio` | `dinov2_s14` | 672 | `patch_embed` | `[1, 2304, 384]` | 5.2 | **8.5** | 3.4 | 8.5 |
| `estagio` | `dinov2_s14` | 672 | `blocks[0]` | `[1, 2305, 384]` | 8.5 | **42.8** | 34.3 | 11.9 |
| `estagio` | `dinov2_s14` | 672 | `blocks[6]` | `[1, 2305, 384]` | 8.5 | **42.8** | 34.3 | 11.9 |
| `estagio` | `dinov2_s14` | 672 | `blocks[11]` | `[1, 2305, 384]` | 8.5 | **43.3** | 34.8 | 11.9 |
| `estagio` | `dinov2_s14` | 672 | `norm` | `[1, 2305, 384]` | 8.5 | **11.9** | 3.4 | 11.9 |
| `estagio` | `dinov2_l14` | 672 | `patch_embed` | `[1, 2304, 1024]` | 5.2 | **14.2** | 9.0 | 14.2 |
| `estagio` | `dinov2_l14` | 672 | `blocks[0]` | `[1, 2305, 1024]` | 14.2 | **104.2** | 90.0 | 23.2 |
| `estagio` | `dinov2_l14` | 672 | `blocks[12]` | `[1, 2305, 1024]` | 14.2 | **104.2** | 90.0 | 23.2 |
| `estagio` | `dinov2_l14` | 672 | `blocks[23]` | `[1, 2305, 1024]` | 14.2 | **104.2** | 90.0 | 23.2 |
| `estagio` | `dinov2_l14` | 672 | `norm` | `[1, 2305, 1024]` | 14.2 | **23.2** | 9.0 | 23.2 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[0]` | `[1, 96, 168, 168]` | 5.2 | **36.4** | 31.2 | 15.5 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[1]` | `[1, 96, 168, 168]` | 15.5 | **109.8** | 94.3 | 25.8 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[2]` | `[1, 192, 84, 84]` | 15.5 | **41.9** | 26.4 | 20.7 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[3]` | `[1, 192, 84, 84]` | 10.3 | **57.5** | 47.2 | 15.5 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[4]` | `[1, 384, 42, 42]` | 10.3 | **25.6** | 15.3 | 12.9 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[5]` | `[1, 384, 42, 42]` | 7.8 | **31.0** | 23.3 | 10.3 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[6]` | `[1, 768, 21, 21]` | 7.8 | **23.7** | 15.9 | 9.5 |
| `estagio` | `convnext_tiny_e3` | 672 | `features[7]` | `[1, 768, 21, 21]` | 6.9 | **19.2** | 12.3 | 8.9 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.norm1` | `[1, 96, 168, 168]` | 15.5 | **26.1** | 10.6 | 25.8 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.in_proj` | `[1, 192, 168, 168]` | 25.8 | **46.5** | 20.7 | 46.5 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.conv2d` | `[1, 192, 168, 168]` | 46.5 | **67.2** | 20.7 | 67.2 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.CrossScan` | `[1, 4, 192, 28224]` | 46.5 | **149.9** | 103.4 | 129.2 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.x_proj` | `[1, 32, 28224]` | 129.2 | **133.2** | 4.0 | 133.2 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.dt_projs` | `[1, 768, 28224]` | 135.8 | **218.5** | 82.7 | 218.5 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.SelectiveScanCuda` | `[1, 768, 28224]` | 216.8 | **299.6** | 82.8 | 299.5 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.CrossMerge` | `[1, 192, 28224]` | 299.5 | **320.1** | 20.7 | 320.1 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.out_norm` | `[1, 192, 168, 168]` | 320.1 | **361.7** | 41.6 | 340.8 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.ss2d.out_proj` | `[1, 96, 168, 168]` | 67.2 | **77.5** | 10.3 | 77.5 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.norm2` | `[1, 96, 168, 168]` | 25.8 | **36.4** | 10.6 | 36.2 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.mlp.fc1` | `[1, 384, 168, 168]` | 36.2 | **77.5** | 41.3 | 77.5 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.mlp.act` | `[1, 384, 168, 168]` | 77.5 | **118.9** | 41.3 | 118.9 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L0.B0.mlp.fc2` | `[1, 96, 168, 168]` | 77.5 | **87.9** | 10.3 | 87.9 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.norm1` | `[1, 192, 84, 84]` | 20.7 | **25.9** | 5.2 | 25.8 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.in_proj` | `[1, 384, 84, 84]` | 25.8 | **36.2** | 10.3 | 36.2 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.conv2d` | `[1, 384, 84, 84]` | 36.2 | **46.5** | 10.3 | 46.5 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.CrossScan` | `[1, 4, 384, 7056]` | 36.2 | **87.9** | 51.7 | 77.5 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.x_proj` | `[1, 56, 7056]` | 77.5 | **79.0** | 1.5 | 79.0 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.dt_projs` | `[1, 1536, 7056]` | 80.3 | **121.7** | 41.3 | 121.7 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.SelectiveScanCuda` | `[1, 1536, 7056]` | 120.6 | **162.0** | 41.4 | 161.9 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.CrossMerge` | `[1, 384, 7056]` | 161.9 | **172.3** | 10.3 | 172.3 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.out_norm` | `[1, 384, 84, 84]` | 172.3 | **193.0** | 20.7 | 182.6 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.ss2d.out_proj` | `[1, 192, 84, 84]` | 46.5 | **51.7** | 5.2 | 51.7 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.norm2` | `[1, 192, 84, 84]` | 25.8 | **31.1** | 5.2 | 31.0 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.mlp.fc1` | `[1, 768, 84, 84]` | 31.0 | **51.7** | 20.7 | 51.7 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.mlp.act` | `[1, 768, 84, 84]` | 51.7 | **72.3** | 20.7 | 72.3 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L1.B0.mlp.fc2` | `[1, 192, 84, 84]` | 51.7 | **56.9** | 5.2 | 56.9 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.norm1` | `[1, 384, 42, 42]` | 12.9 | **15.5** | 2.6 | 15.5 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.in_proj` | `[1, 768, 42, 42]` | 15.5 | **20.7** | 5.2 | 20.7 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.conv2d` | `[1, 768, 42, 42]` | 20.7 | **25.8** | 5.2 | 25.8 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.CrossScan` | `[1, 4, 768, 1764]` | 20.7 | **46.5** | 25.8 | 41.3 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.x_proj` | `[1, 104, 1764]` | 41.3 | **42.1** | 0.7 | 42.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.dt_projs` | `[1, 3072, 1764]` | 42.7 | **63.4** | 20.7 | 63.4 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.SelectiveScanCuda` | `[1, 3072, 1764]` | 62.8 | **83.5** | 20.7 | 83.5 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.CrossMerge` | `[1, 768, 1764]` | 83.5 | **88.6** | 5.2 | 88.6 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.out_norm` | `[1, 768, 42, 42]` | 88.6 | **99.0** | 10.3 | 93.8 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.ss2d.out_proj` | `[1, 384, 42, 42]` | 25.8 | **28.4** | 2.6 | 28.4 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.norm2` | `[1, 384, 42, 42]` | 15.5 | **18.1** | 2.6 | 18.1 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.mlp.fc1` | `[1, 1536, 42, 42]` | 18.1 | **28.4** | 10.3 | 28.4 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.mlp.act` | `[1, 1536, 42, 42]` | 28.4 | **38.8** | 10.3 | 38.8 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 672 | `L2.B0.mlp.fc2` | `[1, 384, 42, 42]` | 28.4 | **31.0** | 2.6 | 31.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `patch_embed` | `[1, 96, 256, 256]` | 12.0 | **158.0** | 146.0 | 36.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[0].blocks` | `[1, 96, 256, 256]` | 36.0 | **862.5** | 826.5 | 60.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[0].downsample` | `[1, 192, 128, 128]` | 60.0 | **97.3** | 37.3 | 72.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[1].blocks` | `[1, 192, 128, 128]` | 48.0 | **460.1** | 412.1 | 60.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[1].downsample` | `[1, 384, 64, 64]` | 36.0 | **59.5** | 23.5 | 42.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[2].blocks` | `[1, 384, 64, 64]` | 30.0 | **236.2** | 206.2 | 36.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[2].downsample` | `[1, 768, 32, 32]` | 24.0 | **56.2** | 32.2 | 27.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `layers[3].blocks` | `[1, 768, 32, 32]` | 21.0 | **123.8** | 102.8 | 24.0 |
| `estagio` | `vmamba_tiny_e3` | 1024 | `outnorm3` | `[1, 768, 32, 32]` | 18.0 | **21.0** | 3.0 | 21.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 1024 | `patch_embed` | `[1, 96, 256, 256]` | 12.0 | **158.0** | 146.0 | 36.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 1024 | `layers[0].blocks` | `[1, 96, 256, 256]` | 36.0 | **862.5** | 826.5 | 60.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 1024 | `layers[0].downsample` | `[1, 192, 128, 128]` | 60.0 | **97.3** | 37.3 | 72.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 1024 | `layers[1].blocks` | `[1, 192, 128, 128]` | 48.0 | **460.1** | 412.1 | 60.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 1024 | `layers[1].downsample` | `[1, 384, 64, 64]` | 36.0 | **59.1** | 23.1 | 42.0 |
| `estagio` | `vmamba_tiny_e2_trunc` | 1024 | `layers[2].blocks` | `[1, 384, 64, 64]` | 30.0 | **235.8** | 205.8 | 36.0 |
| `estagio` | `dinov2_s14` | 1024 | `patch_embed` | `[1, 5329, 384]` | 12.0 | **19.8** | 7.8 | 19.8 |
| `estagio` | `dinov2_s14` | 1024 | `blocks[0]` | `[1, 5330, 384]` | 19.8 | **99.4** | 79.6 | 27.6 |
| `estagio` | `dinov2_s14` | 1024 | `blocks[6]` | `[1, 5330, 384]` | 19.8 | **99.4** | 79.6 | 27.6 |
| `estagio` | `dinov2_s14` | 1024 | `blocks[11]` | `[1, 5330, 384]` | 19.8 | **99.4** | 79.6 | 27.6 |
| `estagio` | `dinov2_s14` | 1024 | `norm` | `[1, 5330, 384]` | 19.8 | **27.7** | 7.8 | 27.6 |
| `estagio` | `dinov2_l14` | 1024 | `patch_embed` | `[1, 5329, 1024]` | 12.0 | **32.8** | 20.8 | 32.8 |
| `estagio` | `dinov2_l14` | 1024 | `blocks[0]` | `[1, 5330, 1024]` | 32.8 | **242.5** | 209.6 | 53.6 |
| `estagio` | `dinov2_l14` | 1024 | `blocks[12]` | `[1, 5330, 1024]` | 32.8 | **242.5** | 209.6 | 53.6 |
| `estagio` | `dinov2_l14` | 1024 | `blocks[23]` | `[1, 5330, 1024]` | 32.8 | **242.5** | 209.6 | 53.6 |
| `estagio` | `dinov2_l14` | 1024 | `norm` | `[1, 5330, 1024]` | 32.8 | **53.7** | 20.9 | 53.6 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[0]` | `[1, 96, 256, 256]` | 12.0 | **84.5** | 72.5 | 36.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[1]` | `[1, 96, 256, 256]` | 36.0 | **252.0** | 216.0 | 60.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[2]` | `[1, 192, 128, 128]` | 36.0 | **96.6** | 60.6 | 48.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[3]` | `[1, 192, 128, 128]` | 24.0 | **132.0** | 108.0 | 36.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[4]` | `[1, 384, 64, 64]` | 24.0 | **56.9** | 32.9 | 30.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[5]` | `[1, 384, 64, 64]` | 18.0 | **72.0** | 54.0 | 24.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[6]` | `[1, 768, 32, 32]` | 18.0 | **42.0** | 24.0 | 21.0 |
| `estagio` | `convnext_tiny_e3` | 1024 | `features[7]` | `[1, 768, 32, 32]` | 15.0 | **42.0** | 27.0 | 18.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.norm1` | `[1, 96, 256, 256]` | 36.0 | **60.5** | 24.5 | 60.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.in_proj` | `[1, 192, 256, 256]` | 60.0 | **108.0** | 48.0 | 108.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.conv2d` | `[1, 192, 256, 256]` | 108.0 | **156.0** | 48.0 | 156.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.CrossScan` | `[1, 4, 192, 65536]` | 108.0 | **348.0** | 240.0 | 300.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.x_proj` | `[1, 32, 65536]` | 300.0 | **308.0** | 8.0 | 308.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.dt_projs` | `[1, 768, 65536]` | 314.0 | **506.0** | 192.0 | 506.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.SelectiveScanCuda` | `[1, 768, 65536]` | 502.0 | **694.2** | 192.2 | 694.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.CrossMerge` | `[1, 192, 65536]` | 694.0 | **742.0** | 48.0 | 742.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.out_norm` | `[1, 192, 256, 256]` | 742.0 | **838.5** | 96.5 | 790.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.ss2d.out_proj` | `[1, 96, 256, 256]` | 156.0 | **252.0** | 96.0 | 180.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.norm2` | `[1, 96, 256, 256]` | 60.0 | **84.5** | 24.5 | 84.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.mlp.fc1` | `[1, 384, 256, 256]` | 84.0 | **180.0** | 96.0 | 180.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.mlp.act` | `[1, 384, 256, 256]` | 180.0 | **276.0** | 96.0 | 276.0 |
| `ss2d_stage0_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L0.B0.mlp.fc2` | `[1, 96, 256, 256]` | 180.0 | **204.0** | 24.0 | 204.0 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.norm1` | `[1, 192, 128, 128]` | 47.1 | **59.2** | 12.1 | 59.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.in_proj` | `[1, 384, 128, 128]` | 59.1 | **83.1** | 24.0 | 83.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.conv2d` | `[1, 384, 128, 128]` | 83.1 | **107.1** | 24.0 | 107.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.CrossScan` | `[1, 4, 384, 16384]` | 83.1 | **203.1** | 120.0 | 179.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.x_proj` | `[1, 56, 16384]` | 179.1 | **183.6** | 4.5 | 183.6 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.dt_projs` | `[1, 1536, 16384]` | 186.6 | **282.6** | 96.0 | 282.6 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.SelectiveScanCuda` | `[1, 1536, 16384]` | 280.1 | **376.2** | 96.1 | 376.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.CrossMerge` | `[1, 384, 16384]` | 376.1 | **400.1** | 24.0 | 400.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.out_norm` | `[1, 384, 128, 128]` | 400.1 | **448.3** | 48.1 | 424.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.ss2d.out_proj` | `[1, 192, 128, 128]` | 107.1 | **119.1** | 12.0 | 119.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.norm2` | `[1, 192, 128, 128]` | 59.1 | **71.2** | 12.1 | 71.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.mlp.fc1` | `[1, 768, 128, 128]` | 71.1 | **119.1** | 48.0 | 119.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.mlp.act` | `[1, 768, 128, 128]` | 119.1 | **167.1** | 48.0 | 167.1 |
| `ss2d_stage1_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L1.B0.mlp.fc2` | `[1, 192, 128, 128]` | 119.1 | **131.1** | 12.0 | 131.1 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.norm1` | `[1, 384, 64, 64]` | 30.0 | **36.0** | 6.0 | 36.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.in_proj` | `[1, 768, 64, 64]` | 36.0 | **48.0** | 12.0 | 48.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.conv2d` | `[1, 768, 64, 64]` | 48.0 | **60.0** | 12.0 | 60.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.CrossScan` | `[1, 4, 768, 4096]` | 48.0 | **108.0** | 60.0 | 96.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.x_proj` | `[1, 104, 4096]` | 96.0 | **97.6** | 1.6 | 97.6 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.dt_projs` | `[1, 3072, 4096]` | 99.1 | **147.1** | 48.0 | 147.1 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.SelectiveScanCuda` | `[1, 3072, 4096]` | 145.8 | **193.8** | 48.0 | 193.8 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.CrossMerge` | `[1, 768, 4096]` | 193.8 | **205.8** | 12.0 | 205.8 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.out_norm` | `[1, 768, 64, 64]` | 205.8 | **229.8** | 24.0 | 217.8 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.ss2d.out_proj` | `[1, 384, 64, 64]` | 60.0 | **66.0** | 6.0 | 66.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.norm2` | `[1, 384, 64, 64]` | 36.0 | **42.0** | 6.0 | 42.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.mlp.fc1` | `[1, 1536, 64, 64]` | 42.0 | **66.0** | 24.0 | 66.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.mlp.act` | `[1, 1536, 64, 64]` | 66.0 | **90.0** | 24.0 | 90.0 |
| `ss2d_stage2_blk0` | `vmamba_tiny_e2_trunc` | 1024 | `L2.B0.mlp.fc2` | `[1, 384, 64, 64]` | 66.0 | **72.0** | 6.0 | 72.0 |
