"""Testes automáticos de Truncamento físico de estágio (estágio 2, truncar=True em protovm.encoder).

    python tests/test_truncamento_estagio2.py

Verifica (Checklist B item 4 e Checklist M item 2):
1. Recusa de combinações inválidas: truncar=True com treino=True, estagio=3 ou dinov2_*;
2. Identidade numérica exata (max_abs_diff == 0.0) de get_features e de alp.forward entre
   truncar=True e truncar=False no estágio 2 (sem_norm e ln_unitaria) para todos os 4 encoders
   hierárquicos (vmamba_tiny, convnext_tiny, swin_t, mambaout_tiny) com pesos pré-treinados;
3. Identidade numérica exata também quando carregado um checkpoint adaptado EFT-SAM real
   (se disponível na máquina) antes do truncamento físico;
4. Contagem exata de parâmetros removidos calculada dinamicamente a partir dos módulos descartados
   (sem constantes mágicas escritas à mão) e redução real de VRAM de pesos alocada na GPU.
"""
import gc
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

MODELOS_HIER = ('vmamba_tiny', 'convnext_tiny', 'swin_t', 'mambaout_tiny')


def _params_descartados_esperados(modelo, enc_completo):
    """Calcula dinamicamente nos próprios submódulos quantos parâmetros _truncar_estagio2 deve remover."""
    if modelo.startswith('vmamba_'):
        p_down2 = sum(p.numel() for p in enc_completo.layers[2].downsample.parameters())
        p_l3 = sum(p.numel() for layer in list(enc_completo.layers)[3:] for p in layer.parameters())
        p_norm = sum(p.numel() for p in enc_completo.outnorm3.parameters())
        return p_down2 + p_l3 + p_norm
    if modelo in ('convnext_tiny', 'swin_t'):
        p_f = sum(p.numel() for m in list(enc_completo.features)[6:] for p in m.parameters())
        p_out3 = sum(p.numel() for p in enc_completo.outnorm3.parameters()) if hasattr(enc_completo, 'outnorm3') else 0
        p_norm = sum(p.numel() for p in enc_completo.norm.parameters()) if hasattr(enc_completo, 'norm') else 0
        return p_f + p_out3 + p_norm
    if modelo == 'mambaout_tiny':
        p_down = sum(p.numel() for m in list(enc_completo.downsample_layers)[3:] for p in m.parameters())
        p_stg = sum(p.numel() for m in list(enc_completo.stages)[3:] for p in m.parameters())
        p_norm = sum(p.numel() for p in enc_completo.norm.parameters())
        return p_down + p_stg + p_norm
    raise ValueError(modelo)


def test_restricoes_e_identidade_truncamento():
    import torch
    from protovm.avaliar import exigir_kernel_cuda
    from protovm.encoder import construir_alp
    from protovm.util import fixar_numerica, semear

    if not torch.cuda.is_available():
        print('PULADO test_restricoes_e_identidade_truncamento: CUDA indisponível.')
        return

    fixar_numerica()
    exigir_kernel_cuda()

    # 1. Recusas obrigatórias
    for kwargs in (
        {'modelo': 'vmamba_tiny', 'estagio': 3, 'norm': 'checkpoint', 'truncar': True},
        {'modelo': 'vmamba_tiny', 'estagio': 2, 'norm': 'sem_norm', 'treino': True, 'truncar': True},
        {'modelo': 'dinov2_s14', 'resolucao': 672, 'truncar': True},
    ):
        try:
            construir_alp(**kwargs)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'Deveria recusar {kwargs}')

    # Inicializa contexto cuBLAS/CUDA uma vez antes de medir VRAM de pesos
    _ = torch.zeros((4, 4), device='cuda') @ torch.zeros((4, 4), device='cuda')
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    semear(20261222)
    sup = torch.randn(1, 3, 672, 672, device='cuda', dtype=torch.float32)
    qry = torch.randn(1, 3, 672, 672, device='cuda', dtype=torch.float32)
    mask_fg = torch.zeros(1, 672, 672, device='cuda', dtype=torch.float32)
    mask_fg[:, 160:480, 200:500] = 1.0
    mask_bg = 1.0 - mask_fg
    par = torch.cat([sup, qry], dim=0)

    for modelo in MODELOS_HIER:
        for norm in ('sem_norm', 'ln_unitaria'):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base_full = torch.cuda.memory_allocated()
            alp_full = construir_alp(modelo, estagio=2, norm=norm, resolucao=672, grade=32, truncar=False)
            torch.cuda.synchronize()
            vram_full_mib = (torch.cuda.memory_allocated() - base_full) / (1024 ** 2)
            n_full = sum(p.numel() for p in alp_full.encoder.parameters())
            n_desc = _params_descartados_esperados(modelo, alp_full.encoder)

            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                fts_full = alp_full.get_features(par).detach().clone()
                logits_full, _ = alp_full([[sup]], [[mask_fg]], [[mask_bg]], [qry],
                                          isval=True, val_wsize=2, show_viz=False)[:2]
                logits_full = logits_full.detach().clone()

            del alp_full
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            base_trunc = torch.cuda.memory_allocated()
            alp_trunc = construir_alp(modelo, estagio=2, norm=norm, resolucao=672, grade=32, truncar=True)
            torch.cuda.synchronize()
            vram_trunc_mib = (torch.cuda.memory_allocated() - base_trunc) / (1024 ** 2)
            n_trunc = sum(p.numel() for p in alp_trunc.encoder.parameters())

            assert alp_trunc.descricao.get('truncado') is True
            assert n_desc > 0, f'Nenhum parâmetro descartado em {modelo}'
            assert n_trunc == n_full - n_desc, (modelo, n_trunc, n_full, n_desc)
            assert vram_trunc_mib < 0.70 * vram_full_mib, (
                f'VRAM de pesos não caiu como esperado em {modelo}: {vram_full_mib:.2f} -> {vram_trunc_mib:.2f} MiB'
            )

            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                fts_trunc = alp_trunc.get_features(par)
                logits_trunc, _ = alp_trunc([[sup]], [[mask_fg]], [[mask_bg]], [qry],
                                            isval=True, val_wsize=2, show_viz=False)[:2]

            diff_fts = float((fts_trunc - fts_full).abs().max().item())
            diff_logits = float((logits_trunc - logits_full).abs().max().item())
            assert diff_fts == 0.0, f'{modelo} ({norm}): get_features divergiu no truncamento: {diff_fts}'
            assert diff_logits == 0.0, f'{modelo} ({norm}): alp.forward divergiu no truncamento: {diff_logits}'

            if norm == 'sem_norm':
                print(
                    f'OK {modelo:14s}: params {n_full / 1e6:5.2f}M -> {n_trunc / 1e6:5.2f}M '
                    f'(-{100.0 * n_desc / n_full:4.1f}%) | VRAM pesos {vram_full_mib:6.2f} -> '
                    f'{vram_trunc_mib:6.2f} MiB | max_diff_fts={diff_fts:.1f} max_diff_logits={diff_logits:.1f}',
                    flush=True,
                )

            del alp_trunc, fts_full, fts_trunc, logits_full, logits_trunc
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Se o checkpoint EFT-SAM canônico do VMamba-T estiver presente, valida identidade pós-load_state_dict
    ckpt_vm = (
        Path.home()
        / 'cassio_pereira/ProtoSAM-repro/reproducao/eft_SAM_vs_SP256_1231_20261021T194500705194Z'
        / 'treino_SAM/checkpoint_4000.pt'
    )
    if ckpt_vm.exists():
        alp_a = construir_alp('vmamba_tiny', estagio=2, norm='sem_norm', resolucao=672, grade=32,
                              pesos=ckpt_vm, truncar=False)
        alp_b = construir_alp('vmamba_tiny', estagio=2, norm='sem_norm', resolucao=672, grade=32,
                              pesos=ckpt_vm, truncar=True)
        assert alp_a.descricao['pesos_sha256'] == alp_b.descricao['pesos_sha256']
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            fa = alp_a.get_features(par)
            fb = alp_b.get_features(par)
            diff_ckpt = float((fa - fb).abs().max().item())
        assert diff_ckpt == 0.0, f'Checkpoint EFT-SAM divergiu após truncamento: {diff_ckpt}'
        print(f'OK vmamba_tiny EFT-SAM p=4000: identidade exata truncar=True vs False (max_diff={diff_ckpt:.1f})')
        del alp_a, alp_b, fa, fb

    del sup, qry, mask_fg, mask_bg, par
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    test_restricoes_e_identidade_truncamento()
    print('OK: Truncamento físico de estágio 2 validado nos 4 encoders hierárquicos.')
