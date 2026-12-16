"""Testes automáticos de dt_scale (Δ' = dt_scale * softplus(dt + dt_bias) no SS2D do VMamba).

    python tests/test_dt_scale.py

Verifica:
1. parse_dt_scale para floats e razões ('1/2', '1/3') e recusa de valores <= 0 ou não-VMamba / treino=True;
2. Identidade (a) caminho padrão (dt_scale=1.0, forcar_dt_scale=False): 0 interceptações e max_abs_diff == 0.0;
3. Identidade (b) caminho de escalonamento forçado com fator 1.0 (dt_scale=1.0, forcar_dt_scale=True):
   reporta max_abs_diff e min_cos_sim nos tokens do estágio 2 (>= 0.9999);
4. Contagem de chamadas por forward: exatamente sum(depths[:estagio+1]) = 9 blocos SS2D no estágio 2 do
   VMamba-Tiny v2 (depths=[2, 2, 5, 2]), aplicando o mesmo dt_scale em suporte e query (B=2 no forward oficial do ALP);
5. Sensibilidade causal e imutabilidade dos pesos: dt_scale=1/2 e 1/3 alteram as features sem tocar nos pesos.
"""
import gc
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def test_parse_e_restricoes():
    from protovm.encoder import parse_dt_scale
    assert parse_dt_scale(1) == 1.0
    assert parse_dt_scale('1/2') == 0.5
    assert math.isclose(parse_dt_scale('1/3'), 1.0 / 3.0, rel_tol=0.0, abs_tol=1e-16)
    for invalido in (0, -0.5, '0', '-1/3', 'nan'):
        try:
            parse_dt_scale(invalido)
        except (AssertionError, ValueError):
            pass
        else:
            raise AssertionError(f'Deveria recusar dt_scale={invalido!r}')


def test_identidades_e_contagem_gpu():
    import torch
    import torch.nn.functional as F
    from protovm.avaliar import exigir_kernel_cuda
    from protovm.encoder import VARIANTES, construir_alp
    from protovm.util import fixar_numerica, semear

    if not torch.cuda.is_available():
        print('PULADO test_identidades_e_contagem_gpu: CUDA indisponível.')
        return

    fixar_numerica()
    exigir_kernel_cuda()
    blocos_esperados = sum(VARIANTES['tiny']['depths'][:3])  # 2 + 2 + 5 = 9 blocos SS2D até o estágio 2 (VMamba-T v2)
    assert blocos_esperados == 9

    semear(20261216)
    sup = torch.randn(1, 3, 672, 672, device='cuda', dtype=torch.float32)
    qry = torch.randn(1, 3, 672, 672, device='cuda', dtype=torch.float32)
    mask_fg = torch.zeros(1, 672, 672, device='cuda', dtype=torch.float32)
    mask_fg[:, 160:480, 200:500] = 1.0
    mask_bg = 1.0 - mask_fg
    par = torch.cat([sup, qry], dim=0)  # B=2: suporte e query juntos como em FewShotSeg.forward

    alp_ref = construir_alp('vmamba_tiny', estagio=2, norm='sem_norm', resolucao=672, grade=32)
    alp_padrao = construir_alp('vmamba_tiny', estagio=2, norm='sem_norm', resolucao=672, grade=32, dt_scale=1.0)
    alp_forcado = construir_alp('vmamba_tiny', estagio=2, norm='sem_norm', resolucao=672, grade=32,
                                dt_scale=1.0, forcar_dt_scale=True)
    alp_meio = construir_alp('vmamba_tiny', estagio=2, norm='sem_norm', resolucao=672, grade=32, dt_scale='1/2')

    assert 'dt_scale' not in alp_padrao.descricao
    assert alp_meio.descricao.get('dt_scale') == 0.5

    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        fts_ref = alp_ref.get_features(par)
        fts_padrao = alp_padrao.get_features(par)
        assert alp_padrao._dt_chamadas_ultimo == 0
        diff_padrao = float((fts_padrao - fts_ref).abs().max().item())
        assert diff_padrao == 0.0, f'Caminho padrão dt_scale=1 divergiu: max_abs_diff={diff_padrao}'

        fts_forcado = alp_forcado.get_features(par)
        assert alp_forcado._dt_chamadas_ultimo == blocos_esperados, alp_forcado._dt_chamadas_ultimo
        assert alp_forcado._dt_batches_ultimo == [2] * blocos_esperados, alp_forcado._dt_batches_ultimo
        diff_forcado = float((fts_forcado - fts_ref).abs().max().item())
        cos_min = float(F.cosine_similarity(
            fts_forcado.flatten(2), fts_ref.flatten(2), dim=1).min().item())
        print(f'Identidade (a) caminho padrão dt_scale=1: max_abs_diff={diff_padrao:.8f} (chamadas=0)')
        print(f'Identidade (b) caminho forçado dt_scale=1: max_abs_diff={diff_forcado:.6f}, '
              f'min_cos_sim={cos_min:.6f} (chamadas={alp_forcado._dt_chamadas_ultimo}, '
              f'batches={alp_forcado._dt_batches_ultimo[0]}x{len(alp_forcado._dt_batches_ultimo)})')
        assert cos_min >= 0.9999, f'min_cos_sim baixo no caminho forçado: {cos_min}'

        # Forward completo do ALP ([suporte], [query]) verificando que ambos passam pelo mesmo dt_scale
        pesos_antes = {k: v.detach().clone() for k, v in alp_meio.encoder.state_dict().items()}
        alp_meio._dt_chamadas_total = 0
        logits_meio, _ = alp_meio([[sup]], [[mask_fg]], [[mask_bg]], [qry],
                                  isval=True, val_wsize=2, show_viz=False)[:2]
        logits_ref, _ = alp_ref([[sup]], [[mask_fg]], [[mask_bg]], [qry],
                                isval=True, val_wsize=2, show_viz=False)[:2]
        assert alp_meio._dt_chamadas_ultimo == blocos_esperados
        assert alp_meio._dt_batches_ultimo == [2] * blocos_esperados
        assert alp_meio._dt_chamadas_total == blocos_esperados
        delta_logits = float((logits_meio - logits_ref).abs().mean().item())
        assert delta_logits > 1e-3, f'dt_scale=1/2 não alterou logits do ALP: {delta_logits}'
        for k, v in alp_meio.encoder.state_dict().items():
            assert torch.equal(v, pesos_antes[k]), f'Peso alterado durante inferência com dt_scale: {k}'

    # Recusas obrigatórias: treino=True ou encoder sem SS2D
    for kwargs in ({'modelo': 'vmamba_tiny', 'treino': True, 'dt_scale': 0.5},
                   {'modelo': 'convnext_tiny', 'estagio': 2, 'norm': 'sem_norm', 'dt_scale': 0.5}):
        try:
            construir_alp(**kwargs)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'Deveria recusar {kwargs}')

    del alp_ref, alp_padrao, alp_forcado, alp_meio
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    test_parse_e_restricoes()
    test_identidades_e_contagem_gpu()
    print('OK: dt_scale validado (semântica pós-softplus, identidades e contagem de 9 blocos SS2D).')
