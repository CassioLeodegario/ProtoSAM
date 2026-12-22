"""Abdome (Exp. 12): regiões do SAM, ajuste auto-supervisionado e avaliação nos rins, em RM e CT.

    python scripts/abdome.py regioes MR                       # gera as regiões do SAM das fatias de ajuste
    python scripts/abdome.py treinar configs/abdome/mr_sam.yaml
    python scripts/abdome.py avaliar --modalidade MR --modelo vmamba_tiny --estagio 2 --norm sem_norm
    python scripts/abdome.py avaliar --treino runs/<pasta> --passos 500 1000 --estagio 2 --norm sem_norm
    python scripts/abdome.py resumo

Cada (modelo, suporte) vira uma linha em resultados/abdome.csv. Ver protovm/abdome.py para o protocolo.
"""
import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protovm import RAIZ, abdome, config  # noqa: E402

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest='comando', required=True)
r = sub.add_parser('regioes')
r.add_argument('modalidade', choices=list(abdome.MODALIDADES))
t = sub.add_parser('treinar')
t.add_argument('config')
t.add_argument('--run', default=None)
t.add_argument('--max-passos', type=int, default=None)
a = sub.add_parser('avaliar')
a.add_argument('--modalidade', choices=list(abdome.MODALIDADES), default=None)
a.add_argument('--modelo', default=None)
a.add_argument('--treino', default=None, help='pasta runs/<...> de um ajuste abdominal')
a.add_argument('--passos', type=int, nargs='*', default=[])
a.add_argument('--estagio', type=int, default=None)
a.add_argument('--norm', default=None)
a.add_argument('--entrada', choices=abdome.ENTRADAS, default=None)
a.add_argument('--resolucao', type=int, default=abdome.LADO, help='lado da fatia no encoder (padrão 672)')
a.add_argument('--grade', type=int, default=None, help='grade de features do VMamba entregue ao ALP (padrão 32)')
a.add_argument('--pos-can', type=float, default=0.0, help='peso dos 4 canais de posição relativos ao corpo')
a.add_argument('--dt-scale', default='1.0',
               help="fator pós-softplus Δ' = dt_scale * softplus(dt + dt_bias) no SS2D do VMamba (ex.: 1/2, 1/3)")
a.add_argument('--peso-e1', type=float, default=None, help='peso do estágio 1 com --estagio 12')
a.add_argument('--cca', action='store_true')
a.add_argument('--mascara', choices=abdome.MASCARAS, default='indice0')
a.add_argument('--protocolo', choices=abdome.PROTOCOLOS, default='e12',
               help="'oficial' liga a CCA, usa 3 fatias de suporte e mede todas as fatias com o rim")
a.add_argument('--sem-cache', action='store_true', help='recodifica o suporte a cada query (como antes do cache)')
a.add_argument('--fatias-max', type=int, default=8)
a.add_argument('--suportes', type=int, nargs='*', default=None, help='ensaio: só estes pacientes-suporte')
a.add_argument('--limite', type=int, default=None, help='ensaio: N fatias por paciente; fora do registro')
a.add_argument('--sem-registro', action='store_true', help='ensaio: não grava em resultados/abdome.csv')
a.add_argument('--conjunto', choices=abdome.CONJUNTOS, default='validacao',
               help="conjunto abdominal: 'validacao' (padrão) ou 'teste' (exige --final em protocolo/finais_abdome.yaml)")
a.add_argument('--final', default=None, help='item de protocolo/finais_abdome.yaml; obrigatório com --conjunto teste')
a.add_argument('--obs', default='')
sub.add_parser('resumo')
args = p.parse_args()

if args.comando == 'regioes':
    abdome.gerar_regioes_sam(args.modalidade)
elif args.comando == 'treinar':
    abdome.treinar(config.carregar(args.config), pasta=args.run, max_passos=args.max_passos)
elif args.comando == 'resumo':
    print('\n'.join(abdome.resumo()))
else:
    from protovm import protocolo as proto_polipos
    from protovm.avaliar import construir_protosam, exigir_kernel_cuda
    from protovm.encoder import construir_alp, parse_dt_scale
    from protovm.util import git_commit, ler_json
    try:
        if args.conjunto in abdome.TRAVADOS:
            abdome.item_final_abdome(args.final, git_commit())  # recusa antes de alocar GPU
    except proto_polipos.Trava as erro:
        sys.exit(f'TRAVA: {erro}')
    if args.treino:
        treino = (RAIZ / args.treino).resolve()
        cfg = ler_json(treino / 'config.json')
        assert args.passos, 'Informe --passos com o treino.'
        mod, modelo = cfg['modalidade'], cfg['modelo']
        entrada = args.entrada or cfg['entrada']
        alvos = [(treino / f'checkpoint_{n:04d}.pt', n) for n in args.passos]
        base = {'pesos': f'eft:{treino.name}', 'pseudo': cfg['tipo'], 'aug': cfg['aug'], 'lr': cfg['lr'],
                'excluir': int(cfg['excluir'])}
        padrao = (cfg.get('estagio') or 3, cfg.get('norm') or 'checkpoint')
    else:
        assert args.modalidade and args.modelo, 'Informe --modalidade e --modelo, ou --treino.'
        mod, modelo = args.modalidade, args.modelo
        entrada = args.entrada or abdome.MODALIDADES[mod]['entrada']
        alvos, base, padrao = [(None, '')], {'pesos': 'pre_treinado'}, (3, 'checkpoint')
    if args.conjunto in abdome.TRAVADOS and len(alvos) != 1:
        sys.exit('TRAVA: O conjunto de teste abdominal avalia exatamente um checkpoint por item --final.')
    if modelo.startswith('vmamba'):
        exigir_kernel_cuda()
    estagio, norm = args.estagio or padrao[0], args.norm or padrao[1]
    args.cca = args.cca or args.protocolo == 'oficial'
    sam = None
    for caminho, passo in alvos:
        dt_scale = parse_dt_scale(args.dt_scale)
        extras = {'pos_can': args.pos_can} if args.pos_can else {}
        if dt_scale != 1.0:
            extras['dt_scale'] = dt_scale
        if args.grade is not None:
            extras['grade'] = args.grade
        if modelo.startswith('vmamba'):
            extras['peso_e1'] = args.peso_e1
        alp = construir_alp(modelo, estagio, norm, args.resolucao, pesos=caminho, **extras)
        if sam is None:
            sam = construir_protosam(alp, cca=args.cca)
            if args.mascara == 'maior_score':
                abdome.usar_maior_score(sam[1])
        else:
            sam[0].model = alp
        try:
            abdome.avaliar(alp, sam, mod, entrada, dict(base, passo=passo, obs=args.obs), fatias_max=args.fatias_max,
                           suportes=args.suportes, registrar=not args.sem_registro, protocolo=args.protocolo,
                           cache_suporte=not args.sem_cache, limite=args.limite, conjunto=args.conjunto, final=args.final,
                           rotulo=f"{modelo}_{passo or 'pre'}_e{estagio}{'_cca' if args.cca else ''}"
                                  f"{'_' + abdome.variante_de(alp.descricao) if abdome.variante_de(alp.descricao) else ''}"
                                  f"{'_' + entrada if entrada != abdome.MODALIDADES[mod]['entrada'] else ''}"
                                  f"{'_score' if args.mascara == 'maior_score' else ''}"
                                  f"{'_oficial' if args.protocolo == 'oficial' else ''}")
        except proto_polipos.Trava as erro:
            sys.exit(f'TRAVA: {erro}')
        del alp
        gc.collect()
        torch.cuda.empty_cache()
