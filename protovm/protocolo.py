"""Acesso ao protocolo congelado (protocolo/polipos_v1.json) e às travas que o protegem.

Todos os caminhos são resolvidos a partir de data/PolypDataset, sem /workspace.
Este módulo não importa torch: as travas podem ser testadas em qualquer máquina.
"""
from functools import lru_cache
from pathlib import Path
import os

from protovm import RAIZ
from protovm.util import ler_json

ARQUIVO = RAIZ / 'protocolo' / 'polipos_v2.json'


@lru_cache(maxsize=1)
def carregar():
    return ler_json(ARQUIVO)


def raiz_dados():
    """data/PolypDataset do repositório; PROTOVM_DADOS sobrescreve (ex.: verificação local)."""
    return Path(os.environ.get('PROTOVM_DADOS', RAIZ / carregar()['raiz_dados']))


def imagem_treino(nome):
    return raiz_dados() / carregar()['pasta_treino']['imagens'] / nome


def mascara_treino(nome):
    return raiz_dados() / carregar()['pasta_treino']['mascaras'] / nome


def pool_eft():
    return list(carregar()['pool_eft']['nomes'])


def pasta_conjunto(conjunto):
    """(imagens_rel, mascaras_rel) relativas a raiz_dados() para V ou qualquer conjunto de teste."""
    p = carregar()['pastas_conjuntos'][conjunto]
    return p['imagens'], p['mascaras']


def nomes(conjunto):
    """'V' (145) ou qualquer um dos 4 testes travados ('T', 'T_clinicdb', 'T_colondb', 'T_etis')."""
    return list(carregar()['conjuntos'][conjunto]['nomes'])


def suporte(id_suporte='S00'):
    """Nome da imagem de suporte ('K1'/'S00'..'S19' do Kvasir ou 'C00'..'C19' do CVC-ClinicDB)."""
    if id_suporte == 'K1':
        id_suporte = 'S00'
    cfg = carregar()
    if id_suporte in cfg['suportes']['ids']:
        return cfg['suportes']['ids'][id_suporte]
    return cfg['suportes_clinicdb']['ids'][id_suporte]


def ids_suportes(grupo='S'):
    """'S' -> S00..S19 (padrão Kvasir); 'C' -> C00..C19 (CVC-ClinicDB)."""
    cfg = carregar()
    if grupo == 'C':
        return sorted(cfg['suportes_clinicdb']['ids'])
    if grupo == 'S':
        return sorted(cfg['suportes']['ids'])
    raise ValueError(f'Grupo de suportes desconhecido: {grupo}')


# ---------------------------------------------------------------------------------------------
# Travas: regras do protocolo conferidas pelo código, não pela memória de quem roda.

FINAIS = RAIZ / 'protocolo' / 'finais.yaml'
REFERENCIAS = RAIZ / 'protocolo' / 'referencias_v1.json'
TRAVADOS = ('T', 'T_clinicdb', 'T_colondb', 'T_etis')  # conjuntos travados até finais.yaml
CONJUNTOS = ('V', *TRAVADOS)
CAMPOS_FINAL = ('modelo', 'estagio', 'norm', 'resolucao', 'grade', 'cca', 'pesos_sha256')


class Trava(RuntimeError):
    """Uma regra do protocolo impede a execução."""


def referencias():
    """Valores de referência: estatísticas da entrada e avaliações curtas (tests/test_referencias.py)."""
    return ler_json(REFERENCIAS)


def finais():
    """Configurações autorizadas a rodar nos conjuntos travados, por nome (protocolo/finais.yaml)."""
    import yaml
    itens = yaml.safe_load(FINAIS.read_text(encoding='utf-8')) or []
    return {item['nome']: item for item in itens}


def item_final(final, git, itens=None):
    """Item de finais.yaml que autoriza uma avaliação em conjunto travado.

    git vem de util.git_commit(): o teste só roda com código, protocolo e configs commitados,
    de modo que a data do commit prove que a escolha veio antes do resultado.
    """
    if git['codigo_alterado'] or not git['commit']:
        raise Trava('Há alterações sem commit em código, protocolo ou configs. '
                    'O conjunto de teste só roda com tudo commitado.')
    if not final:
        raise Trava('O conjunto de teste exige --final NOME, um item de protocolo/finais.yaml.')
    itens = finais() if itens is None else itens
    if final not in itens:
        raise Trava(f"'{final}' não está em protocolo/finais.yaml. "
                    f"Itens: {', '.join(sorted(itens)) or 'nenhum'}.")
    return itens[final]


def conferir_final(item, descricao):
    """A configuração avaliada tem de ser exatamente a escrita em finais.yaml.

    descricao é alp.descricao mais 'cca' (a opção do SAM usada). Campo ausente no item vale None:
    passa onde a avaliação também tem None (estágio e norma do DINOv2, hash de modelo pré-treinado)
    e é recusado nos demais.
    """
    diferencas = [f'{c}: finais.yaml tem {item.get(c)!r}, a avaliação tem {descricao.get(c)!r}'
                  for c in CAMPOS_FINAL if item.get(c) != descricao.get(c)]
    if diferencas:
        raise Trava(f"A configuração difere do item '{item['nome']}' de finais.yaml:\n  "
                    + '\n  '.join(diferencas))


FINAIS_ABDOME = RAIZ / 'protocolo' / 'finais_abdome.yaml'
CAMPOS_FINAL_ABDOME = (
    'modalidade', 'modelo', 'entrada', 'estagio', 'norm', 'resolucao',
    'grade', 'cca', 'mascara', 'protocolo', 'pos_can', 'dt_scale', 'pesos_sha256',
)
SPLITS_ABDOME = {
    'MR': {'ajuste': list(range(10, 20)), 'validacao': list(range(5, 10)), 'suportes': list(range(5, 10)),
           'teste': list(range(0, 5)), 'suportes_teste': list(range(0, 5))},
    'CT': {'ajuste': list(range(15, 30)), 'validacao': list(range(7, 15)), 'suportes': list(range(7, 12)),
           'teste': list(range(0, 7)), 'suportes_teste': list(range(2, 7))},
}


def _parse_razao_positiva(valor):
    import math
    if isinstance(valor, (int, float)):
        v = float(valor)
    else:
        s = str(valor).strip()
        num, den = s.split('/', 1) if '/' in s else (s, '1')
        v = float(num) / float(den)
    assert math.isfinite(v) and v > 0, f'dt_scale inválido: {valor!r}'
    return v


def finais_abdome():
    """Configurações autorizadas a rodar no conjunto de teste abdominal (protocolo/finais_abdome.yaml)."""
    import yaml
    itens = yaml.safe_load(FINAIS_ABDOME.read_text(encoding='utf-8')) or []
    return {item['nome']: item for item in itens}


def item_final_abdome(final, git, itens=None):
    """Exige código/protocolo limpos e item pré-registrado em protocolo/finais_abdome.yaml para o teste abdominal."""
    if git['codigo_alterado'] or not git['commit']:
        raise Trava('Há alterações sem commit em código, protocolo ou configs. '
                    'O conjunto de teste abdominal só roda com tudo commitado.')
    if not final:
        raise Trava('O conjunto de teste abdominal exige --final NOME, um item de protocolo/finais_abdome.yaml.')
    itens = finais_abdome() if itens is None else itens
    if final not in itens:
        raise Trava(f"'{final}' não está em protocolo/finais_abdome.yaml. "
                    f"Itens: {', '.join(sorted(itens)) or 'nenhum'}.")
    return itens[final]


def conferir_final_abdome(item, descricao):
    """Garante que todos os 13 campos da avaliação batem exatamente com protocolo/finais_abdome.yaml."""
    diferencas = []
    for c in CAMPOS_FINAL_ABDOME:
        vi, vd = item.get(c), descricao.get(c)
        if c == 'dt_scale':
            ok = abs(_parse_razao_positiva(1.0 if vi is None else vi)
                     - _parse_razao_positiva(1.0 if vd is None else vd)) <= 1e-9
        elif c == 'pos_can':
            ok = abs(float(vi or 0.0) - float(vd or 0.0)) <= 1e-9
        else:
            ok = (vi == vd)
        if not ok:
            diferencas.append(f'{c}: finais_abdome.yaml tem {vi!r}, a avaliação tem {vd!r}')
    if diferencas:
        raise Trava(f"A configuração abdominal difere do item '{item['nome']}' de finais_abdome.yaml:\n  "
                    + '\n  '.join(diferencas))


def diferencas_da_entrada(obtido, esperado=None):
    """Compara as estatísticas da imagem do suporte K1, como ela chega ao encoder, com as registradas.

    Devolve a lista de divergências (vazia se estiver tudo certo). Um pré-processamento alterado,
    como o estouro de uint8 que inverteu as imagens em mar/2026, desloca a média em décimos.
    """
    esperado = referencias()['entrada_k1'] if esperado is None else esperado
    saida = []
    for campo, tol in (('media', 'tolerancia'), ('desvio', 'tolerancia'), ('fracao_zeros', 'tolerancia'),
                       ('minimo', 'tolerancia_extremos'), ('maximo', 'tolerancia_extremos')):
        if abs(obtido[campo] - esperado[campo]) > esperado[tol]:
            saida.append(f'{campo}: esperado {esperado[campo]:.6f}, obtido {obtido[campo]:.6f}')
    for canal, (o, e) in enumerate(zip(obtido['media_por_canal'], esperado['media_por_canal'])):
        if abs(o - e) > esperado['tolerancia']:
            saida.append(f'média do canal {canal}: esperado {e:.6f}, obtido {o:.6f}')
    return saida
