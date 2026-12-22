"""Construção do ALP (FewShotSeg oficial) com VMamba, DINOv2 ou controles hierárquicos (H1).

Uma única função substitui as sete cópias de eft_modelo.py e os construtores
de validação do ProtoSAM-repro. forward e alignLoss continuam os oficiais;
só get_encoder, get_cls e get_features são adaptados.

Modelos suportados:
    vmamba_tiny, vmamba_small, vmamba_base
    dinov2_s14, dinov2_b14, dinov2_l14
    convnext_tiny, swin_t, mambaout_tiny   (controles hierárquicos ImageNet-1k da H1 / Exp. 7 e 8)

Resolução, estágio, normalização, grade e truncamento são parâmetros:
    resolucao  lado da imagem que entra no encoder (256, 512, 672, ...)
    estagio    2 (penúltimo) ou 3 (último) nos encoders hierárquicos
    norm       'checkpoint'  -> normalização final aprendida do classificador (só estágio 3)
               'sem_norm'    -> saída crua dos blocos
               'ln_unitaria' -> LayerNorm sem parâmetros (escala 1, viés 0)
    grade      lado do mapa de features entregue ao ALP (None = nativo no DINOv2; 32 nos hierárquicos)
    truncar    True remove fisicamente camadas posteriores ao estágio 2 antes de ir para a GPU (só eval)
    estagio=12 estágios 1 e 2 juntos no VMamba (Exp. 12d)
    pos_can    > 0 concatena 4 canais de posição pos_can * [cos(pi x), sin(pi x), cos(pi y), sin(pi y)] aos
               tokens normalizados (L2); x e y em [-1, 1] relativos à caixa em alp._caixas. O padrão 0 não muda nada.
    dt_scale   fator multiplicativo em tempo de inferência sobre o passo de discretização pós-softplus do SS2D:
               Δ' = dt_scale · softplus(dt + dt_bias). Padrão 1.0 mantém o caminho original intocado.
"""
import contextlib
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from protovm import RAIZ
from protovm.util import semear, sha256

VARIANTES = {
    'tiny': {'depths': [2, 2, 5, 2], 'dims': 96, 'drop_path_rate': 0.2},
    'small': {'depths': [2, 2, 15, 2], 'dims': 96, 'drop_path_rate': 0.3},
    'base': {'depths': [2, 2, 15, 2], 'dims': 128, 'drop_path_rate': 0.6},
}
HIERARQUICOS = {
    'convnext_tiny': {'dims': (96, 192, 384, 768), 'eps': 1e-6, 'pesos': 'convnext_tiny-983f1562.pth'},
    'swin_t': {'dims': (96, 192, 384, 768), 'eps': 1e-5, 'pesos': 'swin_t-704ceda3.pth'},
    'mambaout_tiny': {'dims': (96, 192, 384, 576), 'eps': 1e-6, 'pesos': 'mambaout_tiny.pth'},
}
NORMS = ('checkpoint', 'sem_norm', 'ln_unitaria')
PESOS = RAIZ / 'pretrained_model'


def _vmamba_pretreinado(variante):
    from models.vmamba import Backbone_VSSM
    cfg = VARIANTES[variante]
    encoder = Backbone_VSSM(
        out_indices=(3,), pretrained=None, patch_size=4, in_chans=3, num_classes=1000,
        depths=cfg['depths'], dims=cfg['dims'],
        ssm_d_state=1, ssm_ratio=2.0, ssm_dt_rank='auto', ssm_act_layer='silu',
        ssm_conv=3, ssm_conv_bias=False, ssm_drop_rate=0.0, ssm_init='v0',
        forward_type='v05_noz', mlp_ratio=4.0, mlp_act_layer='gelu', mlp_drop_rate=0.0,
        drop_path_rate=cfg['drop_path_rate'], patch_norm=True, norm_layer='ln2d',
        downsample_version='v3', patchembed_version='v2', use_checkpoint=False, posembed=False,
    )
    checkpoint = torch.load(PESOS / f'vmamba_{variante}_v2.pth', map_location='cpu', weights_only=True)
    pesos = dict(checkpoint['model'])
    # Recupera a normalização aprendida do classificador; descarta só a cabeça.
    for sufixo in ('weight', 'bias'):
        pesos[f'outnorm3.{sufixo}'] = pesos.pop(f'classifier.norm.{sufixo}')
        pesos.pop(f'classifier.head.{sufixo}')
    encoder.load_state_dict(pesos, strict=True)
    return encoder


def _hierarquico_pretreinado(modelo):
    caminho = PESOS / HIERARQUICOS[modelo]['pesos']
    sd = torch.load(caminho, map_location='cpu', weights_only=True)
    if modelo == 'convnext_tiny':
        import torchvision.models as tvm
        enc = tvm.convnext_tiny(weights=None)
        enc.load_state_dict(sd, strict=True)
        # Mantém apenas classifier[0] (LayerNorm2d); descarta a cabeça Linear(768, 1000).
        enc.outnorm3 = enc.classifier[0]
        enc.classifier = nn.Identity()
        return enc
    if modelo == 'swin_t':
        import torchvision.models as tvm
        enc = tvm.swin_t(weights=None)
        enc.load_state_dict(sd, strict=True)
        enc.head = nn.Identity()
        return enc
    if modelo == 'mambaout_tiny':
        from protovm.mambaout import mambaout_tiny
        enc = mambaout_tiny(pretrained=False, drop_path_rate=0.2)
        enc.load_state_dict(sd, strict=True)
        enc.head = nn.Identity()
        return enc
    raise ValueError(f'Modelo hierárquico desconhecido: {modelo}')


def _truncar_estagio2(modelo, encoder):
    """Remove fisicamente blocos/camadas posteriores ao estágio 2 antes de alocar na GPU."""
    if modelo.startswith('vmamba_'):
        if hasattr(encoder.outnorm3, 'eps'):
            encoder._eps_ln = encoder.outnorm3.eps
        encoder.layers[2].downsample = nn.Identity()
        encoder.layers = nn.ModuleList(list(encoder.layers)[:3])
        encoder.outnorm3 = nn.Identity()
    elif modelo in ('convnext_tiny', 'swin_t'):
        encoder.features = nn.Sequential(*list(encoder.features)[:6])
        if hasattr(encoder, 'outnorm3'):
            encoder.outnorm3 = nn.Identity()
        if hasattr(encoder, 'norm'):
            encoder.norm = nn.Identity()
    elif modelo == 'mambaout_tiny':
        encoder.downsample_layers = nn.ModuleList(list(encoder.downsample_layers)[:3])
        encoder.stages = nn.ModuleList(list(encoder.stages)[:3])
        encoder.norm = nn.Identity()
    else:
        raise ValueError(f'Truncamento não suportado para {modelo}')


def _features_vmamba(encoder, imagens, estagio, norm):
    """Mesmo caminho de Backbone_VSSM.forward, parando no estágio pedido."""
    assert encoder.channel_first
    x = encoder.patch_embed(imagens)
    for i in range(estagio + 1):
        saida = encoder.layers[i].blocks(x)
        if i < estagio:
            x = encoder.layers[i].downsample(saida)
    if norm == 'checkpoint':
        return encoder.outnorm3(saida)
    if norm == 'ln_unitaria':
        c = saida.shape[1]
        eps = getattr(encoder, '_eps_ln', getattr(encoder.outnorm3, 'eps', 1e-6))
        return F.layer_norm(saida.permute(0, 2, 3, 1), (c,), eps=eps).permute(0, 3, 1, 2).contiguous()
    return saida


def _features_hierarquico(modelo, encoder, imagens, estagio, norm):
    """Extração unificada NCHW (B, C, H, W) nos estágios 2 ou 3 de ConvNeXt-T, Swin-T e MambaOut-Tiny."""
    eps = HIERARQUICOS[modelo]['eps']
    if modelo == 'convnext_tiny':
        x = imagens
        for i in range(2 * estagio + 2):
            x = encoder.features[i](x)
        if norm == 'checkpoint':
            return encoder.outnorm3(x)
        if norm == 'ln_unitaria':
            c = x.shape[1]
            return F.layer_norm(x.permute(0, 2, 3, 1), (c,), eps=eps).permute(0, 3, 1, 2).contiguous()
        return x
    if modelo == 'swin_t':
        x = imagens
        for i in range(2 * estagio + 2):
            x = encoder.features[i](x)  # NHWC
        if norm == 'checkpoint':
            x = encoder.norm(x)
        elif norm == 'ln_unitaria':
            x = F.layer_norm(x, (x.shape[-1],), eps=eps)
        return x.permute(0, 3, 1, 2).contiguous()
    if modelo == 'mambaout_tiny':
        x = imagens
        for i in range(estagio + 1):
            x = encoder.downsample_layers[i](x)
            x = encoder.stages[i](x)  # NHWC
        if norm == 'checkpoint':
            x = encoder.norm(x)
        elif norm == 'ln_unitaria':
            x = F.layer_norm(x, (x.shape[-1],), eps=eps)
        return x.permute(0, 3, 1, 2).contiguous()
    raise ValueError(modelo)


def _ln_l2(x, eps):
    c = x.shape[1]
    x = F.layer_norm(x.permute(0, 2, 3, 1), (c,), eps=eps).permute(0, 3, 1, 2).contiguous()
    return F.normalize(x, dim=1)


def _features_multi(encoder, imagens, peso_e1):
    """Estágios 1 e 2, normalizados separadamente, na grade do estágio 1."""
    assert encoder.channel_first
    x = encoder.patch_embed(imagens)
    x = encoder.layers[0].downsample(encoder.layers[0].blocks(x))
    f1 = encoder.layers[1].blocks(x)
    f2 = encoder.layers[2].blocks(encoder.layers[1].downsample(f1))
    eps = encoder.outnorm3.eps
    f2 = F.interpolate(_ln_l2(f2, eps), size=f1.shape[-2:], mode='bilinear', align_corners=False)
    return torch.cat([(1 - peso_e1) ** 0.5 * f2, peso_e1 ** 0.5 * _ln_l2(f1, eps)], dim=1)


def parse_dt_scale(valor):
    """Converte número ou razão textual ('1/2', '1/3') em float positivo finito."""
    if isinstance(valor, (int, float)):
        v = float(valor)
    else:
        s = str(valor).strip()
        if '/' in s:
            num, den = s.split('/', 1)
            v = float(num) / float(den)
        else:
            v = float(s)
    assert math.isfinite(v) and v > 0, f'dt_scale inválido: {valor!r}'
    return v


@contextlib.contextmanager
def _escala_dt_vmamba(dt_scale=1.0, forcar=False):
    """Reescala o passo de discretização pós-softplus dentro do operador SS2D (models.vmamba):
        Δ' = dt_scale · softplus(dt + dt_bias)
    repassando delta=Δ', delta_bias=None e delta_softplus=False para selective_scan_fn.

    Escalar a entrada antes do softplus seria outra intervenção matemática e NÃO é feito aqui.
    - Com dt_scale == 1.0 e forcar=False (padrão): não intercepta selective_scan_fn (caminho padrão intocado).
    - Com dt_scale == 1.0 e forcar=True: força a passagem pelo wrapper com multiplicador 1.0 (auditoria numérica).
    Preenche e devolve {'ativo': bool, 'chamadas': int, 'batches': list[int]}.
    """
    info = {'ativo': bool(dt_scale != 1.0 or forcar), 'chamadas': 0, 'batches': []}
    if not info['ativo']:
        yield info
        return
    import models.vmamba as vm
    original = vm.selective_scan_fn

    def escalado(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, oflex=True, backend=None):
        info['chamadas'] += 1
        info['batches'].append(int(u.shape[0]))
        d = delta.float()
        if delta_bias is not None:
            d = d + delta_bias.float().view(1, -1, 1)
        if delta_softplus:
            d = F.softplus(d)
        d = (d * float(dt_scale)).to(delta.dtype).contiguous()
        return original(u, d, A, B, C, D, None, False, oflex, backend)

    vm.selective_scan_fn = escalado
    try:
        yield info
    finally:
        vm.selective_scan_fn = original


def _canais_de_posicao(caixas, grade, peso, device):
    """(B, 4, grade, grade): peso * [cos(pi x), sin(pi x), cos(pi y), sin(pi y)], x e y relativos à caixa."""
    centros = (torch.arange(grade, device=device, dtype=torch.float32) + 0.5) / grade
    saida = []
    for x0, y0, x1, y1 in caixas:
        x = (2 * (centros - x0) / max(x1 - x0, 1e-6) - 1).clamp(-1, 1)[None, :].expand(grade, grade)
        y = (2 * (centros - y0) / max(y1 - y0, 1e-6) - 1).clamp(-1, 1)[:, None].expand(grade, grade)
        saida.append(torch.stack([torch.cos(torch.pi * x), torch.sin(torch.pi * x),
                                  torch.cos(torch.pi * y), torch.sin(torch.pi * y)], dim=0))
    return peso * torch.stack(saida, dim=0)


def construir_alp(modelo='vmamba_tiny', estagio=3, norm='checkpoint', resolucao=672,
                  grade=None, proto_grid=8, treino=False, pesos=None, semente=1234,
                  pos_can=0.0, peso_e1=None, truncar=False, dt_scale=1.0, forcar_dt_scale=False):
    """Retorna o FewShotSeg na GPU.

    pesos: caminho de um checkpoint EFT (chave 'modelo'); None usa o pré-treinado.
    treino: True liga alinhamento e modo train; False congela tudo em eval.
    truncar: True remove fisicamente camadas após o estágio 2 antes de ir para a GPU (só eval, estagio=2).
    dt_scale: fator pós-softplus Δ' = dt_scale · softplus(dt + dt_bias) no SS2D do VMamba (só eval; padrão 1.0).
    forcar_dt_scale: True força o wrapper mesmo com dt_scale == 1.0 (só para teste de identidade numérica).
    """
    from models.grid_proto_fewshot import FewShotSeg, MultiProtoAsConv
    assert torch.cuda.is_available(), 'CUDA indisponível.'
    dt_scale = parse_dt_scale(dt_scale)
    semear(semente)

    if modelo.startswith('dinov2'):
        assert modelo in DINOV2, f'Modelo desconhecido: {modelo}'
        assert peso_e1 is None, 'peso_e1 só existe para o VMamba.'
        assert not truncar, 'truncar só existe para encoders hierárquicos.'
        assert dt_scale == 1.0 and not forcar_dt_scale, 'dt_scale só existe para o VMamba.'
        return _construir_dinov2(modelo, resolucao, grade=grade, treino=treino, pesos=pesos, pos_can=pos_can)

    grade = 32 if grade is None else grade
    eh_vmamba = modelo.startswith('vmamba_')
    eh_hier = modelo in HIERARQUICOS
    assert eh_vmamba or eh_hier, f'Modelo desconhecido: {modelo}'
    assert norm in NORMS
    assert not (norm == 'checkpoint' and estagio != 3), "norm 'checkpoint' só existe no estágio 3"
    assert not (truncar and (treino or estagio != 2)), 'truncar=True exige treino=False e estagio=2.'
    assert eh_vmamba or (dt_scale == 1.0 and not forcar_dt_scale), 'dt_scale só existe para o VMamba.'
    assert not ((dt_scale != 1.0 or forcar_dt_scale) and treino), 'dt_scale é intervenção exclusiva de inferência (treino=False).'

    if eh_vmamba:
        variante = modelo.removeprefix('vmamba_')
        assert variante in VARIANTES, f'Modelo desconhecido: {modelo}'
        assert estagio in (2, 3, 12)
        multi = estagio == 12
        assert multi == (peso_e1 is not None), 'peso_e1 acompanha o estágio 12 (e só ele).'
        dims = VARIANTES[variante]['dims']
        if multi:
            assert norm == 'ln_unitaria' and 0 < peso_e1 < 1 and not treino
            lado, canais_enc = resolucao // 8, dims * 2 + dims * 4
            assert lado * 8 == resolucao
        else:
            lado = resolucao // (4 * 2 ** estagio)
            assert lado * 4 * 2 ** estagio == resolucao, f'Resolução {resolucao} não divisível no estágio {estagio}'
            canais_enc = dims * 2 ** estagio
        encoder = _vmamba_pretreinado(variante)
    else:
        assert estagio in (2, 3) and peso_e1 is None
        multi = False
        lado = resolucao // (4 * 2 ** estagio)
        assert lado * 4 * 2 ** estagio == resolucao, f'Resolução {resolucao} não divisível no estágio {estagio}'
        canais_enc = HIERARQUICOS[modelo]['dims'][estagio]
        encoder = _hierarquico_pretreinado(modelo)

    canais = canais_enc + (4 if pos_can else 0)

    class ALPHierarquico(FewShotSeg):
        def get_encoder(self):
            self.encoder = encoder
            self.config['feature_hw'] = [grade, grade]

        def get_cls(self):
            self.cls_unit = MultiProtoAsConv(proto_grid=[proto_grid, proto_grid],
                                             feature_hw=[grade, grade], embed_dim=canais)

        def get_features(self, imgs_concat):
            imagens = F.interpolate(imgs_concat, size=(resolucao, resolucao),
                                    mode='bilinear', align_corners=False)
            if eh_vmamba:
                with _escala_dt_vmamba(dt_scale, forcar=forcar_dt_scale) as info_dt:
                    fts = _features_multi(self.encoder, imagens, peso_e1) if multi else _features_vmamba(
                        self.encoder, imagens, estagio, norm)
                self._dt_chamadas_ultimo = info_dt['chamadas']
                self._dt_batches_ultimo = info_dt['batches']
                self._dt_chamadas_total = getattr(self, '_dt_chamadas_total', 0) + info_dt['chamadas']
            else:
                fts = _features_hierarquico(modelo, self.encoder, imagens, estagio, norm)
            assert tuple(fts.shape[1:]) == (canais_enc, lado, lado), fts.shape
            if fts.shape[-2:] != (grade, grade):
                fts = F.interpolate(fts, size=(grade, grade), mode='bilinear', align_corners=False)
            if not pos_can:
                return fts
            caixas = getattr(self, '_caixas', None)
            assert caixas is not None and len(caixas) == fts.shape[0], 'pos_can exige alp._caixas, uma por imagem.'
            return torch.cat([F.normalize(fts, dim=1), _canais_de_posicao(caixas, grade, pos_can, fts.device)], dim=1)

    cfg = {'which_model': modelo, 'cls_name': 'grid_proto', 'proto_grid_size': proto_grid,
           'feature_hw': [grade, grade], 'lora': 0, 'align': treino, 'debug': False}
    alp = ALPHierarquico(image_size=resolucao, pretrained_path=None, cfg=cfg)
    assert type(alp).forward is FewShotSeg.forward and type(alp).alignLoss is FewShotSeg.alignLoss
    alp.descricao = {'modelo': modelo, 'estagio': estagio, 'norm': norm, 'resolucao': resolucao,
                     'grade': grade, 'lado_features': lado, 'canais': canais, 'pesos_sha256': None}
    if pos_can:
        alp.descricao['pos_can'] = pos_can
    if multi:
        alp.descricao['peso_e1'] = peso_e1
    if truncar:
        alp.descricao['truncado'] = True
    if dt_scale != 1.0:
        alp.descricao['dt_scale'] = dt_scale

    if pesos is not None:
        salvo = torch.load(pesos, map_location='cpu', weights_only=True)
        alp.load_state_dict(salvo['modelo'], strict=True)
        alp.descricao['passo_eft'] = int(salvo['passo'])
        # Identifica o arquivo avaliado: o nome da pasta sozinho não distingue dois checkpoints.
        alp.descricao['pesos_arquivo'] = str(Path(pesos).resolve())
        alp.descricao['pesos_sha256'] = sha256(pesos)
        del salvo

    if truncar:
        _truncar_estagio2(modelo, alp.encoder)

    alp = alp.to('cuda', dtype=torch.float32)

    if treino:
        alp.train().requires_grad_(True)
        if estagio < 3:
            if eh_vmamba:
                alp.encoder.layers[estagio].downsample.requires_grad_(False)
                for i in range(estagio + 1, 4):
                    alp.encoder.layers[i].requires_grad_(False)
                alp.encoder.outnorm3.requires_grad_(False)
            elif modelo in ('convnext_tiny', 'swin_t'):
                for i in range(2 * estagio + 2, len(alp.encoder.features)):
                    alp.encoder.features[i].requires_grad_(False)
                if hasattr(alp.encoder, 'outnorm3'):
                    alp.encoder.outnorm3.requires_grad_(False)
                if hasattr(alp.encoder, 'norm'):
                    alp.encoder.norm.requires_grad_(False)
            elif modelo == 'mambaout_tiny':
                for i in range(estagio + 1, 4):
                    alp.encoder.downsample_layers[i].requires_grad_(False)
                    alp.encoder.stages[i].requires_grad_(False)
                alp.encoder.norm.requires_grad_(False)
    else:
        alp.eval().requires_grad_(False)
    return alp


# modelo: (entrada no hub do DINOv2, arquivo de pesos em pretrained_model/hub/checkpoints, canais)
DINOV2 = {
    'dinov2_s14': ('dinov2_vits14', 'dinov2_vits14_pretrain.pth', 384),
    'dinov2_b14': ('dinov2_vitb14', 'dinov2_vitb14_pretrain.pth', 768),
    'dinov2_l14': ('dinov2_vitl14', 'dinov2_vitl14_pretrain.pth', 1024),
}


def _construir_dinov2(modelo, resolucao, grade=None, treino=False, pesos=None, pos_can=0.0):
    import models.grid_proto_fewshot as oficial
    entrada, arquivo, canais = DINOV2[modelo]
    assert not (pos_can and treino), 'pos_can no DINOv2 é só para avaliação (controle do Exp. 12d).'
    repo_hub = PESOS / 'hub' / 'facebookresearch_dinov2_main'
    pre_treinado = PESOS / 'hub' / 'checkpoints' / arquivo
    lado_nativo = max(resolucao // 14, oficial.DEFAULT_FEATURE_SIZE)
    grade_efetiva = lado_nativo if grade is None else int(grade)

    class ALPDinoLocal(oficial.FewShotSeg):
        """Só troca o download pelo carregamento local e permite grade opcional no ALP (Exp. 6)."""
        def get_encoder(self):
            self.encoder = torch.hub.load(str(repo_hub), entrada, source='local', pretrained=False)
            self.encoder.load_state_dict(torch.load(pre_treinado, map_location='cpu', weights_only=True), strict=True)
            self.config['feature_hw'] = [grade_efetiva, grade_efetiva]

        def get_cls(self):
            if modelo == 'dinov2_s14' or pos_can or grade_efetiva != lado_nativo:
                # O oficial só conhece a dimensão do B (768) e do L (1024), e usa feature_hw nativo.
                self.cls_unit = oficial.MultiProtoAsConv(proto_grid=[8, 8], feature_hw=[grade_efetiva, grade_efetiva],
                                                         embed_dim=canais + (4 if pos_can else 0))
            else:
                super().get_cls()

        def get_features(self, imgs_concat):
            fts = super().get_features(imgs_concat)
            if fts.shape[-2:] != (grade_efetiva, grade_efetiva):
                fts = F.interpolate(fts, size=(grade_efetiva, grade_efetiva), mode='bilinear', align_corners=False)
            if not pos_can:
                return fts
            caixas = getattr(self, '_caixas', None)
            assert caixas is not None and len(caixas) == fts.shape[0], 'pos_can exige alp._caixas, uma por imagem.'
            return torch.cat([F.normalize(fts, dim=1),
                              _canais_de_posicao(caixas, grade_efetiva, pos_can, fts.device)], dim=1)

    cfg = {'which_model': modelo, 'cls_name': 'grid_proto', 'proto_grid_size': 8, 'lora': 0,
           'align': treino, 'debug': False, 'use_coco_init': False, 'use_pos_enc': False,
           'use_slice_adapter': False, 'adapter_layers': 3, 'dinov2_loss': False}
    alp = ALPDinoLocal(image_size=resolucao, pretrained_path=None, cfg=cfg)
    assert getattr(alp.encoder, 'embed_dim', canais) == canais, (modelo, alp.encoder.embed_dim)
    alp.descricao = {'modelo': modelo, 'resolucao': resolucao,
                     'grade': grade_efetiva, 'estagio': None, 'norm': None, 'pesos_sha256': None}
    if grade_efetiva != lado_nativo:
        alp.descricao['lado_features'] = lado_nativo
    if pos_can:
        alp.descricao['pos_can'] = pos_can
    if pesos is not None:  # checkpoint de um ajuste auto-supervisionado (scripts/treinar_regioes.py)
        salvo = torch.load(pesos, map_location='cpu', weights_only=True)
        alp.load_state_dict(salvo['modelo'], strict=True)
        alp.descricao['passo_eft'] = int(salvo['passo'])
        alp.descricao['pesos_arquivo'] = str(Path(pesos).resolve())
        alp.descricao['pesos_sha256'] = sha256(pesos)
        del salvo
    alp = alp.to('cuda', dtype=torch.float32)
    return alp.train().requires_grad_(True) if treino else alp.eval().requires_grad_(False)
