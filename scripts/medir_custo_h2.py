"""Exp. 13 (STEP 05) — Medição unificada de custo computacional (H2) em 3 camadas e diagnósticos.

Subcomandos (cada um projetado para rodar em processo Python limpo com GPU dedicada >= 22 GiB livres):
    python scripts/medir_custo_h2.py e1 --out-dir experimentos/E13_custo_h2
    python scripts/medir_custo_h2.py e1b --out-dir experimentos/E13_custo_h2
    python scripts/medir_custo_h2.py perfil-memoria --out-dir experimentos/E13_custo_h2
    python scripts/medir_custo_h2.py cuda-graphs --out-dir experimentos/E13_custo_h2
    python scripts/medir_custo_h2.py e2 --out-dir experimentos/E13_custo_h2
    python scripts/medir_custo_h2.py custo-offline --out-dir experimentos/E13_custo_h2
    python scripts/medir_custo_h2.py gerar-tabelas-e-resumo --out-dir experimentos/E13_custo_h2
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.metadata
import inspect
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from protovm import protocolo, registro
from protovm.avaliar import Datasets, construir_protosam, exigir_kernel_cuda, medir
from protovm.encoder import construir_alp
from protovm.util import ambiente, fixar_numerica, git_commit, gravar_json, ler_json, semear, sha256

WARMUP_E1 = 30
REPEATS_E1 = 100
SIZES_E1 = [256, 384, 512, 672, 768, 1024]

WARMUP_E1B = 20
REPEATS_E1B = 50
PROFILE_ITERS_E1B = 20
BATCHES_E1B = [1, 2, 4, 8]

WARMUP_E2 = 5

MIN_VRAM_FREE_GIB = 22.0

REPRO_DIR = Path.home() / 'cassio_pereira' / 'ProtoSAM-repro' / 'reproducao'
EFT_PAIR_DIR = REPRO_DIR / 'eft_SAM_vs_SP256_1231_20261021T194500705194Z'
PLANO_SAM_DIR = EFT_PAIR_DIR / 'plano_SAM'
DADOS_SAM_AMG_DIR = REPRO_DIR / 'dados_SAM_EFT512_20261021T111951917870Z'
DADOS_SP256_DIR = REPRO_DIR / 'eft_sp_dados512_regioes256_20261016T212513467126Z'


# ==============================================================================
# Utilitários comuns de GPU, VRAM e escrita CSV
# ==============================================================================
def _clear_cuda(device: torch.device) -> int:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return int(torch.cuda.memory_allocated(device))


def _init_cuda_context_once(device: torch.device) -> int:
    """Inicializa contexto CUDA/cuBLAS uma única vez por processo para estabilizar `base`."""
    a = torch.zeros((8, 8), device=device, dtype=torch.float32)
    b = torch.zeros((8, 8), device=device, dtype=torch.float32)
    _ = a @ b
    del a, b
    return _clear_cuda(device)


def _guarda_vram_livre(device: torch.device, out_dir: Path, tag: str, min_gib: float = MIN_VRAM_FREE_GIB) -> dict:
    """Verifica GPU livre via torch.cuda.mem_get_info() (NVML indisponível na VM — Checklist M item 3)."""
    _clear_cuda(device)
    free_b, total_b = torch.cuda.mem_get_info(device)
    free_gib = free_b / (1024 ** 3)
    total_gib = total_b / (1024 ** 3)
    used_gib = total_gib - free_gib
    snap = {
        'tag': tag,
        'utc': datetime.now(timezone.utc).isoformat(),
        'gpu': torch.cuda.get_device_name(device),
        'vram_free_gib': round(free_gib, 4),
        'vram_used_gib': round(used_gib, 4),
        'vram_total_gib': round(total_gib, 4),
        'min_exigido_gib': min_gib,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'vram_guards.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(snap, ensure_ascii=False) + '\n')
    print(
        f"[VRAM-GUARD {tag}] free={free_gib:.4f} GiB | used={used_gib:.4f} GiB | total={total_gib:.4f} GiB",
        flush=True,
    )
    if free_gib < min_gib:
        raise RuntimeError(
            f"ABORTADO POR CONTAMINACAO DE GPU ({tag}): vram_free_gib={free_gib:.4f} < {min_gib:.1f} GiB!"
        )
    return snap


def _preparar_ambiente(gpu_id: int = 0, seed: int = 42) -> torch.device:
    assert torch.cuda.is_available(), 'CUDA indisponível.'
    torch.cuda.set_device(gpu_id)
    device = torch.device('cuda', gpu_id)
    fixar_numerica()
    exigir_kernel_cuda()
    semear(seed)
    _init_cuda_context_once(device)
    return device


def _gravar_csv(path: Path, rows: list[dict]):
    assert rows, f'Lista vazia ao gravar {path}'
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f'-> Gravado {path} ({len(rows)} linhas)', flush=True)


def _ler_csv(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ==============================================================================
# Catálogo canônico de especificações de encoders
# ==============================================================================
ENCODER_SPECS = {
    'dinov2_l14': {
        'rotulo': 'DINOv2-L (ViT-L/14, 304M)',
        'modelo': 'dinov2_l14', 'estagio': None, 'norm': None, 'grade': None, 'truncar': False,
    },
    'dinov2_b14': {
        'rotulo': 'DINOv2-B (ViT-B/14, 87M)',
        'modelo': 'dinov2_b14', 'estagio': None, 'norm': None, 'grade': None, 'truncar': False,
    },
    'dinov2_s14': {
        'rotulo': 'DINOv2-S (ViT-S/14, 22M)',
        'modelo': 'dinov2_s14', 'estagio': None, 'norm': None, 'grade': None, 'truncar': False,
    },
    'vmamba_tiny_e3': {
        'rotulo': 'VMamba-T completo (e3/checkpoint, g=32)',
        'modelo': 'vmamba_tiny', 'estagio': 3, 'norm': 'checkpoint', 'grade': 32, 'truncar': False,
    },
    'vmamba_tiny_e2_trunc': {
        'rotulo': 'VMamba-T truncado e2 (e2/sem_norm, g=32)',
        'modelo': 'vmamba_tiny', 'estagio': 2, 'norm': 'sem_norm', 'grade': 32, 'truncar': True,
    },
    'vmamba_tiny_e2_notrunc': {
        'rotulo': 'VMamba-T e2 sem truncamento físico (e2/sem_norm, g=32)',
        'modelo': 'vmamba_tiny', 'estagio': 2, 'norm': 'sem_norm', 'grade': 32, 'truncar': False,
    },
    'vmamba_tiny_e2_trunc_g42': {
        'rotulo': 'VMamba-T truncado e2 grade nativa (e2/sem_norm, g=42)',
        'modelo': 'vmamba_tiny', 'estagio': 2, 'norm': 'sem_norm', 'grade': 42, 'truncar': True,
    },
    'convnext_tiny_e3': {
        'rotulo': 'ConvNeXt-T completo (e3/ln_unitaria, g=32)',
        'modelo': 'convnext_tiny', 'estagio': 3, 'norm': 'ln_unitaria', 'grade': 32, 'truncar': False,
    },
    'convnext_tiny_e2_trunc': {
        'rotulo': 'ConvNeXt-T truncado e2 (e2/sem_norm, g=32)',
        'modelo': 'convnext_tiny', 'estagio': 2, 'norm': 'sem_norm', 'grade': 32, 'truncar': True,
    },
    'swin_t_e3': {
        'rotulo': 'Swin-T completo (e3/checkpoint, g=32)',
        'modelo': 'swin_t', 'estagio': 3, 'norm': 'checkpoint', 'grade': 32, 'truncar': False,
    },
    'swin_t_e2_trunc': {
        'rotulo': 'Swin-T truncado e2 (e2/sem_norm, g=32)',
        'modelo': 'swin_t', 'estagio': 2, 'norm': 'sem_norm', 'grade': 32, 'truncar': True,
    },
    'mambaout_tiny_e3': {
        'rotulo': 'MambaOut-T completo (e3/ln_unitaria, g=32)',
        'modelo': 'mambaout_tiny', 'estagio': 3, 'norm': 'ln_unitaria', 'grade': 32, 'truncar': False,
    },
    'mambaout_tiny_e2_trunc': {
        'rotulo': 'MambaOut-T truncado e2 (e2/sem_norm, g=32)',
        'modelo': 'mambaout_tiny', 'estagio': 2, 'norm': 'sem_norm', 'grade': 32, 'truncar': True,
    },
}


def _construir_por_spec(spec_key: str, size: int, pesos: Path | None = None, grade_override: int | None = None):
    s = ENCODER_SPECS[spec_key]
    grade = grade_override if grade_override is not None else s['grade']
    if s['modelo'].startswith('dinov2'):
        return construir_alp(s['modelo'], resolucao=size, grade=grade, treino=False, pesos=pesos)
    return construir_alp(
        s['modelo'],
        estagio=s['estagio'],
        norm=s['norm'],
        resolucao=size,
        grade=grade,
        treino=False,
        pesos=pesos,
        truncar=s['truncar'],
    )


# ==============================================================================
# BLOCO 1 — E1: Custo do encoder isolado + fvcore FLOPs
# ==============================================================================
class FeatWrap(nn.Module):
    """Envolve alp.get_features como nn.Module para contagem de FLOPs pelo fvcore."""

    def __init__(self, alp):
        super().__init__()
        self.alp = alp

    def forward(self, x):
        return self.alp.get_features(x)


def _sdpa_flop_jit(inputs, _outputs):
    """FLOPs de scaled_dot_product_attention na convenção fvcore (1 MAC = 1 FLOP): 2 * B * H * Nq * Nk * d."""
    q = inputs[0].type().sizes()
    k = inputs[1].type().sizes()
    b, h, n_q, d = q[0], q[1], q[2], q[3]
    n_k = k[2]
    return 2 * b * h * n_q * n_k * d


# Operações puramente elementwise, indexação ou permutação de memória (zero MACs).
# Nenhuma operação matricial, convolucional ou de varredura entra como None.
ZERO_FLOP_OPS = {
    'prim::PythonOp.CrossScan',
    'prim::PythonOp.CrossMerge',
    'prim::PythonOp.CrossScanTritonF',
    'prim::PythonOp.CrossMergeTritonF',
}


def _supported_ops():
    from models.vmamba import selective_scan_flop_jit

    ops = {
        'aten::silu': None, 'aten::gelu': None, 'aten::neg': None, 'aten::exp': None,
        'aten::flip': None, 'aten::roll': None, 'aten::mul': None, 'aten::mul_': None,
        'aten::add': None, 'aten::add_': None, 'aten::sub': None, 'aten::rsub': None,
        'aten::div': None, 'aten::div_': None, 'aten::softmax': None, 'aten::sigmoid': None,
        'aten::pad': None, 'aten::constant_pad_nd': None, 'aten::mean': None, 'aten::sum': None,
        'aten::pow': None, 'aten::sqrt': None, 'aten::rsqrt': None,
        'aten::clamp': None, 'aten::clamp_min': None, 'aten::where': None,
        'aten::masked_fill': None, 'aten::masked_fill_': None,
        'aten::index': None, 'aten::arange': None, 'aten::meshgrid': None,
        'aten::floor_divide': None, 'aten::remainder': None, 'aten::fmod': None,
        'aten::eq': None, 'aten::ne': None, 'aten::lt': None, 'aten::gt': None,
        'aten::le': None, 'aten::ge': None, 'aten::logical_not': None,
        'aten::type_as': None, 'aten::copy_': None, 'aten::lift_fresh_copy': None,
        'aten::fill_': None, 'aten::zero_': None,
        'aten::upsample_bicubic2d': None, 'aten::upsample_bilinear2d': None, 'aten::upsample_nearest2d': None,
        'prim::PythonOp.CrossScan': None,
        'prim::PythonOp.CrossMerge': None,
        'prim::PythonOp.CrossScanTritonF': None,
        'prim::PythonOp.CrossMergeTritonF': None,
        'prim::PythonOp.SelectiveScanCuda': partial(
            selective_scan_flop_jit, backend='prefixsum', verbose=False
        ),
        'aten::scaled_dot_product_attention': _sdpa_flop_jit,
    }
    return ops


def _measure_flops(module: nn.Module, x: torch.Tensor):
    from fvcore.nn import flop_count

    gflops_by_op, unsupported = flop_count(
        model=module.eval(), inputs=(x,), supported_ops=_supported_ops()
    )
    real_unsupported = {k: int(v) for k, v in dict(unsupported).items() if k not in ZERO_FLOP_OPS}
    return (
        float(sum(gflops_by_op.values())),
        real_unsupported,
        {k: round(float(v), 4) for k, v in gflops_by_op.items()},
    )


def _capture_tokens_real(alp, modelo: str, estagio: int | None, x: torch.Tensor) -> int:
    """Captura de dentro do forward o lado H=W da Grade nativa do encoder antes de F.interpolate."""
    grabbed = {}
    enc = alp.encoder
    if modelo.startswith('dinov2'):
        orig = enc.forward_features

        def wrapped(*a, **kw):
            out = orig(*a, **kw)
            grabbed['t'] = int(round(out['x_norm_patchtokens'].shape[1] ** 0.5))
            return out

        enc.forward_features = wrapped
        try:
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                alp.get_features(x)
        finally:
            enc.forward_features = orig
    else:
        assert estagio in (2, 3)
        if modelo.startswith('vmamba_'):
            alvo = enc.layers[estagio].blocks
            nchw = True
        elif modelo == 'convnext_tiny':
            alvo = enc.features[2 * estagio + 1]
            nchw = True
        elif modelo == 'swin_t':
            alvo = enc.features[2 * estagio + 1]
            nchw = False  # NHWC
        elif modelo == 'mambaout_tiny':
            alvo = enc.stages[estagio]
            nchw = False  # NHWC
        else:
            raise ValueError(modelo)

        def hook(_mod, _inp, out):
            grabbed['t'] = int(out.shape[-1] if nchw else out.shape[1])

        h = alvo.register_forward_hook(hook)
        try:
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                alp.get_features(x)
        finally:
            h.remove()

    assert 't' in grabbed, f'Falha ao capturar tokens_real de {modelo}'
    t = grabbed['t']
    if modelo.startswith('dinov2'):
        assert t == x.shape[-1] // 14, (modelo, t, x.shape[-1])
    else:
        assert t == alp.descricao['lado_features'], (modelo, t, alp.descricao['lado_features'])
    return t


@torch.no_grad()
def _bench_e1_one(
    spec_key: str,
    size: int,
    device: torch.device,
    do_flops: bool = True,
    precomputed_flops: tuple[float, dict, dict] | None = None,
) -> dict:
    spec = ENCODER_SPECS[spec_key]
    base = _clear_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.autocast('cuda', enabled=False):
        alp = _construir_por_spec(spec_key, size)
        torch.cuda.synchronize(device)
        alloc_model = int(torch.cuda.memory_allocated(device))
        vram_weights_mib = (alloc_model - base) / (1024 ** 2)

        x = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)
        torch.cuda.synchronize(device)
        alloc_input = int(torch.cuda.memory_allocated(device))
        vram_input_mib = (alloc_input - alloc_model) / (1024 ** 2)

        for _ in range(WARMUP_E1):
            _ = alp.get_features(x)
        torch.cuda.synchronize(device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        resident = int(torch.cuda.memory_allocated(device))
        out = alp.get_features(x)
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
        vram_activation_mib = (peak - resident) / (1024 ** 2)
        vram_total_mib = vram_weights_mib + vram_activation_mib
        vram_peak_alloc_mib = (peak - base) / (1024 ** 2)
        vram_peak_raw_mib = peak / (1024 ** 2)
        feat_hw_alp = int(out.shape[-1])
        feat_c = int(out.shape[1])
        del out

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
        for i in range(REPEATS_E1):
            starts[i].record()
            _ = alp.get_features(x)
            ends[i].record()
        torch.cuda.synchronize(device)
        times = np.array([starts[i].elapsed_time(ends[i]) for i in range(REPEATS_E1)], dtype=np.float64)

        tokens_real = _capture_tokens_real(alp, spec['modelo'], spec['estagio'], x)
        if precomputed_flops is not None:
            gflops, unsupported, by_op = precomputed_flops
            assert not unsupported, f'Operações não contabilizadas pelo fvcore em {spec_key}@{size}: {unsupported}'
        elif do_flops:
            gflops, unsupported, by_op = _measure_flops(FeatWrap(alp), x)
            assert not unsupported, f'Operações não contabilizadas pelo fvcore em {spec_key}@{size}: {unsupported}'
        else:
            gflops, unsupported, by_op = None, {}, None

        n_params = sum(p.numel() for p in alp.encoder.parameters())

    med_ms = float(np.median(times))
    p25_ms = float(np.percentile(times, 25))
    p75_ms = float(np.percentile(times, 75))
    rec = {
        'spec_key': spec_key,
        'rotulo': spec['rotulo'],
        'modelo': spec['modelo'],
        'estagio': '' if spec['estagio'] is None else spec['estagio'],
        'norm': '' if spec['norm'] is None else spec['norm'],
        'truncado': int(bool(spec['truncar'])),
        'input_size': size,
        'tokens_real': tokens_real,
        'feature_hw_alp': feat_hw_alp,
        'feature_channels': feat_c,
        'upsampled_to_32': int(tokens_real < 32 and feat_hw_alp == 32),
        'encoder_params_M': round(n_params / 1e6, 2),
        'encoder_params_exact': n_params,
        'gflops': '' if gflops is None else round(gflops, 3),
        'latency_ms_median': round(med_ms, 4),
        'latency_ms_p25': round(p25_ms, 4),
        'latency_ms_p75': round(p75_ms, 4),
        'latency_ms_iqr': round(p75_ms - p25_ms, 4),
        'latency_ms_min': round(float(times.min()), 4),
        'throughput_fps': round(1000.0 / med_ms, 3),
        'vram_base_mib': round(base / (1024 ** 2), 2),
        'vram_input_mib': round(vram_input_mib, 2),
        'vram_weights_mib': round(vram_weights_mib, 2),
        'vram_activation_mib': round(vram_activation_mib, 2),
        'vram_total_mib': round(vram_total_mib, 2),
        'vram_peak_alloc_mib': round(vram_peak_alloc_mib, 2),
        'vram_peak_raw_mib': round(vram_peak_raw_mib, 2),
        'flops_unsupported_ops': json.dumps(unsupported, ensure_ascii=False),
        'flops_by_op': json.dumps(by_op, ensure_ascii=False) if by_op else '',
    }
    del alp, x
    _clear_cuda(device)
    return rec


@torch.no_grad()
def _bench_sam_h_image_encoder(
    device: torch.device,
    size: int = 1024,
    precomputed_flops: tuple[float, dict, dict] | None = None,
) -> dict:
    from models.segment_anything import sam_model_registry

    ckpt = RAIZ / 'pretrained_model' / 'sam_vit_h.pth'
    assert ckpt.is_file(), f'Checkpoint SAM-H ausente: {ckpt}'
    base = _clear_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.autocast('cuda', enabled=False):
        enc = sam_model_registry['vit_h'](checkpoint=str(ckpt)).image_encoder.to(device, dtype=torch.float32).eval()
        enc.requires_grad_(False)
        torch.cuda.synchronize(device)
        alloc_model = int(torch.cuda.memory_allocated(device))
        vram_weights_mib = (alloc_model - base) / (1024 ** 2)

        x = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)
        torch.cuda.synchronize(device)
        alloc_input = int(torch.cuda.memory_allocated(device))
        vram_input_mib = (alloc_input - alloc_model) / (1024 ** 2)

        for _ in range(WARMUP_E1):
            _ = enc(x)
        torch.cuda.synchronize(device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        resident = int(torch.cuda.memory_allocated(device))
        out = enc(x)
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
        vram_activation_mib = (peak - resident) / (1024 ** 2)
        vram_total_mib = vram_weights_mib + vram_activation_mib
        feat_hw, feat_c = int(out.shape[-1]), int(out.shape[1])
        del out

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
        for i in range(REPEATS_E1):
            starts[i].record()
            _ = enc(x)
            ends[i].record()
        torch.cuda.synchronize(device)
        times = np.array([starts[i].elapsed_time(ends[i]) for i in range(REPEATS_E1)], dtype=np.float64)

        if precomputed_flops is not None:
            gflops, unsupported, by_op = precomputed_flops
        else:
            gflops, unsupported, by_op = _measure_flops(enc, x)
        assert not unsupported, f'Operações não contabilizadas no SAM-H: {unsupported}'
        n_params = sum(p.numel() for p in enc.parameters())

    med_ms = float(np.median(times))
    p25_ms = float(np.percentile(times, 25))
    p75_ms = float(np.percentile(times, 75))
    rec = {
        'spec_key': 'sam_h_image_encoder',
        'rotulo': 'SAM-H image_encoder (ViT-H/16, ref. fixa)',
        'modelo': 'sam_vit_h_image_encoder',
        'estagio': '',
        'norm': '',
        'truncado': 0,
        'input_size': size,
        'tokens_real': feat_hw,
        'feature_hw_alp': feat_hw,
        'feature_channels': feat_c,
        'upsampled_to_32': 0,
        'encoder_params_M': round(n_params / 1e6, 2),
        'encoder_params_exact': n_params,
        'gflops': round(gflops, 3),
        'latency_ms_median': round(med_ms, 4),
        'latency_ms_p25': round(p25_ms, 4),
        'latency_ms_p75': round(p75_ms, 4),
        'latency_ms_iqr': round(p75_ms - p25_ms, 4),
        'latency_ms_min': round(float(times.min()), 4),
        'throughput_fps': round(1000.0 / med_ms, 3),
        'vram_base_mib': round(base / (1024 ** 2), 2),
        'vram_input_mib': round(vram_input_mib, 2),
        'vram_weights_mib': round(vram_weights_mib, 2),
        'vram_activation_mib': round(vram_activation_mib, 2),
        'vram_total_mib': round(vram_total_mib, 2),
        'vram_peak_alloc_mib': round((peak - base) / (1024 ** 2), 2),
        'vram_peak_raw_mib': round(peak / (1024 ** 2), 2),
        'flops_unsupported_ops': json.dumps(unsupported, ensure_ascii=False),
        'flops_by_op': json.dumps(by_op, ensure_ascii=False),
    }
    del enc, x
    _clear_cuda(device)
    return rec


def _ler_clock_e_temp_nvidia_smi(tag: str) -> dict:
    """Telemetria informativa (A1): clock SM e temperatura via nvidia-smi. Se NVML falhar, grava vazio sem abortar."""
    info = {
        'tag': tag,
        'utc': datetime.now(timezone.utc).isoformat(),
        'disponivel': False,
        'clocks_sm': '',
        'temperature_gpu': '',
        'erro': '',
    }
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=clocks.sm,temperature.gpu', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            line = r.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(',')]
            info['disponivel'] = True
            info['clocks_sm'] = parts[0] if len(parts) > 0 else line
            info['temperature_gpu'] = parts[1] if len(parts) > 1 else ''
        else:
            info['erro'] = (r.stderr or r.stdout).strip()[:240]
    except Exception as exc:
        info['erro'] = f'{type(exc).__name__}: {exc}'[:240]
    return info


@torch.no_grad()
def _inspecionar_backend_sdpa_dinov2_s_672(device: torch.device) -> dict:
    """Documenta flags SDPA/xformers e o kernel efetivamente executado pelo DINOv2-S em 672 px (A2, sem alterar flags)."""
    from torch.profiler import ProfilerActivity, profile

    try:
        xf_ver = importlib.metadata.version('xformers')
    except importlib.metadata.PackageNotFoundError:
        xf_ver = None

    flags = {
        'flash_sdp_enabled': bool(torch.backends.cuda.flash_sdp_enabled()),
        'mem_efficient_sdp_enabled': bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        'math_sdp_enabled': bool(torch.backends.cuda.math_sdp_enabled()),
        'cudnn_sdp_enabled': (
            bool(torch.backends.cuda.cudnn_sdp_enabled())
            if hasattr(torch.backends.cuda, 'cudnn_sdp_enabled') else None
        ),
        'xformers_instalado': xf_ver,
    }

    _clear_cuda(device)
    alp = _construir_por_spec('dinov2_s14', 672)
    attn_mod = alp.encoder.blocks[0].attn
    attn_cls = type(attn_mod).__name__
    attn_mod_globals = getattr(getattr(attn_mod, 'forward', None), '__globals__', {})
    xf_avail_in_dinov2 = attn_mod_globals.get('XFORMERS_AVAILABLE', None)
    xf_enabled_in_dinov2 = attn_mod_globals.get('XFORMERS_ENABLED', None)

    x = torch.randn(1, 3, 672, 672, device=device, dtype=torch.float32)
    with torch.autocast('cuda', enabled=False):
        for _ in range(2):
            _ = alp.get_features(x)
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _ = alp.get_features(x)
            torch.cuda.synchronize(device)

    aten_attn_ops = []
    cuda_attn_kernels = []
    keywords = ('sdp', 'scaled_dot_product', 'attention', 'fmha', 'flash', 'efficient', 'cutlass', 'xformers', 'cudnn_sdpa')
    for evt in prof.key_averages():
        k = str(evt.key)
        kl = k.lower()
        if any(w in kl for w in keywords):
            if _is_cuda_kernel_event(evt):
                cuda_attn_kernels.append({'kernel': k, 'count': int(evt.count)})
            else:
                aten_attn_ops.append({'op': k, 'count': int(evt.count)})

    joined_ops = ' '.join(x['op'].lower() for x in aten_attn_ops) + ' ' + ' '.join(
        x['kernel'].lower() for x in cuda_attn_kernels
    )
    if 'xformers' in joined_ops:
        efetivo = 'xformers_memory_efficient_attention'
    elif '_scaled_dot_product_efficient_attention' in joined_ops or 'fmha' in joined_ops or 'efficient_attention' in joined_ops:
        efetivo = 'pytorch_sdpa_mem_efficient'
    elif '_scaled_dot_product_flash_attention' in joined_ops or 'flash_fwd' in joined_ops:
        efetivo = 'pytorch_sdpa_flash'
    elif '_scaled_dot_product_cudnn_attention' in joined_ops:
        efetivo = 'pytorch_sdpa_cudnn'
    elif 'scaled_dot_product_attention' in joined_ops:
        efetivo = 'pytorch_sdpa_math'
    else:
        efetivo = 'manual_matmul_softmax_eager'

    del alp, x, prof
    _clear_cuda(device)
    return {
        'flags_sdpa_pytorch': flags,
        'dinov2_attn_module_class': attn_cls,
        'dinov2_xformers_available_flag': xf_avail_in_dinov2,
        'dinov2_xformers_enabled_flag': xf_enabled_in_dinov2,
        'backend_atencao_efetivo_dinov2_s_672_fp32': efetivo,
        'aten_ops_atencao_observados': aten_attn_ops,
        'cuda_kernels_atencao_observados': cuda_attn_kernels,
    }


def _avaliar_veredito_672_de_mapa(by_672: dict[str, dict]) -> tuple[str, dict]:
    """Aplica a regra binária oficial de H2 em 672 px sobre {'dinov2_s14', 'vmamba_tiny_e3', 'vmamba_tiny_e2_trunc'}."""
    ref_s = by_672['dinov2_s14']
    lat_ref = float(ref_s['latency_ms_median'])
    vram_ref = float(ref_s['vram_total_mib'])
    det = {
        'dinov2_s14': {
            'latency_ms_median': lat_ref,
            'vram_weights_mib': float(ref_s['vram_weights_mib']),
            'vram_activation_mib': float(ref_s['vram_activation_mib']),
            'vram_total_mib': vram_ref,
            'limiar_max_latencia_ms_10pct': round(0.90 * lat_ref, 4),
            'limiar_max_vram_total_mib_10pct': round(0.90 * vram_ref, 2),
        },
        'candidatos': {},
    }
    for cand in ('vmamba_tiny_e3', 'vmamba_tiny_e2_trunc'):
        rc = by_672[cand]
        lat_c = float(rc['latency_ms_median'])
        vram_c = float(rc['vram_total_mib'])
        passa_lat = lat_c <= 0.90 * lat_ref
        passa_vram = vram_c <= 0.90 * vram_ref
        det['candidatos'][cand] = {
            'latency_ms_median': lat_c,
            'reducao_latencia_vs_dinov2_s_pct': round((lat_ref - lat_c) / lat_ref * 100.0, 2),
            'passa_eixo_latencia_10pct': passa_lat,
            'vram_weights_mib': float(rc['vram_weights_mib']),
            'vram_activation_mib': float(rc['vram_activation_mib']),
            'vram_total_mib': vram_c,
            'reducao_vram_total_vs_dinov2_s_pct': round((vram_ref - vram_c) / vram_ref * 100.0, 2),
            'passa_eixo_vram_total_10pct': passa_vram,
            'passa_ambos_eixos': bool(passa_lat and passa_vram),
        }
    ver = 'CORROBORADA' if any(v['passa_ambos_eixos'] for v in det['candidatos'].values()) else 'REJEITADA'
    return ver, det


@torch.no_grad()
def _precheck_flops_e1(
    jobs: list[tuple[str, int]],
    device: torch.device,
) -> dict[tuple[str, int], tuple[float, dict, dict]]:
    """Pré-checagem de FLOPs (fvcore) nas 54 células (53 specs×res + SAM-H@1024) ANTES de iniciar a cronometragem."""
    from models.segment_anything import sam_model_registry

    n_total = len(jobs) + 1
    print(f'[E1 PRE-CHECK FLOPs] Verificando fvcore nas {n_total} células antes de cronometrar...', flush=True)
    cache: dict[tuple[str, int], tuple[float, dict, dict]] = {}
    faltantes: dict[str, dict] = {}
    with torch.autocast('cuda', enabled=False):
        for idx, (sk, sz) in enumerate(jobs, 1):
            _clear_cuda(device)
            alp = _construir_por_spec(sk, sz)
            x = torch.randn(1, 3, sz, sz, device=device, dtype=torch.float32)
            gflops, unsupported, by_op = _measure_flops(FeatWrap(alp), x)
            cache[(sk, sz)] = (gflops, unsupported, by_op)
            if unsupported:
                faltantes[f'{sk}@{sz}'] = unsupported
                print(f'  [FALTA OP {idx:02d}/{n_total:02d}] {sk}@{sz}: {unsupported}', flush=True)
            del alp, x
            _clear_cuda(device)

        ckpt = RAIZ / 'pretrained_model' / 'sam_vit_h.pth'
        assert ckpt.is_file(), f'Checkpoint SAM-H ausente: {ckpt}'
        _clear_cuda(device)
        enc = sam_model_registry['vit_h'](checkpoint=str(ckpt)).image_encoder.to(device, dtype=torch.float32).eval()
        enc.requires_grad_(False)
        x_sam = torch.randn(1, 3, 1024, 1024, device=device, dtype=torch.float32)
        gf_sam, unsup_sam, by_op_sam = _measure_flops(enc, x_sam)
        cache[('sam_h_image_encoder', 1024)] = (gf_sam, unsup_sam, by_op_sam)
        if unsup_sam:
            faltantes['sam_h_image_encoder@1024'] = unsup_sam
            print(f'  [FALTA OP {n_total:02d}/{n_total:02d}] sam_h_image_encoder@1024: {unsup_sam}', flush=True)
        del enc, x_sam
        _clear_cuda(device)

    assert not faltantes, f'Operações não contabilizadas pelo fvcore na pré-checagem E1: {faltantes}'
    print(f'[E1 PRE-CHECK FLOPs OK] Todas as {len(cache)}/{n_total} células contadas com 0 operações faltantes.', flush=True)
    return cache


def cmd_e1(args):
    out_dir = Path(args.out_dir)
    device = _preparar_ambiente(args.gpu_id, args.seed)
    _guarda_vram_livre(device, out_dir, 'e1_inicio')

    sweep_specs = [
        'dinov2_l14', 'dinov2_b14', 'dinov2_s14',
        'vmamba_tiny_e3', 'vmamba_tiny_e2_trunc',
        'convnext_tiny_e3', 'swin_t_e3', 'mambaout_tiny_e3',
    ]
    only_672_specs = [
        'vmamba_tiny_e2_notrunc',
        'vmamba_tiny_e2_trunc_g42',
        'convnext_tiny_e2_trunc',
        'swin_t_e2_trunc',
        'mambaout_tiny_e2_trunc',
    ]

    jobs = [(sk, sz) for sk in sweep_specs for sz in SIZES_E1] + [(sk, 672) for sk in only_672_specs]
    flops_cache = _precheck_flops_e1(jobs, device)
    telem_ini = _ler_clock_e_temp_nvidia_smi('e1_inicio')

    records = []
    for idx, (sk, sz) in enumerate(jobs, 1):
        print(f"[E1 {idx:02d}/{len(jobs) + 1:02d}] {sk} @ {sz} px ...", flush=True)
        rec = _bench_e1_one(sk, sz, device, do_flops=True, precomputed_flops=flops_cache[(sk, sz)])
        records.append(rec)
        print(
            f"  params={rec['encoder_params_M']:.2f}M | tokens={rec['tokens_real']}^2->ALP {rec['feature_hw_alp']}^2 | "
            f"{rec['gflops']:.3f} GFLOPs | {rec['latency_ms_median']:.3f} ms "
            f"[{rec['latency_ms_p25']:.3f}-{rec['latency_ms_p75']:.3f}] | "
            f"VRAM pesos={rec['vram_weights_mib']:.1f} + ativ={rec['vram_activation_mib']:.1f} = "
            f"total {rec['vram_total_mib']:.1f} MiB",
            flush=True,
        )

    print(f"[E1 {len(jobs) + 1:02d}/{len(jobs) + 1:02d}] sam_h_image_encoder @ 1024 px ...", flush=True)
    rec_sam = _bench_sam_h_image_encoder(device, 1024, precomputed_flops=flops_cache[('sam_h_image_encoder', 1024)])
    records.append(rec_sam)
    print(
        f"  params={rec_sam['encoder_params_M']:.2f}M | {rec_sam['gflops']:.3f} GFLOPs | "
        f"{rec_sam['latency_ms_median']:.3f} ms | VRAM total {rec_sam['vram_total_mib']:.1f} MiB",
        flush=True,
    )

    # A1: 2ª passada das 3 células do veredito em 672 px, em ordem estritamente invertida, no mesmo processo
    ordem_invertida_672 = ['vmamba_tiny_e2_trunc', 'vmamba_tiny_e3', 'dinov2_s14']
    rep_records = []
    for idx_r, sk in enumerate(ordem_invertida_672, 1):
        print(f"[E1-REPETICAO-INVERTIDA {idx_r}/3] {sk} @ 672 px ...", flush=True)
        rec_r = _bench_e1_one(sk, 672, device, do_flops=True, precomputed_flops=flops_cache[(sk, 672)])
        rec_r['passada'] = 2
        rec_r['ordem_na_passada'] = idx_r
        rep_records.append(rec_r)
        print(
            f"  [2ª passada] {rec_r['latency_ms_median']:.3f} ms "
            f"[{rec_r['latency_ms_p25']:.3f}-{rec_r['latency_ms_p75']:.3f}] | "
            f"VRAM total {rec_r['vram_total_mib']:.1f} MiB",
            flush=True,
        )

    telem_fim = _ler_clock_e_temp_nvidia_smi('e1_fim_apos_repeticao')
    gravar_json(out_dir / 'e1_telemetria_clock_temp.json', {'inicio': telem_ini, 'fim': telem_fim})
    _gravar_csv(out_dir / 'e1_repeticao_672.csv', rep_records)

    p1_672 = {
        r['spec_key']: r for r in records
        if int(r['input_size']) == 672 and r['spec_key'] in ('dinov2_s14', 'vmamba_tiny_e3', 'vmamba_tiny_e2_trunc')
    }
    p2_672 = {r['spec_key']: r for r in rep_records}
    ver_p1, det_p1 = _avaliar_veredito_672_de_mapa(p1_672)
    ver_p2, det_p2 = _avaliar_veredito_672_de_mapa(p2_672)
    derivas = {}
    for sk in ('dinov2_s14', 'vmamba_tiny_e3', 'vmamba_tiny_e2_trunc'):
        l1, l2 = float(p1_672[sk]['latency_ms_median']), float(p2_672[sk]['latency_ms_median'])
        v1, v2 = float(p1_672[sk]['vram_total_mib']), float(p2_672[sk]['vram_total_mib'])
        derivas[sk] = {
            'lat_passada1_ms': l1,
            'lat_passada2_invertida_ms': l2,
            'deriva_relativa_latencia_pct': round((l2 - l1) / l1 * 100.0, 3),
            'vram_total_passada1_mib': v1,
            'vram_total_passada2_invertida_mib': v2,
            'deriva_relativa_vram_total_pct': round((v2 - v1) / v1 * 100.0, 3),
        }
    estabilidade = {
        'ordem_passada_1': ['dinov2_s14', 'vmamba_tiny_e3', 'vmamba_tiny_e2_trunc'],
        'ordem_passada_2_invertida': ordem_invertida_672,
        'veredito_oficial_passada_1': ver_p1,
        'veredito_checagem_passada_2': ver_p2,
        'vereditos_concordam': bool(ver_p1 == ver_p2),
        'passada_1': det_p1,
        'passada_2_invertida': det_p2,
        'derivas_relativas_por_celula': derivas,
        'telemetria_clock_temp': {'inicio': telem_ini, 'fim': telem_fim},
    }
    gravar_json(out_dir / 'e1_estabilidade_672.json', estabilidade)
    print(
        f"[E1-ESTABILIDADE-A1] veredito_p1={ver_p1} | veredito_p2={ver_p2} | concordam={ver_p1 == ver_p2}",
        flush=True,
    )

    # A2: Registrar flags SDPA e backend efetivamente utilizado pelo DINOv2-S em 672 px (sem alterar backend)
    sdpa_info = _inspecionar_backend_sdpa_dinov2_s_672(device)
    gravar_json(out_dir / 'sdpa_backend_dinov2_s_672.json', sdpa_info)
    print(f"[E1-SDPA-A2] backend_efetivo={sdpa_info['backend_atencao_efetivo_dinov2_s_672_fp32']} | flags={sdpa_info['flags_sdpa_pytorch']}", flush=True)

    # Checagem diagnóstica rápida em 672 px com cudnn.allow_tf32=False (paridade estrita fp32 em conv2d)
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    diag_cudnn = {}
    try:
        for sk in ('dinov2_s14', 'vmamba_tiny_e2_trunc', 'convnext_tiny_e3', 'swin_t_e3', 'mambaout_tiny_e3'):
            r_off = _bench_e1_one(sk, 672, device, do_flops=False)
            r_on = next(r for r in records if r['spec_key'] == sk and r['input_size'] == 672)
            diag_cudnn[sk] = {
                'latency_ms_fixar_numerica_padrao': r_on['latency_ms_median'],
                'latency_ms_cudnn_tf32_false': r_off['latency_ms_median'],
                'delta_ms': round(r_off['latency_ms_median'] - r_on['latency_ms_median'], 4),
            }
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    gravar_json(out_dir / 'e1_diag_cudnn_tf32_672.json', diag_cudnn)
    _gravar_csv(out_dir / 'e1_encoder_isolado.csv', records)
    _guarda_vram_livre(device, out_dir, 'e1_fim')


# ==============================================================================
# BLOCO 2 — E1b: Diagnóstico launch-bound em R_op = 672 px (batch 1, 2, 4, 8)
# ==============================================================================
def _device_time_us(evt) -> float:
    for attr in ('self_device_time_total', 'self_cuda_time_total'):
        if hasattr(evt, attr):
            return float(getattr(evt, attr))
    return 0.0


def _is_cuda_kernel_event(evt) -> bool:
    dt = getattr(evt, 'device_type', None)
    if dt is None:
        return False
    return str(dt).endswith('CUDA') or str(dt).endswith('PrivateUse1')


@torch.no_grad()
def _bench_e1b_one(spec_key: str, size: int, batch: int, device: torch.device) -> dict:
    from torch.profiler import ProfilerActivity, profile

    spec = ENCODER_SPECS[spec_key]
    _clear_cuda(device)
    with torch.autocast('cuda', enabled=False):
        alp = _construir_por_spec(spec_key, size)
        x = torch.randn(batch, 3, size, size, device=device, dtype=torch.float32)

        for _ in range(WARMUP_E1B):
            _ = alp.get_features(x)
        torch.cuda.synchronize(device)

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1B)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1B)]
        for i in range(REPEATS_E1B):
            starts[i].record()
            _ = alp.get_features(x)
            ends[i].record()
        torch.cuda.synchronize(device)
        wall = np.array([starts[i].elapsed_time(ends[i]) for i in range(REPEATS_E1B)], dtype=np.float64)
        wall_ms = float(np.median(wall))

        # Ambos (cuda_ms e wall_prof_ms) medidos na mesma janela do profiler CUPTI
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(PROFILE_ITERS_E1B):
                _ = alp.get_features(x)
            torch.cuda.synchronize(device)
            wall_prof_ms = (time.perf_counter() - t0) * 1000.0 / PROFILE_ITERS_E1B

    events = [e for e in prof.key_averages() if _is_cuda_kernel_event(e)]
    cuda_us = sum(_device_time_us(e) for e in events)
    n_kernels = sum(int(e.count) for e in events)
    cuda_ms = cuda_us / 1000.0 / PROFILE_ITERS_E1B
    kernels_per_iter = n_kernels / PROFILE_ITERS_E1B
    ratio = cuda_ms / wall_prof_ms if wall_prof_ms > 0 else 0.0
    ratio_valid = int(0.0 < ratio <= 1.05)

    rec = {
        'spec_key': spec_key,
        'rotulo': spec['rotulo'],
        'input_size': size,
        'batch': batch,
        'wall_total_ms': round(wall_ms, 3),
        'wall_per_image_ms': round(wall_ms / batch, 3),
        'wall_ms_p25': round(float(np.percentile(wall, 25)), 3),
        'wall_ms_p75': round(float(np.percentile(wall, 75)), 3),
        'wall_prof_ms': round(wall_prof_ms, 3),
        'cuda_time_ms': round(cuda_ms, 3),
        'cuda_over_wall': round(ratio, 4),
        'gpu_idle_pct': round(max(0.0, (1.0 - ratio) * 100.0), 1) if ratio_valid else '',
        'ratio_valid': ratio_valid,
        'kernels_per_iter': round(kernels_per_iter, 1),
        'kernels_per_image': round(kernels_per_iter / batch, 1),
    }
    del alp, x, prof
    _clear_cuda(device)
    return rec


def cmd_e1b(args):
    out_dir = Path(args.out_dir)
    device = _preparar_ambiente(args.gpu_id, args.seed)
    _guarda_vram_livre(device, out_dir, 'e1b_inicio')

    specs = [
        'vmamba_tiny_e2_trunc', 'vmamba_tiny_e3',
        'dinov2_s14', 'dinov2_l14',
        'convnext_tiny_e3', 'swin_t_e3', 'mambaout_tiny_e3',
    ]
    rows = []
    for sk in specs:
        for b in BATCHES_E1B:
            print(f"[E1b] {sk} @ 672 px batch={b} ...", flush=True)
            rec = _bench_e1b_one(sk, 672, b, device)
            rows.append(rec)
            print(
                f"  wall={rec['wall_total_ms']:.2f} ms ({rec['wall_per_image_ms']:.2f} ms/img) | "
                f"CUDA/Wall={rec['cuda_over_wall']:.3f} | kernels/iter={rec['kernels_per_iter']:.0f}",
                flush=True,
            )

    _gravar_csv(out_dir / 'e1b_launchbound_672.csv', rows)
    _guarda_vram_livre(device, out_dir, 'e1b_fim')


# ==============================================================================
# BLOCO 3 — Perfil de memória por estágio e subcomponentes internos do SS2D
# ==============================================================================
@torch.no_grad()
def _profile_stages_one(spec_key: str, size: int, device: torch.device) -> list[dict]:
    spec = ENCODER_SPECS[spec_key]
    base = _clear_cuda(device)
    alp = _construir_por_spec(spec_key, size)
    torch.cuda.synchronize(device)
    alloc_model = int(torch.cuda.memory_allocated(device))
    x = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)

    # Warmup para estabilizar workspaces antes do perfil
    with torch.autocast('cuda', enabled=False):
        for _ in range(3):
            _ = alp.get_features(x)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    resident_global = int(torch.cuda.memory_allocated(device))

    enc = alp.encoder
    named_targets: list[tuple[str, nn.Module]] = []
    if spec['modelo'].startswith('vmamba_'):
        named_targets.append(('patch_embed', enc.patch_embed))
        for idx, layer in enumerate(enc.layers):
            named_targets.append((f'layers[{idx}].blocks', layer.blocks))
            if not isinstance(layer.downsample, nn.Identity):
                named_targets.append((f'layers[{idx}].downsample', layer.downsample))
        if not isinstance(enc.outnorm3, nn.Identity):
            named_targets.append(('outnorm3', enc.outnorm3))
    elif spec['modelo'].startswith('dinov2'):
        named_targets.append(('patch_embed', enc.patch_embed))
        n_blk = len(enc.blocks)
        for idx in sorted({0, n_blk // 2, n_blk - 1}):
            named_targets.append((f'blocks[{idx}]', enc.blocks[idx]))
        named_targets.append(('norm', enc.norm))
    elif spec['modelo'] == 'convnext_tiny':
        for idx, mod in enumerate(enc.features):
            named_targets.append((f'features[{idx}]', mod))
    else:
        raise ValueError(spec_key)

    eventos = []
    handles = []
    state = {}

    def make_pre(nome):
        def _pre(_mod, _inp):
            torch.cuda.synchronize(device)
            state[nome] = int(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
        return _pre

    def make_post(nome):
        def _post(_mod, _inp, out):
            torch.cuda.synchronize(device)
            peak = int(torch.cuda.max_memory_allocated(device))
            after = int(torch.cuda.memory_allocated(device))
            res_before = state[nome]
            shp = list(out.shape) if torch.is_tensor(out) else ''
            eventos.append({
                'escopo': 'estagio',
                'spec_key': spec_key,
                'input_size': size,
                'componente': nome,
                'output_shape': json.dumps(shp),
                'weights_model_mib': round((alloc_model - base) / (1024 ** 2), 2),
                'resident_before_act_mib': round((res_before - resident_global) / (1024 ** 2), 2),
                'peak_above_global_resident_mib': round((peak - resident_global) / (1024 ** 2), 2),
                'local_spike_mib': round((peak - res_before) / (1024 ** 2), 2),
                'after_above_global_resident_mib': round((after - resident_global) / (1024 ** 2), 2),
            })
        return _post

    for nome, mod in named_targets:
        handles.append(mod.register_forward_pre_hook(make_pre(nome)))
        handles.append(mod.register_forward_hook(make_post(nome)))

    try:
        with torch.autocast('cuda', enabled=False):
            _ = alp.get_features(x)
    finally:
        for h in handles:
            h.remove()

    del alp, x
    _clear_cuda(device)
    return eventos


@torch.no_grad()
def _profile_ss2d_subcomponents(size: int, device: torch.device) -> list[dict]:
    """Instrumenta subcomponentes internos do VSSBlock / SS2D nos estágios 0, 1 e 2 sem editar models/vmamba.py."""
    import models.vmamba as vm

    base = _clear_cuda(device)
    alp = _construir_por_spec('vmamba_tiny_e2_trunc', size)
    torch.cuda.synchronize(device)
    alloc_model = int(torch.cuda.memory_allocated(device))
    x = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)

    with torch.autocast('cuda', enabled=False):
        for _ in range(3):
            _ = alp.get_features(x)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    resident_global = int(torch.cuda.memory_allocated(device))

    eventos = []
    for stage_idx in (0, 1, 2):
        blk = alp.encoder.layers[stage_idx].blocks[0]
        handles = []
        state = {}
        active = {'inside_block': False}

        def _blk_pre(_m, _i):
            active['inside_block'] = True

        def _blk_post(_m, _i, _o):
            active['inside_block'] = False

        handles.append(blk.register_forward_pre_hook(_blk_pre))
        handles.append(blk.register_forward_hook(_blk_post))

        submods = [
            ('norm1', blk.norm),
            ('ss2d.in_proj', blk.op.in_proj),
            ('ss2d.conv2d', blk.op.conv2d),
            ('ss2d.x_proj', blk.op.x_proj),
            ('ss2d.dt_projs', blk.op.dt_projs),
            ('ss2d.out_norm', blk.op.out_norm),
            ('ss2d.out_proj', blk.op.out_proj),
            ('norm2', blk.norm2),
            ('mlp.fc1', blk.mlp.fc1),
            ('mlp.act', blk.mlp.act),
            ('mlp.fc2', blk.mlp.fc2),
        ]

        def make_sub_pre(cname):
            def _pre(_m, _i):
                if not active['inside_block']:
                    return
                torch.cuda.synchronize(device)
                state[cname] = int(torch.cuda.memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)
            return _pre

        def make_sub_post(cname, stg):
            def _post(_m, _i, out):
                if not active['inside_block']:
                    return
                torch.cuda.synchronize(device)
                peak = int(torch.cuda.max_memory_allocated(device))
                after = int(torch.cuda.memory_allocated(device))
                res_before = state[cname]
                shp = list(out.shape) if torch.is_tensor(out) else ''
                eventos.append({
                    'escopo': f'ss2d_stage{stg}_blk0',
                    'spec_key': 'vmamba_tiny_e2_trunc',
                    'input_size': size,
                    'componente': f'L{stg}.B0.{cname}',
                    'output_shape': json.dumps(shp),
                    'weights_model_mib': round((alloc_model - base) / (1024 ** 2), 2),
                    'resident_before_act_mib': round((res_before - resident_global) / (1024 ** 2), 2),
                    'peak_above_global_resident_mib': round((peak - resident_global) / (1024 ** 2), 2),
                    'local_spike_mib': round((peak - res_before) / (1024 ** 2), 2),
                    'after_above_global_resident_mib': round((after - resident_global) / (1024 ** 2), 2),
                })
            return _post

        for cname, mod in submods:
            handles.append(mod.register_forward_pre_hook(make_sub_pre(cname)))
            handles.append(mod.register_forward_hook(make_sub_post(cname, stage_idx)))

        orig_cs, orig_ss, orig_cm = vm.cross_scan_fn, vm.selective_scan_fn, vm.cross_merge_fn

        def wrap_fn(fn, fname, stg):
            def _wrapped(*a, **kw):
                if not active['inside_block']:
                    return fn(*a, **kw)
                torch.cuda.synchronize(device)
                res_before = int(torch.cuda.memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)
                out = fn(*a, **kw)
                torch.cuda.synchronize(device)
                peak = int(torch.cuda.max_memory_allocated(device))
                after = int(torch.cuda.memory_allocated(device))
                shp = list(out.shape) if torch.is_tensor(out) else ''
                eventos.append({
                    'escopo': f'ss2d_stage{stg}_blk0',
                    'spec_key': 'vmamba_tiny_e2_trunc',
                    'input_size': size,
                    'componente': f'L{stg}.B0.{fname}',
                    'output_shape': json.dumps(shp),
                    'weights_model_mib': round((alloc_model - base) / (1024 ** 2), 2),
                    'resident_before_act_mib': round((res_before - resident_global) / (1024 ** 2), 2),
                    'peak_above_global_resident_mib': round((peak - resident_global) / (1024 ** 2), 2),
                    'local_spike_mib': round((peak - res_before) / (1024 ** 2), 2),
                    'after_above_global_resident_mib': round((after - resident_global) / (1024 ** 2), 2),
                })
                return out
            return _wrapped

        vm.cross_scan_fn = wrap_fn(orig_cs, 'ss2d.CrossScan', stage_idx)
        vm.selective_scan_fn = wrap_fn(orig_ss, 'ss2d.SelectiveScanCuda', stage_idx)
        vm.cross_merge_fn = wrap_fn(orig_cm, 'ss2d.CrossMerge', stage_idx)
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            with torch.autocast('cuda', enabled=False):
                _ = alp.get_features(x)
        finally:
            vm.cross_scan_fn = orig_cs
            vm.selective_scan_fn = orig_ss
            vm.cross_merge_fn = orig_cm
            for h in handles:
                h.remove()

    del alp, x
    _clear_cuda(device)
    return eventos


def cmd_perfil_memoria(args):
    out_dir = Path(args.out_dir)
    device = _preparar_ambiente(args.gpu_id, args.seed)
    _guarda_vram_livre(device, out_dir, 'perfil_memoria_inicio')

    rows = []
    for sz in (672, 1024):
        for sk in ('vmamba_tiny_e3', 'vmamba_tiny_e2_trunc', 'dinov2_s14', 'dinov2_l14', 'convnext_tiny_e3'):
            print(f"[PERFIL-ESTAGIO] {sk} @ {sz} px ...", flush=True)
            evs = _profile_stages_one(sk, sz, device)
            top = max(evs, key=lambda r: r['peak_above_global_resident_mib'])
            print(
                f"  pico_estagio={top['componente']} -> {top['peak_above_global_resident_mib']:.1f} MiB",
                flush=True,
            )
            rows.extend(evs)
        print(f"[PERFIL-SS2D] vmamba_tiny_e2_trunc @ {sz} px ...", flush=True)
        evs_ss2d = _profile_ss2d_subcomponents(sz, device)
        top_s = max(evs_ss2d, key=lambda r: r['peak_above_global_resident_mib'])
        print(
            f"  pico_subcomponente={top_s['componente']} -> {top_s['peak_above_global_resident_mib']:.1f} MiB",
            flush=True,
        )
        rows.extend(evs_ss2d)

    _gravar_csv(out_dir / 'perfil_memoria_ss2d.csv', rows)
    _guarda_vram_livre(device, out_dir, 'perfil_memoria_fim')


# ==============================================================================
# BLOCO 4 — Ablação diagnóstica simétrica com CUDA Graphs (512 e 672 px, batch=1)
# ==============================================================================
@torch.no_grad()
def _bench_cudagraph_one(spec_key: str, size: int, device: torch.device) -> dict:
    spec = ENCODER_SPECS[spec_key]
    _clear_cuda(device)
    with torch.autocast('cuda', enabled=False):
        alp = _construir_por_spec(spec_key, size)
        x_eager = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)

        # 1. Medição eager na mesma instância (paridade simétrica estrita)
        for _ in range(WARMUP_E1):
            _ = alp.get_features(x_eager)
        torch.cuda.synchronize(device)

        starts_e = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
        ends_e = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
        for i in range(REPEATS_E1):
            starts_e[i].record()
            _ = alp.get_features(x_eager)
            ends_e[i].record()
        torch.cuda.synchronize(device)
        t_eager = np.array([starts_e[i].elapsed_time(ends_e[i]) for i in range(REPEATS_E1)], dtype=np.float64)
        eager_med = float(np.median(t_eager))
        eager_p25 = float(np.percentile(t_eager, 25))
        eager_p75 = float(np.percentile(t_eager, 75))

        # 2. Captura torch.cuda.CUDAGraph em stream dedicada
        status = 'OK'
        erro = ''
        graph_med = graph_p25 = graph_p75 = speedup_x = reducao_pct = max_diff = None
        try:
            static_x = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for _ in range(11):
                    static_out = alp.get_features(static_x)
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                static_out = alp.get_features(static_x)
            torch.cuda.synchronize(device)

            # Verificação de equivalência numérica grafo vs. eager em tensor inédito
            x_test = torch.randn(1, 3, size, size, device=device, dtype=torch.float32)
            ref_out = alp.get_features(x_test).detach().clone()
            static_x.copy_(x_test)
            g.replay()
            torch.cuda.synchronize(device)
            max_diff = float((static_out - ref_out).abs().max().item())
            assert max_diff < 1e-4, f'Divergência numérica CUDAGraph vs eager: max_diff={max_diff}'

            for _ in range(WARMUP_E1):
                g.replay()
            torch.cuda.synchronize(device)

            starts_g = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
            ends_g = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS_E1)]
            for i in range(REPEATS_E1):
                starts_g[i].record()
                g.replay()
                ends_g[i].record()
            torch.cuda.synchronize(device)
            t_graph = np.array([starts_g[i].elapsed_time(ends_g[i]) for i in range(REPEATS_E1)], dtype=np.float64)
            graph_med = float(np.median(t_graph))
            graph_p25 = float(np.percentile(t_graph, 25))
            graph_p75 = float(np.percentile(t_graph, 75))
            speedup_x = eager_med / graph_med
            reducao_pct = (eager_med - graph_med) / eager_med * 100.0
            del g, s, static_x, static_out, x_test, ref_out
        except Exception as exc:
            status = 'CAPTURE_FAILED'
            erro = f'{type(exc).__name__}: {exc}'

    rec = {
        'spec_key': spec_key,
        'rotulo': spec['rotulo'],
        'input_size': size,
        'status': status,
        'eager_ms_median': round(eager_med, 4),
        'eager_ms_p25': round(eager_p25, 4),
        'eager_ms_p75': round(eager_p75, 4),
        'graph_ms_median': '' if graph_med is None else round(graph_med, 4),
        'graph_ms_p25': '' if graph_p25 is None else round(graph_p25, 4),
        'graph_ms_p75': '' if graph_p75 is None else round(graph_p75, 4),
        'speedup_eager_over_graph': '' if speedup_x is None else round(speedup_x, 3),
        'reducao_latencia_pct': '' if reducao_pct is None else round(reducao_pct, 2),
        'max_abs_diff_vs_eager': '' if max_diff is None else round(max_diff, 8),
        'erro': erro,
    }
    del alp, x_eager
    _clear_cuda(device)
    return rec


def cmd_cuda_graphs(args):
    out_dir = Path(args.out_dir)
    device = _preparar_ambiente(args.gpu_id, args.seed)
    _guarda_vram_livre(device, out_dir, 'cuda_graphs_inicio')

    specs = [
        'dinov2_s14', 'dinov2_l14',
        'vmamba_tiny_e2_trunc', 'vmamba_tiny_e3',
        'convnext_tiny_e3', 'swin_t_e3', 'mambaout_tiny_e3',
    ]
    rows = []
    for sz in (512, 672):
        for sk in specs:
            print(f"[CUDA-GRAPHS] {sk} @ {sz} px ...", flush=True)
            rec = _bench_cudagraph_one(sk, sz, device)
            rows.append(rec)
            print(
                f"  status={rec['status']} | eager={rec['eager_ms_median']:.3f} ms -> "
                f"graph={rec['graph_ms_median']} ms (speedup={rec['speedup_eager_over_graph']}x, "
                f"max_diff={rec['max_abs_diff_vs_eager']})",
                flush=True,
            )

    _gravar_csv(out_dir / 'cuda_graphs_ablacao.csv', rows)
    _guarda_vram_livre(device, out_dir, 'cuda_graphs_fim')


# ==============================================================================
# BLOCO 5 — E2: Pipeline ponta a ponta em V (145 imgs, S00, CCA=1, passagem única)
# ==============================================================================
def _catalogo_e2() -> list[dict]:
    ckpt_vm = EFT_PAIR_DIR / 'treino_SAM' / 'checkpoint_4000.pt'
    ckpt_cn = RAIZ / 'runs' / 'step03_treino_convnext_tiny_sam_s1234' / 'checkpoint_2000.pt'
    ckpt_sw = RAIZ / 'runs' / 'step03_treino_swin_t_sam_s1234' / 'checkpoint_10000.pt'
    ckpt_mo = RAIZ / 'runs' / 'step03_treino_mambaout_tiny_sam_s1234' / 'checkpoint_7000.pt'
    for p in (ckpt_vm, ckpt_cn, ckpt_sw, ckpt_mo):
        assert p.is_file(), f'Checkpoint adaptado ausente para E2: {p}'

    return [
        # --- R_op = 672 px (14 linhas) ---
        {'e2_id': 'dinov2_l14_672_g48', 'rotulo': 'DINOv2-L congelado (672, g=48)', 'spec_key': 'dinov2_l14',
         'size': 672, 'grade': 48, 'pesos': None, 'ref_id': 'R0146'},
        {'e2_id': 'dinov2_l14_672_g32', 'rotulo': 'DINOv2-L congelado (672, g=32)', 'spec_key': 'dinov2_l14',
         'size': 672, 'grade': 32, 'pesos': None, 'ref_id': 'R0546'},
        {'e2_id': 'dinov2_s14_672_g48', 'rotulo': 'DINOv2-S congelado (672, g=48)', 'spec_key': 'dinov2_s14',
         'size': 672, 'grade': 48, 'pesos': None, 'ref_id': 'R0446'},
        {'e2_id': 'dinov2_s14_672_g32', 'rotulo': 'DINOv2-S congelado (672, g=32)', 'spec_key': 'dinov2_s14',
         'size': 672, 'grade': 32, 'pesos': None, 'ref_id': 'R0566'},
        {'e2_id': 'vmamba_t_eft_672_e3_g32', 'rotulo': 'VMamba-T EFT-SAM p=4000 completo (672, e3/ckpt, g=32)',
         'spec_key': 'vmamba_tiny_e3', 'size': 672, 'grade': 32, 'pesos': ckpt_vm, 'ref_id': None},
        {'e2_id': 'vmamba_t_eft_672_e2_notrunc_g32', 'rotulo': 'VMamba-T EFT-SAM p=4000 s/ trunc. físico (672, e2/sem_norm, g=32)',
         'spec_key': 'vmamba_tiny_e2_notrunc', 'size': 672, 'grade': 32, 'pesos': ckpt_vm, 'ref_id': 'R0186'},
        {'e2_id': 'vmamba_t_eft_672_e2_trunc_g32', 'rotulo': 'VMamba-T EFT-SAM p=4000 truncado e2 (672, e2/sem_norm, g=32)',
         'spec_key': 'vmamba_tiny_e2_trunc', 'size': 672, 'grade': 32, 'pesos': ckpt_vm, 'ref_id': 'R0186'},
        {'e2_id': 'vmamba_t_eft_672_e2_trunc_g42', 'rotulo': 'VMamba-T EFT-SAM p=4000 truncado e2 (672, e2/sem_norm, g=42)',
         'spec_key': 'vmamba_tiny_e2_trunc_g42', 'size': 672, 'grade': 42, 'pesos': ckpt_vm, 'ref_id': 'R0586'},
        {'e2_id': 'convnext_t_eft_672_e3_g32', 'rotulo': 'ConvNeXt-T EFT-SAM p=2000 vencedor (672, e3/ln_unit, g=32)',
         'spec_key': 'convnext_tiny_e3', 'size': 672, 'grade': 32, 'pesos': ckpt_cn, 'ref_id': 'R0702'},
        {'e2_id': 'convnext_t_eft_672_e2_trunc_g32', 'rotulo': 'ConvNeXt-T EFT-SAM p=2000 truncado e2 (672, e2/sem_norm, g=32)',
         'spec_key': 'convnext_tiny_e2_trunc', 'size': 672, 'grade': 32, 'pesos': ckpt_cn, 'ref_id': 'R0687'},
        {'e2_id': 'swin_t_eft_672_e3_g32', 'rotulo': 'Swin-T EFT-SAM p=10000 vencedor (672, e3/ckpt, g=32)',
         'spec_key': 'swin_t_e3', 'size': 672, 'grade': 32, 'pesos': ckpt_sw, 'ref_id': 'R0720'},
        {'e2_id': 'swin_t_eft_672_e2_trunc_g32', 'rotulo': 'Swin-T EFT-SAM p=10000 truncado e2 (672, e2/sem_norm, g=32)',
         'spec_key': 'swin_t_e2_trunc', 'size': 672, 'grade': 32, 'pesos': ckpt_sw, 'ref_id': 'R0710'},
        {'e2_id': 'mambaout_t_eft_672_e3_g32', 'rotulo': 'MambaOut-T EFT-SAM p=7000 vencedor (672, e3/ln_unit, g=32)',
         'spec_key': 'mambaout_tiny_e3', 'size': 672, 'grade': 32, 'pesos': ckpt_mo, 'ref_id': 'R0744'},
        {'e2_id': 'mambaout_t_eft_672_e2_trunc_g32', 'rotulo': 'MambaOut-T EFT-SAM p=7000 truncado e2 (672, e2/sem_norm, g=32)',
         'spec_key': 'mambaout_tiny_e2_trunc', 'size': 672, 'grade': 32, 'pesos': ckpt_mo, 'ref_id': 'R0729'},
        # --- Contraste assintótico 1024 px (3 linhas) ---
        {'e2_id': 'dinov2_l14_1024_g73', 'rotulo': 'DINOv2-L congelado (1024, g=73)', 'spec_key': 'dinov2_l14',
         'size': 1024, 'grade': None, 'pesos': None, 'ref_id': None},
        {'e2_id': 'dinov2_s14_1024_g73', 'rotulo': 'DINOv2-S congelado (1024, g=73)', 'spec_key': 'dinov2_s14',
         'size': 1024, 'grade': None, 'pesos': None, 'ref_id': None},
        {'e2_id': 'vmamba_t_eft_1024_e2_trunc_g32', 'rotulo': 'VMamba-T EFT-SAM p=4000 truncado e2 (1024, e2/sem_norm, g=32)',
         'spec_key': 'vmamba_tiny_e2_trunc', 'size': 1024, 'grade': 32, 'pesos': ckpt_vm, 'ref_id': None},
    ]


@torch.no_grad()
def _bench_e2_row(item: dict, datasets: Datasets, reg_by_id: dict, device: torch.device) -> dict:
    from models.ProtoSAM import ALPNetInput

    semear(42)
    base = _clear_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    alp = _construir_por_spec(item['spec_key'], item['size'], pesos=item['pesos'], grade_override=item['grade'])
    wrapper, protosam = construir_protosam(alp, cca=True)
    torch.cuda.synchronize(device)
    alloc_models = int(torch.cuda.memory_allocated(device))
    vram_pesos_e2_mib = (alloc_models - base) / (1024 ** 2)

    nome_suporte = protocolo.suporte('S00')
    queries = protocolo.nomes('V')
    assert len(queries) == 145 and nome_suporte not in queries
    sup = datasets.amostra(nome_suporte, 'V')
    assert int((sup['label'] > 0.5).sum()) == protocolo.carregar()['suporte_k1_pixels_fg_canvas1024']
    sup_img = sup['image'].unsqueeze(0).to(device, dtype=torch.float32)
    sup_mask = sup['label'].unsqueeze(0).to(device, dtype=torch.float32)

    # Instrumentação de fronteiras sem alterar a matemática e sem dupla chamada de wrapper
    marks = {}
    orig_get_features = alp.get_features
    orig_coarse_call = wrapper.__call__
    orig_predict_sam = protosam.predict_w_points_bbox

    def timed_get_features(imgs_concat):
        torch.cuda.synchronize(device)
        t_a = time.perf_counter()
        out = orig_get_features(imgs_concat)
        torch.cuda.synchronize(device)
        t_b = time.perf_counter()
        marks['enc_s'] = marks.get('enc_s', 0.0) + (t_b - t_a)
        marks['enc_batch'] = int(imgs_concat.shape[0])
        return out

    def timed_predict_sam(*a, **kw):
        torch.cuda.synchronize(device)
        marks['t_sam_start'] = time.perf_counter()
        return orig_predict_sam(*a, **kw)

    alp.get_features = timed_get_features
    protosam.predict_w_points_bbox = timed_predict_sam

    # ProtoSAM chama self.coarse_segmentation_model(coarse_model_input); proxy marca t_alp_end sem alterar wrapper.
    class _TimedCoarseProxy:
        def __init__(self, w):
            self._w = w

        def __call__(self, inp):
            out = orig_coarse_call(inp)
            torch.cuda.synchronize(device)
            marks['t_alp_end'] = time.perf_counter()
            return out

        def __getattr__(self, name):
            return getattr(self._w, name)

    protosam.coarse_segmentation_model = _TimedCoarseProxy(wrapper)

    def _entrada(qry_t):
        return ALPNetInput(
            support_images=[sup_img], support_labels=[sup_mask], query_images=qry_t,
            isval=True, val_wsize=2, show_viz=False, supp_fts=None,
        )

    try:
        with torch.autocast('cuda', enabled=False):
            # Warmup nas 5 primeiras queries de V
            for nome in queries[:WARMUP_E2]:
                a = datasets.amostra(nome, 'V')
                qry = a['image'].unsqueeze(0).to(device, dtype=torch.float32)
                marks.clear()
                _ = protosam(query_image=qry, coarse_model_input=_entrada(qry), degrees_rotate=0)
            torch.cuda.synchronize(device)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            resident_pre_loop = int(torch.cuda.memory_allocated(device))

            enc_ms_list, alp_ms_list, prm_ms_list, sam_ms_list, tot_ms_list = [], [], [], [], []
            dices_sam = []
            n_empty_coarse = 0

            for nome in queries:
                a = datasets.amostra(nome, 'V')
                gt = a['label'].cpu().numpy() > 0.5
                qry = a['image'].unsqueeze(0).to(device, dtype=torch.float32)
                inp = _entrada(qry)
                marks.clear()

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                saida, _scores = protosam(query_image=qry, coarse_model_input=inp, degrees_rotate=0)
                torch.cuda.synchronize(device)
                t_end = time.perf_counter()

                assert marks.get('enc_batch') == 2, f"supp_fts=None deveria concatenar B=2: {marks}"
                t_enc_s = marks['enc_s']
                t_alp_end = marks['t_alp_end']
                ms_enc = t_enc_s * 1000.0
                ms_alp = ((t_alp_end - t0) - t_enc_s) * 1000.0
                if 't_sam_start' in marks:
                    t_sam0 = marks['t_sam_start']
                    ms_prm = (t_sam0 - t_alp_end) * 1000.0
                    ms_sam = (t_end - t_sam0) * 1000.0
                else:
                    n_empty_coarse += 1
                    ms_prm = (t_end - t_alp_end) * 1000.0
                    ms_sam = 0.0
                ms_tot = (t_end - t0) * 1000.0
                assert abs((ms_enc + ms_alp + ms_prm + ms_sam) - ms_tot) < 1e-3

                sam_mask = saida.detach().cpu().numpy().squeeze().astype(bool)
                dices_sam.append(medir(sam_mask, gt)['Dice'])
                enc_ms_list.append(ms_enc)
                alp_ms_list.append(ms_alp)
                prm_ms_list.append(ms_prm)
                sam_ms_list.append(ms_sam)
                tot_ms_list.append(ms_tot)

            peak_loop = int(torch.cuda.max_memory_allocated(device))
    finally:
        alp.get_features = orig_get_features
        protosam.predict_w_points_bbox = orig_predict_sam
        protosam.coarse_segmentation_model = wrapper

    vram_ativacoes_e2_mib = (peak_loop - resident_pre_loop) / (1024 ** 2)
    vram_pico_total_e2_mib = vram_pesos_e2_mib + vram_ativacoes_e2_mib
    dice_sam_mean = float(np.mean(dices_sam))

    ref_id = item['ref_id']
    ref_dice_sam = ''
    delta_ref = ''
    if ref_id is not None:
        ref_dice_sam_f = float(reg_by_id[ref_id]['dice_sam'])
        diff = abs(dice_sam_mean - ref_dice_sam_f)
        assert diff < 1e-4, (
            f"ERRO IDENTIDADE E2 ({item['e2_id']} vs {ref_id}): "
            f"dice_sam={dice_sam_mean:.6f} != ref={ref_dice_sam_f:.6f} (|Δ|={diff:.6f})"
        )
        ref_dice_sam = round(ref_dice_sam_f, 6)
        delta_ref = round(dice_sam_mean - ref_dice_sam_f, 6)

    med_enc = float(np.median(enc_ms_list))
    med_alp = float(np.median(alp_ms_list))
    med_prm = float(np.median(prm_ms_list))
    med_sam = float(np.median(sam_ms_list))
    med_tot = float(np.median(tot_ms_list))

    rec = {
        'e2_id': item['e2_id'],
        'rotulo': item['rotulo'],
        'spec_key': item['spec_key'],
        'input_size': item['size'],
        'grade_alp': alp.descricao['grade'],
        'truncado': int(bool(alp.descricao.get('truncado', False))),
        'pesos_sha256_12': (alp.descricao.get('pesos_sha256') or 'pre_treinado')[:12],
        'n_queries': len(queries),
        'n_empty_coarse': n_empty_coarse,
        'encoder_ms_median': round(med_enc, 3),
        'encoder_ms_iqr': round(float(np.percentile(enc_ms_list, 75) - np.percentile(enc_ms_list, 25)), 3),
        'alp_ms_median': round(med_alp, 3),
        'prompts_cca_ms_median': round(med_prm, 3),
        'sam_h_ms_median': round(med_sam, 3),
        'total_ms_median': round(med_tot, 3),
        'total_ms_p25': round(float(np.percentile(tot_ms_list, 25)), 3),
        'total_ms_p75': round(float(np.percentile(tot_ms_list, 75)), 3),
        'encoder_share_pct': round(100.0 * med_enc / med_tot, 2),
        'sam_h_share_pct': round(100.0 * med_sam / med_tot, 2),
        'encoder_half_if_supp_cached_ms': round(0.5 * med_enc, 3),
        'vram_pesos_e2_mib': round(vram_pesos_e2_mib, 1),
        'vram_ativacoes_e2_mib': round(vram_ativacoes_e2_mib, 1),
        'vram_pico_total_e2_mib': round(vram_pico_total_e2_mib, 1),
        'vram_peak_raw_e2_mib': round(peak_loop / (1024 ** 2), 1),
        'dice_sam_s00_medido': round(dice_sam_mean, 6),
        'ref_registro_id': ref_id or '',
        'ref_dice_sam_s00': ref_dice_sam,
        'delta_dice_sam_vs_ref': delta_ref,
    }
    del alp, wrapper, protosam, sup_img, sup_mask
    _clear_cuda(device)
    return rec


def cmd_e2(args):
    out_dir = Path(args.out_dir)
    device = _preparar_ambiente(args.gpu_id, args.seed)
    _guarda_vram_livre(device, out_dir, 'e2_inicio')

    datasets = Datasets()
    reg_by_id = {r['id']: r for r in registro.ler()}
    cat = _catalogo_e2()

    rows = []
    for idx, item in enumerate(cat, 1):
        print(f"[E2 {idx:02d}/{len(cat):02d}] {item['rotulo']} ...", flush=True)
        rec = _bench_e2_row(item, datasets, reg_by_id, device)
        rows.append(rec)
        print(
            f"  enc={rec['encoder_ms_median']:.2f} ms ({rec['encoder_share_pct']:.1f}%) | "
            f"alp={rec['alp_ms_median']:.2f} | cca/prm={rec['prompts_cca_ms_median']:.2f} | "
            f"SAM-H={rec['sam_h_ms_median']:.2f} ({rec['sam_h_share_pct']:.1f}%) | "
            f"total={rec['total_ms_median']:.2f} ms | VRAM={rec['vram_pico_total_e2_mib']:.1f} MiB | "
            f"DiceSAM={rec['dice_sam_s00_medido']:.6f} (ref={rec['ref_registro_id']}:{rec['ref_dice_sam_s00']})",
            flush=True,
        )

    _gravar_csv(out_dir / 'e2_ponta_a_ponta.csv', rows)
    _guarda_vram_livre(device, out_dir, 'e2_fim')


# ==============================================================================
# BLOCO 6 — Camada 3: Custo offline de adaptação (logs + SAM-AMG 20 imgs + calibração limpa)
# ==============================================================================
def _ler_passos_treino(run_dir: Path) -> dict[int, float]:
    por_passo = {}
    for jf in sorted(run_dir.glob('passos_*.jsonl')):
        for line in jf.read_text(encoding='utf-8').splitlines():
            if line.strip():
                obj = json.loads(line)
                por_passo[int(obj['passo'])] = float(obj['segundos'])
    return por_passo


def _extrair_custo_treino(rotulo: str, modelo: str, pseudomascara: str, run_dir: Path, passo_op: int) -> dict:
    assert run_dir.is_dir(), f'Pasta de treino ausente: {run_dir}'
    concl = ler_json(run_dir / 'concluido.json')
    cfg = ler_json(run_dir / 'config.json')
    por_passo = _ler_passos_treino(run_dir)
    n_total = int(concl['passos'])
    assert len(por_passo) == n_total, (run_dir, len(por_passo), n_total)

    pico_gib = concl.get('pico_memoria_GiB', concl.get('pico_memoria_alocada_GiB'))
    assert pico_gib is not None, f'Chave de pico de memória ausente em {run_dir}/concluido.json'
    pico_gib = float(pico_gib)

    segs_all = [por_passo[i] for i in range(1, n_total + 1)]
    segs_op = [por_passo[i] for i in range(1, min(passo_op, n_total) + 1)]
    med_s = statistics.median(segs_all)
    janelas = [
        statistics.median(segs_all[k * 1000:(k + 1) * 1000])
        for k in range(n_total // 1000)
    ]
    razao_1k = max(janelas) / max(min(janelas), 1e-9) if janelas else 1.0

    gpu = (
        cfg.get('ambiente', {}).get('gpu')
        or cfg.get('ambiente', {}).get('gpu_driver', '').split(',')[0]
    )
    return {
        'etapa': 'treino_eft',
        'rotulo': rotulo,
        'modelo': modelo,
        'pseudomascara': pseudomascara,
        'pasta_origem': run_dir.name,
        'gpu': gpu,
        'passo_operacional': passo_op,
        'passos_totais_log': n_total,
        'tempo_ate_passo_op_min': round(sum(segs_op) / 60.0, 2),
        'tempo_triagem_total_min': round(sum(segs_all) / 60.0, 2),
        'mediana_s_por_passo_log': round(med_s, 4),
        'razao_janelas_1k': round(razao_1k, 4),
        'pico_vram_gib': round(pico_gib, 4),
        'pico_vram_mib': round(pico_gib * 1024.0, 1),
        'mediana_s_por_passo_calib_livre': '',
        'pico_vram_calib_livre_mib': '',
        'observacao': '',
    }


def _inspecionar_json_historico(pasta: Path) -> dict:
    out = {'pasta': str(pasta), 'existe': pasta.is_dir(), 'arquivos': {}}
    if not pasta.is_dir():
        return out
    for fname in ('config.json', 'concluido.json', 'resumo.json'):
        p = pasta / fname
        if p.is_file():
            try:
                out['arquivos'][fname] = ler_json(p)
            except Exception as exc:
                out['arquivos'][fname] = {'erro_leitura': str(exc)}
    return out


def _extrair_tempo_historico_min(meta: dict) -> tuple[float | None, float | None, str]:
    """Extrai defensivamente tempo (min) e pico VRAM (GiB) de concluido.json/resumo.json antigos (Lição N)."""
    tempo_min = None
    pico_gib = None
    notas = []
    for fname, d in meta.get('arquivos', {}).items():
        if not isinstance(d, dict):
            continue
        for k in ('minutos', 'tempo_min', 'duracao_min', 'elapsed_min'):
            if k in d and isinstance(d[k], (int, float)):
                tempo_min = float(d[k])
                notas.append(f'{fname}:{k}')
        for k in ('segundos', 'tempo_s', 'tempo_segundos', 'duracao_s', 'duracao_segundos', 'elapsed_s'):
            if tempo_min is None and k in d and isinstance(d[k], (int, float)):
                tempo_min = float(d[k]) / 60.0
                notas.append(f'{fname}:{k}/60')
        for k in ('pico_memoria_GiB', 'pico_memoria_alocada_GiB', 'pico_vram_gib'):
            if k in d and isinstance(d[k], (int, float)):
                pico_gib = float(d[k])
                notas.append(f'{fname}:{k}')
    return tempo_min, pico_gib, ','.join(notas)


@torch.no_grad()
def _medir_amostra_sam_amg(device: torch.device, meta_amg: dict, n_warmup: int = 3, n_timed: int = 20) -> dict:
    """Cronometra SAM-AMG (SAM-H, 512x512) em 20 imagens únicas do pool EFT (zero imagem de V ou T*)."""
    from models.segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    plano = ler_json(PLANO_SAM_DIR / 'planos.json')['treino']
    nomes_bloqueados = set(protocolo.nomes('V'))
    for cj in protocolo.TRAVADOS:
        nomes_bloqueados.update(protocolo.nomes(cj))

    vistos = set()
    amostras = []
    for item in plano:
        p_img = Path(item['imagem'])
        if p_img.name in vistos or p_img.name in nomes_bloqueados:
            continue
        assert sha256(p_img) == item['imagem_sha256']
        vistos.add(p_img.name)
        amostras.append(p_img)
        if len(amostras) >= n_warmup + n_timed:
            break
    assert len(amostras) == n_warmup + n_timed

    # Recupera hiperparâmetros do AMG de dados_SAM_EFT512/config.json quando presentes (Checklist E)
    cfg_hist = meta_amg.get('arquivos', {}).get('config.json', {})
    sig_params = set(inspect.signature(SamAutomaticMaskGenerator.__init__).parameters) - {'self', 'model'}
    amg_kwargs = {}
    if isinstance(cfg_hist, dict):
        candidatos = [cfg_hist] + [v for v in cfg_hist.values() if isinstance(v, dict)]
        for sub in candidatos:
            for k, v in sub.items():
                if k in sig_params and v is not None and k not in amg_kwargs:
                    amg_kwargs[k] = v

    ckpt = RAIZ / 'pretrained_model' / 'sam_vit_h.pth'
    base = _clear_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.autocast('cuda', enabled=False):
        sam = sam_model_registry['vit_h'](checkpoint=str(ckpt)).to(device, dtype=torch.float32).eval()
        sam.requires_grad_(False)
        torch.cuda.synchronize(device)
        alloc_model = int(torch.cuda.memory_allocated(device))
        vram_weights_mib = (alloc_model - base) / (1024 ** 2)
        amg = SamAutomaticMaskGenerator(sam, **amg_kwargs)

        def _prep_512(p: Path) -> np.ndarray:
            with Image.open(p) as im:
                return np.array(im.convert('RGB').resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)

        for p in amostras[:n_warmup]:
            _ = amg.generate(_prep_512(p))
        torch.cuda.synchronize(device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        resident = int(torch.cuda.memory_allocated(device))
        tempos_s = []
        n_masks = []
        for p in amostras[n_warmup:]:
            rgb = _prep_512(p)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            masks = amg.generate(rgb)
            torch.cuda.synchronize(device)
            tempos_s.append(time.perf_counter() - t0)
            n_masks.append(len(masks))
        peak = int(torch.cuda.max_memory_allocated(device))

    vram_act_mib = (peak - resident) / (1024 ** 2)
    vram_tot_mib = vram_weights_mib + vram_act_mib
    med_s = float(statistics.median(tempos_s))
    mean_s = float(statistics.fmean(tempos_s))

    del amg, sam
    _clear_cuda(device)
    return {
        'n_amostra_medida': n_timed,
        'amg_kwargs_usados': amg_kwargs,
        'mediana_s_por_img': round(med_s, 4),
        'media_s_por_img': round(mean_s, 4),
        'extrapolado_1304_imgs_min_mediana': round(med_s * 1304.0 / 60.0, 2),
        'extrapolado_1304_imgs_min_media': round(mean_s * 1304.0 / 60.0, 2),
        'media_mascaras_por_img': round(float(statistics.fmean(n_masks)), 1),
        'vram_weights_mib': round(vram_weights_mib, 1),
        'vram_activation_mib': round(vram_act_mib, 1),
        'vram_total_mib': round(vram_tot_mib, 1),
        'vram_total_gib': round(vram_tot_mib / 1024.0, 4),
    }


def _calibrar_treino_35_passos_gpu_livre(modelo: str, device: torch.device) -> tuple[float, float]:
    """Roda 35 passos (5 warmup + 30 medidos) em pasta temporária /tmp (apagada em finally) com GPU >= 22 GiB."""
    from protovm import eft_regioes

    _clear_cuda(device)
    base = int(torch.cuda.memory_allocated(device))
    tmp_dir = Path(tempfile.mkdtemp(prefix=f'step05_calib_{modelo}_'))
    try:
        cfg = {
            'nome': f'calib_step05_{modelo}',
            'modelo': modelo,
            'plano': str(PLANO_SAM_DIR),
            'passos': 10000,
            'lr': 1e-5,
            'weight_decay': 0.01,
            'semente': 1234,
            'salvar_a_cada': 1000,
            'checkpoints': [10000],
        }
        if not modelo.startswith('dinov2'):
            cfg.update({'estagio': 3, 'norm': 'checkpoint', 'grade': 32})

        torch.cuda.reset_peak_memory_stats(device)
        eft_regioes.treinar(cfg, pasta=tmp_dir, max_passos=35)
        torch.cuda.synchronize(device)
        peak_mib = (int(torch.cuda.max_memory_allocated(device)) - base) / (1024 ** 2)
        por_passo = _ler_passos_treino(tmp_dir)
        segs_30 = [por_passo[i] for i in range(6, 36)]
        med_s = float(statistics.median(segs_30))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _clear_cuda(device)
    return round(med_s, 4), round(peak_mib, 1)


def cmd_custo_offline(args):
    out_dir = Path(args.out_dir)
    device = _preparar_ambiente(args.gpu_id, args.seed)
    _guarda_vram_livre(device, out_dir, 'custo_offline_inicio')

    meta_amg = _inspecionar_json_historico(DADOS_SAM_AMG_DIR)
    meta_sp = _inspecionar_json_historico(DADOS_SP256_DIR)
    gravar_json(out_dir / 'historico_propostas_meta.json', {'sam_amg': meta_amg, 'sp256': meta_sp})

    t_amg_hist, pico_amg_hist, fonte_amg = _extrair_tempo_historico_min(meta_amg)
    t_sp_hist, _, fonte_sp = _extrair_tempo_historico_min(meta_sp)

    print('[CUSTO-OFFLINE] Medindo amostra limpa de 20 imagens do pool EFT no SAM-AMG (512x512) ...', flush=True)
    amg_sample = _medir_amostra_sam_amg(device, meta_amg, n_warmup=3, n_timed=20)
    gravar_json(out_dir / 'sam_amg_amostra20.json', amg_sample)
    print(f'  SAM-AMG amostra 20 imgs: {amg_sample}', flush=True)

    # Calibração limpa de 35 passos com GPU >= 22 GiB livres (descontamina referência STEP 03 de 19,19 GiB)
    calib = {}
    for m in ('vmamba_tiny', 'convnext_tiny', 'swin_t', 'mambaout_tiny', 'dinov2_s14'):
        print(f'[CUSTO-OFFLINE] Calibração limpa 35 passos em /tmp: {m} ...', flush=True)
        calib[m] = _calibrar_treino_35_passos_gpu_livre(m, device)
        print(f'  {m}: med={calib[m][0]:.4f} s/passo | pico={calib[m][1]:.1f} MiB', flush=True)

    rows = [
        {
            'etapa': 'referencia_congelada',
            'rotulo': 'DINOv2-L / DINOv2-S congelados (training-free)',
            'modelo': 'dinov2_l14 / dinov2_s14',
            'pseudomascara': 'nenhuma',
            'pasta_origem': 'pretrained_model',
            'gpu': 'NVIDIA GeForce RTX 5090 Laptop GPU',
            'passo_operacional': 0,
            'passos_totais_log': 0,
            'tempo_ate_passo_op_min': 0.0,
            'tempo_triagem_total_min': 0.0,
            'mediana_s_por_passo_log': 0.0,
            'razao_janelas_1k': '',
            'pico_vram_gib': 0.0,
            'pico_vram_mib': 0.0,
            'mediana_s_por_passo_calib_livre': '',
            'pico_vram_calib_livre_mib': '',
            'observacao': 'Zero custo offline de propostas ou treino EFT.',
        },
        {
            'etapa': 'propostas_offline',
            'rotulo': 'Geração de propostas SAM-AMG (1.304 imgs, 512 px -> 1.231 úteis)',
            'modelo': 'sam_vit_h (AMG)',
            'pseudomascara': 'SAM-AMG',
            'pasta_origem': DADOS_SAM_AMG_DIR.name,
            'gpu': 'NVIDIA GeForce RTX 5090 Laptop GPU',
            'passo_operacional': 1304,
            'passos_totais_log': 1304,
            'tempo_ate_passo_op_min': round(t_amg_hist, 2) if t_amg_hist is not None else 51.6,
            'tempo_triagem_total_min': amg_sample['extrapolado_1304_imgs_min_mediana'],
            'mediana_s_por_passo_log': amg_sample['mediana_s_por_img'],
            'razao_janelas_1k': '',
            'pico_vram_gib': round(pico_amg_hist, 4) if pico_amg_hist is not None else amg_sample['vram_total_gib'],
            'pico_vram_mib': round(pico_amg_hist * 1024.0, 1) if pico_amg_hist is not None else amg_sample['vram_total_mib'],
            'mediana_s_por_passo_calib_livre': amg_sample['mediana_s_por_img'],
            'pico_vram_calib_livre_mib': amg_sample['vram_total_mib'],
            'observacao': (
                f"Tempo log histórico ({fonte_amg or 'hipoteses_v1.md:51.6m'}); "
                f"amostra 20 imgs: {amg_sample['mediana_s_por_img']:.3f}s/img "
                f"(×1304 = {amg_sample['extrapolado_1304_imgs_min_mediana']:.1f} min), "
                f"VRAM pesos={amg_sample['vram_weights_mib']:.0f} + ativ={amg_sample['vram_activation_mib']:.0f} MiB."
            ),
        },
        {
            'etapa': 'propostas_offline_sp',
            'rotulo': 'Superpixels de Felzenszwalb em CPU (1.304 imgs, 256 px -> 1.231 úteis)',
            'modelo': 'CPU (Felzenszwalb)',
            'pseudomascara': 'SP256',
            'pasta_origem': DADOS_SP256_DIR.name,
            'gpu': 'CPU (0 GiB VRAM)',
            'passo_operacional': 1304,
            'passos_totais_log': 1304,
            'tempo_ate_passo_op_min': round(t_sp_hist, 2) if t_sp_hist is not None else '',
            'tempo_triagem_total_min': round(t_sp_hist, 2) if t_sp_hist is not None else '',
            'mediana_s_por_passo_log': '',
            'razao_janelas_1k': '',
            'pico_vram_gib': 0.0,
            'pico_vram_mib': 0.0,
            'mediana_s_por_passo_calib_livre': '',
            'pico_vram_calib_livre_mib': 0.0,
            'observacao': f"Extração em CPU ({fonte_sp or 'sem GPU'}); zero VRAM de propostas.",
        },
    ]

    treinos_spec = [
        ('VMamba-T EFT-SAM s1234 (10k)', 'vmamba_tiny', 'SAM-AMG', EFT_PAIR_DIR / 'treino_SAM', 4000,
         'Ponto operacional congelado p=4000 (out/2026).'),
        ('VMamba-T EFT-SAM s2026 (4k)', 'vmamba_tiny', 'SAM-AMG', RAIZ / 'runs' / '20261130_treino_vmamba_tiny_sam_s2026', 4000,
         'Semente extra s2026 treinada direto até p=4000.'),
        ('VMamba-T EFT-SAM s3037 (4k)', 'vmamba_tiny', 'SAM-AMG', RAIZ / 'runs' / '20261130_treino_vmamba_tiny_sam_s3037', 4000,
         'Semente extra s3037 treinada direto até p=4000.'),
        ('ConvNeXt-T EFT-SAM s1234 (10k)', 'convnext_tiny', 'SAM-AMG', RAIZ / 'runs' / 'step03_treino_convnext_tiny_sam_s1234', 2000,
         'STEP 03 rodou com 19,19 GiB livres; ver colunas calib_livre (>=22 GiB).'),
        ('Swin-T EFT-SAM s1234 (10k)', 'swin_t', 'SAM-AMG', RAIZ / 'runs' / 'step03_treino_swin_t_sam_s1234', 10000,
         'STEP 03 rodou com 19,19 GiB livres; ver colunas calib_livre (>=22 GiB).'),
        ('MambaOut-T EFT-SAM s1234 (10k)', 'mambaout_tiny', 'SAM-AMG', RAIZ / 'runs' / 'step03_treino_mambaout_tiny_sam_s1234', 7000,
         'STEP 03 (19,19 GiB livres); comparar com s2026/s3037 (23,15 GiB livres).'),
        ('MambaOut-T EFT-SAM s2026 (10k, GPU livre)', 'mambaout_tiny', 'SAM-AMG', RAIZ / 'runs' / 'step04b_treino_mambaout_tiny_sam_s2026', 7000,
         'STEP 04b com 23,15 GiB livres (custo_contaminado=False).'),
        ('MambaOut-T EFT-SAM s3037 (10k, GPU livre)', 'mambaout_tiny', 'SAM-AMG', RAIZ / 'runs' / 'step04b_treino_mambaout_tiny_sam_s3037', 7000,
         'STEP 04b com 23,15 GiB livres (custo_contaminado=False).'),
        ('DINOv2-S EFT-SAM s1234 (Exp. 15, 10k)', 'dinov2_s14', 'SAM-AMG', RAIZ / 'runs' / '20261111T154719Z_treino_dinov2_s14_sam', 10000,
         'Exp. 15 (p*=10000 selecionado em S00).'),
        ('DINOv2-L EFT-SAM s1234 (Exp. 15, 10k)', 'dinov2_l14', 'SAM-AMG', RAIZ / 'runs' / '20261111T170825Z_treino_dinov2_l14_sam', 10000,
         'Exp. 15 (p*=10000 selecionado em S00).'),
        ('VMamba-T EFT-SP s1234 (contraste SP256, 10k)', 'vmamba_tiny', 'SP256', EFT_PAIR_DIR / 'treino_SP256', 1000,
         'Contraste descritivo EFT-SP (p*=1000 em E15b; zero GPU nas propostas, -8 a -10 p.p. Dice).'),
    ]

    for rotulo, mod, pm, rdir, p_op, obs in treinos_spec:
        rec = _extrair_custo_treino(rotulo, mod, pm, rdir, p_op)
        if mod in calib:
            rec['mediana_s_por_passo_calib_livre'] = calib[mod][0]
            rec['pico_vram_calib_livre_mib'] = calib[mod][1]
        rec['observacao'] = obs
        rows.append(rec)

    _gravar_csv(out_dir / 'custo_offline_adaptacao.csv', rows)
    _guarda_vram_livre(device, out_dir, 'custo_offline_fim')


# ==============================================================================
# BLOCO 7 — Geração programática das tabelas Markdown e do veredito binário H2
# ==============================================================================
def _calcular_r_cruz(e1_rows: list[dict], cand_key: str, campo: str) -> int | None:
    """Menor resolução R a partir da qual cand <= 0,90 * dinov2_s14 (e permanece <= 0,90 até 1024 px)."""
    by = {(r['spec_key'], int(r['input_size'])): float(r[campo]) for r in e1_rows}
    for idx, sz in enumerate(SIZES_E1):
        ok_here_and_above = all(
            by[(cand_key, s2)] <= 0.90 * by[('dinov2_s14', s2)]
            for s2 in SIZES_E1[idx:]
        )
        if ok_here_and_above:
            return sz
    return None


def cmd_gerar_tabelas_e_resumo(args):
    out_dir = Path(args.out_dir)
    e1 = _ler_csv(out_dir / 'e1_encoder_isolado.csv')
    e1_rep = _ler_csv(out_dir / 'e1_repeticao_672.csv')
    e1b = _ler_csv(out_dir / 'e1b_launchbound_672.csv')
    perf = _ler_csv(out_dir / 'perfil_memoria_ss2d.csv')
    cg = _ler_csv(out_dir / 'cuda_graphs_ablacao.csv')
    e2 = _ler_csv(out_dir / 'e2_ponta_a_ponta.csv')
    off = _ler_csv(out_dir / 'custo_offline_adaptacao.csv')
    diag_cudnn = ler_json(out_dir / 'e1_diag_cudnn_tf32_672.json')
    estabilidade = ler_json(out_dir / 'e1_estabilidade_672.json')
    sdpa_info = ler_json(out_dir / 'sdpa_backend_dinov2_s_672.json')
    amg_sample = ler_json(out_dir / 'sam_amg_amostra20.json')

    guards = [
        json.loads(line)
        for line in (out_dir / 'vram_guards.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    min_free_seen = min(float(g['vram_free_gib']) for g in guards)
    assert min_free_seen >= MIN_VRAM_FREE_GIB, f'VRAM guard violado em algum bloco: {min_free_seen}'

    # --- Veredito binário estrito de H2 em R_op = 672 px ---
    by_e1 = {(r['spec_key'], int(r['input_size'])): r for r in e1}
    ref_s = by_e1[('dinov2_s14', 672)]
    lat_ref = float(ref_s['latency_ms_median'])
    vram_ref = float(ref_s['vram_total_mib'])

    aval_h2 = {}
    for cand in ('vmamba_tiny_e3', 'vmamba_tiny_e2_trunc'):
        rc = by_e1[(cand, 672)]
        lat_c = float(rc['latency_ms_median'])
        vram_c = float(rc['vram_total_mib'])
        red_lat = (lat_ref - lat_c) / lat_ref * 100.0
        red_vram = (vram_ref - vram_c) / vram_ref * 100.0
        passa_lat = lat_c <= 0.90 * lat_ref
        passa_vram = vram_c <= 0.90 * vram_ref
        aval_h2[cand] = {
            'latency_ms_median': lat_c,
            'reducao_latencia_vs_dinov2_s_pct': round(red_lat, 2),
            'passa_eixo_latencia_10pct': passa_lat,
            'vram_weights_mib': float(rc['vram_weights_mib']),
            'vram_activation_mib': float(rc['vram_activation_mib']),
            'vram_total_mib': vram_c,
            'reducao_vram_total_vs_dinov2_s_pct': round(red_vram, 2),
            'passa_eixo_vram_total_10pct': passa_vram,
            'passa_ambos_eixos': bool(passa_lat and passa_vram),
            'r_cruz_latencia_px': _calcular_r_cruz(e1, cand, 'latency_ms_median'),
            'r_cruz_vram_total_px': _calcular_r_cruz(e1, cand, 'vram_total_mib'),
        }

    h2_corroborada = any(v['passa_ambos_eixos'] for v in aval_h2.values())
    veredito_h2 = 'CORROBORADA' if h2_corroborada else 'REJEITADA'

    amb = dict(ambiente())
    amb['sdpa_flags'] = sdpa_info.get('flags_sdpa_pytorch', {})
    amb['dinov2_s_672_backend_atencao_efetivo'] = sdpa_info.get('backend_atencao_efetivo_dinov2_s_672_fp32', '')

    resumo = {
        'experimento': 'E13_custo_h2',
        'definicao_ponto_medido_e1': 'encoder isolado = alp.get_features (inclui interpolacao de entrada, encoder e interpolacao para a grade do ALP, simetricamente em todos os modelos)',
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'git': git_commit(),
        'ambiente': amb,
        'atencao_dinov2_s_672_detalhe_A2': sdpa_info,
        'vram_min_free_gib_em_toda_bateria': min_free_seen,
        'n_vram_guards': len(guards),
        'referencia_dinov2_s_672': {
            'latency_ms_median': lat_ref,
            'vram_weights_mib': float(ref_s['vram_weights_mib']),
            'vram_activation_mib': float(ref_s['vram_activation_mib']),
            'vram_total_mib': vram_ref,
            'limiar_max_latencia_ms_10pct': round(0.90 * lat_ref, 4),
            'limiar_max_vram_total_mib_10pct': round(0.90 * vram_ref, 2),
        },
        'candidatos_vmamba_672': aval_h2,
        'veredito_binario_oficial_H2': veredito_h2,
        'estabilidade_2a_passada_invertida_672_A1': estabilidade,
        'diagnostico_cudnn_tf32_672': diag_cudnn,
        'sam_amg_amostra20': amg_sample,
    }
    gravar_json(out_dir / 'resumo_veredito_h2.json', resumo)

    # 1. tabela_e1_672.md
    e1_672 = [r for r in e1 if int(r['input_size']) == 672] + [r for r in e1 if r['spec_key'] == 'sam_h_image_encoder']
    der = estabilidade.get('derivas_relativas_por_celula', {})
    lines_672 = [
        '# Exp. 13 (`E1`) — Custo do Encoder Isolado (`alp.get_features`) em `R_op = 672 px` (`batch = 1`, PyTorch *eager* `fp32`) e Veredito Oficial de `H2`',
        '',
        'Gerado automaticamente de `e1_encoder_isolado.csv` e `e1_repeticao_672.csv`; não edite à mão.',
        '',
        '> **Definição simétrica do ponto medido:** `encoder isolado = alp.get_features` (inclui interpolação da entrada, *forward* do encoder e interpolação para a `Grade do ALP`, de forma idêntica para todos os modelos).',
        '',
        f'- **Veredito binário oficial de `H2` (1ª passada, `protocolo/hipoteses_v1.md` §3.H2):** **`{veredito_h2}`** *(2ª passada em ordem invertida `A1`: `{estabilidade.get("veredito_checagem_passada_2")}`, concordam: `{estabilidade.get("vereditos_concordam")}`)*',
        f"  - Backend de atenção observado no `DINOv2-S @ 672 px` (`A2`): `{sdpa_info.get('backend_atencao_efetivo_dinov2_s_672_fp32')}` (`flags={sdpa_info.get('flags_sdpa_pytorch')}`).",
        f"  - Referência `DINOv2-S @ 672 px`: latência `{lat_ref:.3f} ms` (limiar `-10%` `<= {0.90 * lat_ref:.3f} ms`) | `Pico de VRAM total` `{vram_ref:.1f} MiB` (limiar `-10%` `<= {0.90 * vram_ref:.1f} MiB`).",
        f"  - `VMamba-T completo (e3)`: `{aval_h2['vmamba_tiny_e3']['latency_ms_median']:.3f} ms` (`{aval_h2['vmamba_tiny_e3']['reducao_latencia_vs_dinov2_s_pct']:+.2f}%`, passa latência: `{aval_h2['vmamba_tiny_e3']['passa_eixo_latencia_10pct']}`) | `{aval_h2['vmamba_tiny_e3']['vram_total_mib']:.1f} MiB` (`{aval_h2['vmamba_tiny_e3']['reducao_vram_total_vs_dinov2_s_pct']:+.2f}%`, passa VRAM: `{aval_h2['vmamba_tiny_e3']['passa_eixo_vram_total_10pct']}`) | `R_cruz` latência: `{aval_h2['vmamba_tiny_e3']['r_cruz_latencia_px'] or '>1024'} px`, `R_cruz` VRAM: `{aval_h2['vmamba_tiny_e3']['r_cruz_vram_total_px'] or '>1024'} px`.",
        f"  - `VMamba-T truncado e2`: `{aval_h2['vmamba_tiny_e2_trunc']['latency_ms_median']:.3f} ms` (`{aval_h2['vmamba_tiny_e2_trunc']['reducao_latencia_vs_dinov2_s_pct']:+.2f}%`, passa latência: `{aval_h2['vmamba_tiny_e2_trunc']['passa_eixo_latencia_10pct']}`) | `{aval_h2['vmamba_tiny_e2_trunc']['vram_total_mib']:.1f} MiB` (`{aval_h2['vmamba_tiny_e2_trunc']['reducao_vram_total_vs_dinov2_s_pct']:+.2f}%`, passa VRAM: `{aval_h2['vmamba_tiny_e2_trunc']['passa_eixo_vram_total_10pct']}`) | `R_cruz` latência: `{aval_h2['vmamba_tiny_e2_trunc']['r_cruz_latencia_px'] or '>1024'} px`, `R_cruz` VRAM: `{aval_h2['vmamba_tiny_e2_trunc']['r_cruz_vram_total_px'] or '>1024'} px`.",
        '',
        '| Configuração | Res. | Params (M) | Grade nativa → ALP | GFLOPs | Latência mediana [p25–p75] (ms) | VRAM pesos (MiB) | VRAM ativações (MiB) | Pico de VRAM total (MiB) | Δ lat. vs DINOv2-S | Δ VRAM total vs DINOv2-S |',
        '|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    for r in e1_672:
        lat = float(r['latency_ms_median'])
        vt = float(r['vram_total_mib'])
        d_lat = f"{(lat - lat_ref) / lat_ref * 100.0:+.1f}%" if int(r['input_size']) == 672 else '—'
        d_vt = f"{(vt - vram_ref) / vram_ref * 100.0:+.1f}%" if int(r['input_size']) == 672 else '—'
        lines_672.append(
            f"| {r['rotulo']} | {r['input_size']} | {float(r['encoder_params_M']):.2f} | "
            f"`{r['tokens_real']}² → {r['feature_hw_alp']}²` | {float(r['gflops']):.3f} | "
            f"{lat:.3f} [{float(r['latency_ms_p25']):.3f}–{float(r['latency_ms_p75']):.3f}] | "
            f"{float(r['vram_weights_mib']):.1f} | {float(r['vram_activation_mib']):.1f} | "
            f"**{vt:.1f}** | {d_lat} | {d_vt} |"
        )
    lines_672.extend([
        '',
        '## Checagem de Estabilidade Térmica (`A1` — 2ª Passada em Ordem Invertida em `672 px`)',
        '',
        '| Célula (`672 px`) | Ordem 2ª passada | Latência 1ª passada (ms) | Latência 2ª passada (ms) | Deriva rel. latência (%) | VRAM total 1ª (MiB) | VRAM total 2ª (MiB) | Deriva rel. VRAM (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for r2 in e1_rep:
        sk = r2['spec_key']
        d_sk = der.get(sk, {})
        lines_672.append(
            f"| {r2['rotulo']} | {r2.get('ordem_na_passada', '')} | "
            f"{float(d_sk.get('lat_passada1_ms', 0.0)):.3f} | {float(r2['latency_ms_median']):.3f} | "
            f"{float(d_sk.get('deriva_relativa_latencia_pct', 0.0)):+.2f}% | "
            f"{float(d_sk.get('vram_total_passada1_mib', 0.0)):.1f} | {float(r2['vram_total_mib']):.1f} | "
            f"{float(d_sk.get('deriva_relativa_vram_total_pct', 0.0)):+.2f}% |"
        )
    (out_dir / 'tabela_e1_672.md').write_text('\n'.join(lines_672) + '\n', encoding='utf-8')

    # 2. tabela_e1_varredura.md
    lines_sw = [
        '# Exp. 13 (`E1`) — Varredura Completa de Resoluções `{256..1024} px` (`batch = 1`, *eager* `fp32`)',
        '',
        'Gerado automaticamente de `e1_encoder_isolado.csv`; não edite à mão.',
        '',
        '| Configuração | Res. (px) | Grade nativa → ALP | GFLOPs | Latência med. [p25–p75] (ms) | FPS | VRAM pesos (MiB) | VRAM ativ. (MiB) | Pico VRAM total (MiB) |',
        '|---|---:|---|---:|---|---:|---:|---:|---:|',
    ]
    for r in e1:
        lines_sw.append(
            f"| {r['rotulo']} | {r['input_size']} | `{r['tokens_real']}² → {r['feature_hw_alp']}²` | "
            f"{float(r['gflops']):.3f} | {float(r['latency_ms_median']):.3f} "
            f"[{float(r['latency_ms_p25']):.3f}–{float(r['latency_ms_p75']):.3f}] | "
            f"{float(r['throughput_fps']):.1f} | {float(r['vram_weights_mib']):.1f} | "
            f"{float(r['vram_activation_mib']):.1f} | {float(r['vram_total_mib']):.1f} |"
        )
    (out_dir / 'tabela_e1_varredura.md').write_text('\n'.join(lines_sw) + '\n', encoding='utf-8')

    # 3. tabela_e2_ponta_a_ponta.md
    lines_e2 = [
        '# Exp. 13 (`E2`) — Custo Ponta a Ponta em Passagem Única sobre `V` (`145` imagens, `S00`, `CCA=1`, `supp_fts=None`)',
        '',
        'Gerado automaticamente de `e2_ponta_a_ponta.csv`; não edite à mão.',
        '',
        '> **Nota sobre `supp_fts=None`:** no código oficial do `ProtoSAM`, `ALPNetInput(..., supp_fts=None)` reextrai o mapa do suporte junto à query (`B=2` em `get_features`). Pré-computar `supp_fts` reduziria a coluna `Encoder (ms)` pela metade (coluna `0,5×Enc`), sem alterar o gargalo dominante do `SAM-Refinador` (`SAM-H`, `1024 px`).',
        '',
        '| Configuração | Res. | Grade ALP | Encoder (ms) | `0,5×Enc` (ms) | ALP (ms) | Prompts/CCA (ms) | SAM-H (ms) | Total med. [p25–p75] (ms) | % Enc. | % SAM-H | Pico VRAM total (pesos+ativ, MiB) | `Dice SAM` (`S00` / ref.) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|',
    ]
    for r in e2:
        ref_str = f"{float(r['dice_sam_s00_medido']):.4f}"
        if r['ref_registro_id']:
            ref_str += f" (`{r['ref_registro_id']}`)"
        lines_e2.append(
            f"| {r['rotulo']} | {r['input_size']} | `{r['grade_alp']}²` | "
            f"{float(r['encoder_ms_median']):.2f} | {float(r['encoder_half_if_supp_cached_ms']):.2f} | "
            f"{float(r['alp_ms_median']):.2f} | {float(r['prompts_cca_ms_median']):.2f} | "
            f"{float(r['sam_h_ms_median']):.2f} | **{float(r['total_ms_median']):.2f}** "
            f"[{float(r['total_ms_p25']):.2f}–{float(r['total_ms_p75']):.2f}] | "
            f"{float(r['encoder_share_pct']):.1f}% | {float(r['sam_h_share_pct']):.1f}% | "
            f"{float(r['vram_pico_total_e2_mib']):.1f} ({float(r['vram_pesos_e2_mib']):.0f}+{float(r['vram_ativacoes_e2_mib']):.0f}) | "
            f"{ref_str} |"
        )
    (out_dir / 'tabela_e2_ponta_a_ponta.md').write_text('\n'.join(lines_e2) + '\n', encoding='utf-8')

    # 4. tabela_custo_offline.md
    lines_off = [
        '# Exp. 13 (Camada 3) — `Custo offline de adaptação` na `RTX 5090 Laptop GPU (24 GB)`',
        '',
        'Gerado automaticamente de `custo_offline_adaptacao.csv`; não edite à mão.',
        '',
        '| Etapa / Configuração | Pseudo-máscara | Passo op. (`p*`) | Tempo até `p*` (min) | Tempo 10k / total (min) | Mediana log (`s/p`) | Pico VRAM log (GiB / MiB) | Calib. GPU livre ≥22 GiB (`s/p` / MiB) | Observação |',
        '|---|---|---:|---:|---:|---:|---|---|---|',
    ]
    for r in off:
        cal_str = '—'
        if r['mediana_s_por_passo_calib_livre'] != '':
            cal_str = f"{float(r['mediana_s_por_passo_calib_livre']):.4f} s / {float(r['pico_vram_calib_livre_mib']):.0f} MiB"
        t_op = f"{float(r['tempo_ate_passo_op_min']):.2f}" if r['tempo_ate_passo_op_min'] != '' else '—'
        t_tot = f"{float(r['tempo_triagem_total_min']):.2f}" if r['tempo_triagem_total_min'] != '' else '—'
        med_l = f"{float(r['mediana_s_por_passo_log']):.4f}" if r['mediana_s_por_passo_log'] != '' else '—'
        lines_off.append(
            f"| {r['rotulo']} | {r['pseudomascara']} | {r['passo_operacional']} | {t_op} | {t_tot} | "
            f"{med_l} | {float(r['pico_vram_gib']):.3f} GiB ({float(r['pico_vram_mib']):.0f} MiB) | "
            f"{cal_str} | {r['observacao']} |"
        )
    (out_dir / 'tabela_custo_offline.md').write_text('\n'.join(lines_off) + '\n', encoding='utf-8')

    # 5. tabela_e1b_launchbound_672.md
    lines_1b = [
        '# Exp. 13 (`E1b`) — Diagnóstico `Regime limitado por lançamento (launch-bound)` em `R_op = 672 px`',
        '',
        'Gerado automaticamente de `e1b_launchbound_672.csv`; não edite à mão.',
        '',
        '| Configuração | Batch | Latência parede total (ms) | Latência por imagem (ms/img) | `CUDA/Wall` (mesma janela CUPTI) | GPU ociosa (%) | Kernels / iter | Kernels / img |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in e1b:
        idle = f"{float(r['gpu_idle_pct']):.1f}%" if r['gpu_idle_pct'] != '' else 'n/d'
        lines_1b.append(
            f"| {r['rotulo']} | {r['batch']} | {float(r['wall_total_ms']):.2f} | "
            f"**{float(r['wall_per_image_ms']):.2f}** | {float(r['cuda_over_wall']):.3f} | "
            f"{idle} | {float(r['kernels_per_iter']):.0f} | {float(r['kernels_per_image']):.0f} |"
        )
    (out_dir / 'tabela_e1b_launchbound_672.md').write_text('\n'.join(lines_1b) + '\n', encoding='utf-8')

    # 6. tabela_perfil_memoria_ss2d.md
    lines_pf = [
        '# Exp. 13 — Perfil de Memória de Ativações por Estágio e por Subcomponente Interno do `SS2D` (`672` e `1024 px`)',
        '',
        'Gerado automaticamente de `perfil_memoria_ss2d.csv`; não edite à mão.',
        '',
        '| Escopo | Configuração | Res. (px) | Estágio / Subcomponente | Shape saída | Ativ. residente antes (MiB) | Pico local acima do residente global (MiB) | Salto local no componente (MiB) | Ativ. após componente (MiB) |',
        '|---|---|---:|---|---|---:|---:|---:|---:|',
    ]
    for r in perf:
        lines_pf.append(
            f"| `{r['escopo']}` | `{r['spec_key']}` | {r['input_size']} | `{r['componente']}` | "
            f"`{r['output_shape']}` | {float(r['resident_before_act_mib']):.1f} | "
            f"**{float(r['peak_above_global_resident_mib']):.1f}** | {float(r['local_spike_mib']):.1f} | "
            f"{float(r['after_above_global_resident_mib']):.1f} |"
        )
    (out_dir / 'tabela_perfil_memoria_ss2d.md').write_text('\n'.join(lines_pf) + '\n', encoding='utf-8')

    # 7. tabela_cuda_graphs.md
    lines_cg = [
        '# Exp. 13 — Ablação Diagnóstica Simétrica com `CUDA Graphs` (`512` e `672 px`, `batch = 1`, `fp32`)',
        '',
        'Gerado automaticamente de `cuda_graphs_ablacao.csv`; não edite à mão. *(Diagnóstico estrito fora do veredito binário oficial de `H2`, que permanece em PyTorch eager.)*',
        '',
        '| Configuração | Res. (px) | Status | Latência *eager* med. [p25–p75] (ms) | Latência `CUDAGraph` med. [p25–p75] (ms) | Speedup (`eager/graph`) | Redução (%) | `max |Δ|` vs *eager* |',
        '|---|---:|---|---|---|---|---:|---:|',
    ]
    for r in cg:
        if r['status'] == 'OK':
            g_str = f"{float(r['graph_ms_median']):.3f} [{float(r['graph_ms_p25']):.3f}–{float(r['graph_ms_p75']):.3f}]"
            sp_str = f"{float(r['speedup_eager_over_graph']):.2f}×"
            rd_str = f"{float(r['reducao_latencia_pct']):.1f}%"
            df_str = f"{float(r['max_abs_diff_vs_eager']):.2e}"
        else:
            g_str = f"`{r['erro']}`"
            sp_str = rd_str = df_str = '—'
        lines_cg.append(
            f"| {r['rotulo']} | {r['input_size']} | `{r['status']}` | "
            f"{float(r['eager_ms_median']):.3f} [{float(r['eager_ms_p25']):.3f}–{float(r['eager_ms_p75']):.3f}] | "
            f"{g_str} | {sp_str} | {rd_str} | {df_str} |"
        )
    (out_dir / 'tabela_cuda_graphs.md').write_text('\n'.join(lines_cg) + '\n', encoding='utf-8')

    print(f'PASS GERAR-TABELAS-E-RESUMO: 7 tabelas .md + resumo_veredito_h2.json gerados (H2={veredito_h2}).', flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for cname, fn in (
        ('e1', cmd_e1),
        ('e1b', cmd_e1b),
        ('perfil-memoria', cmd_perfil_memoria),
        ('cuda-graphs', cmd_cuda_graphs),
        ('e2', cmd_e2),
        ('custo-offline', cmd_custo_offline),
        ('gerar-tabelas-e-resumo', cmd_gerar_tabelas_e_resumo),
    ):
        sp = sub.add_parser(cname)
        sp.add_argument('--out-dir', default=str(RAIZ / 'experimentos' / 'E13_custo_h2'))
        sp.add_argument('--gpu-id', type=int, default=0)
        sp.add_argument('--seed', type=int, default=42)
        sp.set_defaults(func=fn)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
