#!/usr/bin/env python
"""Inkling-2-Mini's grouped expert GEMMs from the release formats (halo.kernels.inkling2_mini.quantized_experts), on
synthetic NVFP4 and MXFP8 banks with uneven expert loads (empty experts, partial tiles), verifying that
- an identity input returns transformers' dequantized weights bit for bit, through the forward and through the input
  gradient, so the repacks, the transposed strips and the NVFP4 global scale in the epilogue decode every weight,
- random rows and their input gradient stay within the error the bf16 GEMM on transformers' weights has against the
  exact quantized product,
- a CUDA graph capture replays the forward bit for bit.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_inkling2_mini_quantized_experts.py
"""

from itertools import pairwise

import torch
import torch.nn.functional as F

from halo.kernels.inkling2_mini import quantized_experts
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
EXPERTS, OUT, IN = 8, 256, 384
COUNTS = (0, 1, 37, 128, 129, 300, 5, 64)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _bank(quant_format: str, g: torch.Generator):
    """(data, scales, global scale, exact fp64 weights [E, N, K], transformers' bf16 weights)."""
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (EXPERTS, OUT, IN // 2), device=DEV, dtype=torch.uint8, generator=g)
        scales = (torch.rand(EXPERTS, OUT, IN // 16, device=DEV, generator=g) * 2 + 0.01).to(torch.float8_e4m3fn)
        global_scale = torch.rand(EXPERTS, device=DEV, generator=g) * 1e-2 + 1e-3
        lut = torch.tensor(E2M1, device=DEV, dtype=torch.float64)
        codes = torch.stack((lut[(data & 0xF).long()], lut[(data >> 4).long()]), -1).view(EXPERTS, OUT, IN // 16, 16)
        product = codes * scales.double()[..., None]
        exact = (product * global_scale.double()[:, None, None, None]).view(EXPERTS, OUT, IN)
        loaded = (product.float() * global_scale[:, None, None, None]).view(EXPERTS, OUT, IN).to(torch.bfloat16)
        return data, scales, global_scale, exact, loaded
    data = (torch.randn(EXPERTS, OUT, IN, device=DEV, generator=g) * 40).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(118, 128, (EXPERTS, OUT, IN // 32), device=DEV, dtype=torch.uint8, generator=g)
    exact = (data.double().view(EXPERTS, OUT, IN // 32, 32) * torch.exp2(scales.double() - 127)[..., None]).view(
        EXPERTS, OUT, IN
    )
    return data, scales, None, exact, exact.to(torch.bfloat16)


def _offs(counts) -> torch.Tensor:
    return torch.tensor(counts, device=DEV).cumsum(0).to(torch.int32)


def _differing(got: torch.Tensor, want: torch.Tensor) -> int:
    """Weights whose values differ; the accumulator starts at +0.0, so an e2m1 -0.0 code comes out as +0.0."""
    return int((got != want).sum())


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def test_identity_returns_the_loaded_weights():
    g = torch.Generator(device=DEV).manual_seed(0)
    for quant_format in ("nvfp4", "mxfp8"):
        data, scales, global_scale, _, loaded = _bank(quant_format, g)
        bank = quantized_experts.build_quantized_expert_bank(quant_format, data, scales, global_scale)
        counts = [IN if e < 2 else 0 for e in range(EXPERTS)]
        x = torch.eye(IN, device=DEV, dtype=torch.bfloat16).repeat(2, 1).requires_grad_(True)
        out = quantized_experts.quantized_expert_projection(x, _offs(counts), bank)
        want = loaded[:2].transpose(1, 2).reshape(2 * IN, OUT)
        differing = _differing(out, want)
        assert differing == 0, f"{quant_format} forward: {differing} weights differ from the loaded ones"
        dy_counts = [OUT if e < 2 else 0 for e in range(EXPERTS)]
        dy = torch.eye(OUT, device=DEV, dtype=torch.bfloat16).repeat(2, 1)
        dx = quantized_experts.grouped_w4_gemm(
            dy, torch.cat([_offs(dy_counts).new_zeros(1), _offs(dy_counts)]), bank.backward
        )
        differing = _differing(dx, loaded[:2].reshape(2 * OUT, IN))
        assert differing == 0, f"{quant_format} input gradient: {differing} weights differ from the loaded ones"
    print("  identity input returns the loaded weights, forward and input gradient — OK")


def test_random_rows_match_the_exact_product():
    g = torch.Generator(device=DEV).manual_seed(1)
    rows = sum(COUNTS)
    offs = _offs(COUNTS)
    bounds = [0, *offs.tolist()]
    for quant_format in ("nvfp4", "mxfp8"):
        data, scales, global_scale, exact, loaded = _bank(quant_format, g)
        bank = quantized_experts.build_quantized_expert_bank(quant_format, data, scales, global_scale)
        x = torch.randn(rows, IN, device=DEV, generator=g).to(torch.bfloat16).requires_grad_(True)
        dy = torch.randn(rows, OUT, device=DEV, generator=g).to(torch.bfloat16)
        out = quantized_experts.quantized_expert_projection(x, offs, bank)
        out.backward(dy)
        ref_out = F.grouped_mm(x.detach(), loaded.transpose(1, 2), offs=offs)
        ref_dx = F.grouped_mm(dy, loaded, offs=offs)
        exact_out = torch.cat([x.detach()[a:b].double() @ exact[e].t() for e, (a, b) in enumerate(pairwise(bounds))])
        exact_dx = torch.cat([dy[a:b].double() @ exact[e] for e, (a, b) in enumerate(pairwise(bounds))])
        for name, got, bf16, want in (("out", out, ref_out, exact_out), ("dx", x.grad, ref_dx, exact_dx)):
            err, bound = _rel(got, want), 1.25 * _rel(bf16, want) + 1e-5
            assert err <= bound, f"{quant_format} {name}: rel L2 {err:.2e} against the exact product > {bound:.2e}"
    print("  random rows within the bf16 GEMM's error against the exact product — OK")


def test_cuda_graph_replays_the_forward():
    g = torch.Generator(device=DEV).manual_seed(2)
    data, scales, global_scale, _, _ = _bank("nvfp4", g)
    bank = quantized_experts.build_quantized_expert_bank("nvfp4", data, scales, global_scale)
    offs = _offs(COUNTS)
    x = torch.randn(sum(COUNTS), IN, device=DEV, generator=g).to(torch.bfloat16)
    eager = quantized_experts.quantized_expert_projection(x, offs, bank)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = quantized_experts.quantized_expert_projection(x, offs, bank)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager), "the graph replay differs from the eager forward"
    print("  CUDA graph replays the forward — OK")


@gpu_test_main(exact_world_size=1, prefix="inkling2_mini_quantized_experts", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "identity_returns_loaded_weights", test_identity_returns_the_loaded_weights)
    record_check(checks, "random_rows_match_exact_product", test_random_rows_match_the_exact_product)
    record_check(checks, "cuda_graph_replays_forward", test_cuda_graph_replays_the_forward)
    return {"checks": checks}


if __name__ == "__main__":
    run()
