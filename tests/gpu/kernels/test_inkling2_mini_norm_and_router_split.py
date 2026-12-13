#!/usr/bin/env python
"""Inkling-2-Mini kernels for the unweighted RMSNorm and the router backward's gradient split, verifying that
- the gradient split is bit-identical to torch's hi/mid/lo sequence for one and two weight parts, on random rows and on
  zeros, -0.0, fp32 subnormals and values near the fp32 maximum, which a flush to zero or a wrong store would change,
- the unweighted RMSNorm matches Inkling2LoopUnweightedRMSNorm in fp32 and bf16, forward and input gradient, and leaves
  a CPU input to the module's own forward.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_inkling2_mini_norm_and_router_split.py
"""

import types

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopUnweightedRMSNorm

from halo.kernels.inkling2_mini import rmsnorm, router_split
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"


def _torch_split(x: torch.Tensor, weight_parts: int) -> torch.Tensor:
    hi = x.to(torch.bfloat16)
    rest = x - hi.float()
    mid = rest.to(torch.bfloat16)
    parts = (hi, mid, (rest - mid.float()).to(torch.bfloat16))
    order = [i for j in range(weight_parts) for i in range(3) if i + j <= 2]
    return torch.cat([parts[i] for i in order], dim=-1)


def test_router_split_is_bit_identical():
    g = torch.Generator(device=DEV).manual_seed(0)
    edge = torch.tensor([0.0, -0.0, 1e-45, -2e-40, 1e-38, 3.0e38, -3.0e38, 1.0 + 2**-20], device=DEV)
    for rows in (1, 7, 1024, 16384):
        for scale in (1.0, 1e-30, 1e-38, 1e38):
            x = torch.randn(rows, 128, device=DEV, generator=g) * scale
            x[0, : edge.numel()] = edge
            for weight_parts in (1, 2):
                got = router_split.split3_cat(x, weight_parts)
                want = _torch_split(x, weight_parts)
                differing = int((got.view(torch.int16) != want.view(torch.int16)).sum())
                assert differing == 0, f"rows {rows}, scale {scale}, {weight_parts} weight parts: {differing} words"
    print("  router split bit-identical — OK")


def test_unweighted_rmsnorm_matches_the_module():
    g = torch.Generator(device=DEV).manual_seed(1)
    for dtype, shape, tol in ((torch.float32, (2, 1024, 3, 2304), 2e-6), (torch.bfloat16, (1, 1024, 8, 128), 1e-2)):
        module = Inkling2LoopUnweightedRMSNorm(eps=1e-6)
        fn = rmsnorm.build_unweighted(module.forward, types.SimpleNamespace(case=types.SimpleNamespace(module=module)))
        x = (torch.randn(shape, device=DEV, generator=g) * 3).to(dtype)
        dy = torch.randn(shape, device=DEV, generator=g).to(dtype)
        xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ya, yb = fn(xa), module(xb)
        ya.backward(dy)
        yb.backward(dy)
        for name, a, b in (("out", ya, yb), ("dx", xa.grad, xb.grad)):
            rel = ((a.float() - b.float()).norm() / b.float().norm()).item()
            assert rel <= tol, f"{dtype} {name}: rel L2 {rel:.2e} > {tol:.0e}"
    cpu = torch.randn(4, 64)
    module = Inkling2LoopUnweightedRMSNorm()
    fn = rmsnorm.build_unweighted(module.forward, types.SimpleNamespace(case=types.SimpleNamespace(module=module)))
    assert torch.equal(fn(cpu), module(cpu)), "a CPU input must take the module's own forward"
    print("  unweighted RMSNorm matches the module — OK")


@gpu_test_main(exact_world_size=1, prefix="inkling2_mini_norm_router", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "router_split_bit_identical", test_router_split_is_bit_identical)
    record_check(checks, "unweighted_rmsnorm_matches_module", test_unweighted_rmsnorm_matches_the_module)
    return {"checks": checks}


if __name__ == "__main__":
    run()
