"""Ahead-of-time Triton compilation for a target arch without a GPU (ptxas runs on the host). Repeating a call with the
same arguments reads the binary from TRITON_CACHE_DIR instead of recompiling."""

from __future__ import annotations

import os

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def target(arch: int | None = None) -> GPUTarget:
    """The target: the given arch (e.g. 120 for SM120, no GPU needed), otherwise the current GPU's."""
    if arch is None:
        return triton.runtime.driver.active.get_current_target()
    return GPUTarget("cuda", arch, 32)


def compile_kernel(
    fn,
    signature: dict,
    constexprs: dict,
    *,
    arch: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
    divisible: tuple = (),
):
    """triton.compile of a @triton.jit function; signature is {name: '*bf16' | 'i32' | 'constexpr', ...}. divisible:
    arguments the launcher guarantees to be multiples of 16 (16-byte-aligned pointers, integers), the
    tt.divisibility hint the JIT sets itself; without it loads are neither vectorized nor pipelined (cp.async)."""
    names = list(fn.arg_names)
    attrs = {(names.index(n),): [["tt.divisibility", 16]] for n in divisible}
    try:
        src = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    except TypeError:  # Triton before 3.3 takes 'constants'
        src = ASTSource(fn=fn, signature=signature, constants=constexprs, attrs=attrs)
    return triton.compile(src, target=target(arch), options={"num_warps": num_warps, "num_stages": num_stages})


def aligned(x):
    """x contiguous and 16-byte aligned, as a kernel compiled with ``divisible`` pointers assumes; copied otherwise."""
    x = x.contiguous()
    return x if x.data_ptr() % 16 == 0 else x.clone()


def cache_files() -> int:
    root = os.environ.get("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
    return sum(len(f) for _, _, f in os.walk(root)) if os.path.isdir(root) else 0
