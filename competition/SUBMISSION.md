# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini (revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @CHRV
- Branch of the public fork that holds the final code: inkling2-mini-kernels
- Writeup: https://huggingface.co/spaces/CHRV/inkling2-mini-halo (English and French)

## What changed and why

Triton kernels in halo/kernels/inkling2_mini/ replace the hot modules of the Inkling-2-Mini LoRA SFT step on Hopper: fused attention forward and backward (sheared relative bias, sinks, output gate), the attention module's projections and their LoRA terms in one kernel per direction, softcapped SwiGLU fused with the combine, router logits as one GEMM on a bf16 split of the weights, the language-model head with its softcap and cross entropy in row chunks, and the residuals, message gates, l2 clips, convolutions and RMSNorms. On one GPU, halo/callbacks/inkling2_mini_kernels.py stops checkpointing as many decoder layers as memory allows after a first fully checkpointed step, and replays the trunk as one CUDA graph at 4,096 tokens or fewer. The frozen experts' grouped GEMMs read the release's NVFP4 and MXFP8 experts directly (halo/kernels/inkling2_mini/quantized_experts.py, on quack's SM90 W4A16 mainloop), which lowers the peak by about 16 GiB at 1,024 tokens (60.8 to 44.6 GiB). The kernels install at train begin and are on by default; HALO_INKLING2_MINI_KERNELS=0 turns them off.

## Result

Headline: x4.438, the geometric mean of tokens per second per GPU over the 9 points of the row's grid that the base fits, on one H200, compare.py run with 3 interleaved repeats a side, every point outside noise and every check passing on every repeat. Base 2,446.1, ours 10,854.7 tokens/s/GPU (geometric means). The base ran 11.5% slower at seq 1k, batch 1 and 4% slower at seq 2k, batch 1 than in an earlier grid of the previous commit, so those two ratios are inflated; the other seven bases agree within 0.6%.

| Point | Base tokens/s/GPU | Ours | Speedup | Peak GiB, base to ours |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,152.9 | 7,534.5 | x6.535 | 53.6 to 43.3 |
| seq 1k, batch 16 | 2,706.8 | 12,036.0 | x4.447 | 119.2 to 126.1 |
| seq 2k, batch 1 | 2,220.3 | 9,961.9 | x4.487 | 58.0 to 53.3 |
| seq 2k, batch 8 | 2,870.8 | 11,712.5 | x4.080 | 119.2 to 126.1 |
| seq 4k, batch 1 | 2,684.2 | 11,748.5 | x4.377 | 66.7 to 73.3 |
| seq 4k, batch 5 | 2,903.4 | 11,126.6 | x3.832 | 136.6 to 127.9 |
| seq 8k, batch 1 | 2,744.7 | 12,504.6 | x4.556 | 84.2 to 111.4 |
| seq 8k, batch 2 | 2,817.9 | 11,202.7 | x3.976 | 119.2 to 126.1 |
| seq 16k, batch 1 | 2,614.7 | 10,796.6 | x4.129 | 119.2 to 126.1 |
| seq 32k, batch 1 | does not fit | does not fit (out of memory at step 3) | none | - |

The report, result.json and every launch's recording and log are in competition/results/inkling2-mini-sft-lora-1gpu-h200/.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One H200. One head launch at 8192x1 took 80.3 s with the model cached. The full grid: `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base bbf5821241d16218737b36fe9dba915892a99ee0 --repeats 3`.

## What it builds on

- quack (https://github.com/Dao-AILab/quack): its SM90 W4A16 mainloop, extended with a variable-length token dimension and transposed formats for the frozen expert GEMMs.
- The idea of memory-budget checkpointing and graph-capturing the Mini loop, published at https://github.com/solumos/halo (branch opt-inkling). The implementation is our own.
- Our Modal tooling, public at https://github.com/CHRV/inkling2-mini-bench.

## Limits

- SM90 only: the kernels install on Hopper and nowhere else.
- Checkpointing and the CUDA-graph replay work on one GPU, and the replay only at 4,096 tokens or fewer.
- Peak memory rises at batch 1 and 4,096 tokens (66.7 to 77.2 GiB) and 8,192 tokens (84.2 to 120.7 GiB).
- NVFP4 experts apply their global scale on the fp32 accumulator, so outputs differ slightly from the bf16 weights; the loss checks pass.
- Not measured: multi-GPU runs.

## Acknowledgment

- Rules read and accepted by: @CHRV, 2026-12-03
