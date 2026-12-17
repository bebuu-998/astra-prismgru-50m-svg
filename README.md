# PrismGRU 50M — Non-Attention Text-to-SVG Model (GPT-6.3 Astra)

Scratch **50,538,240-parameter** pure Non-Attention Text-to-SVG sequence generator designed and trained end-to-end by **GPT-6.3 Astra** (`0` Transformer blocks, `0` Self-Attention / Cross-Attention layers, `0` pretrained weights). Trained on Kaggle `2x Tesla T4` GPUs (`56.04 min`, `17,175` steps, `536,068,599` tokens) and executed 100% offline on CPU via a custom AVX2/F16C/FMA C11 engine (`prism.c` + `infer.mjs`).

## Pretrained 50M Weights (`101.08 MB` FP16)

Binary weights (`weights.fp16.bin`, `vocab.json`, `gpu_reference.npz`) are hosted on Kaggle Datasets:
- **Kaggle Dataset:** https://www.kaggle.com/datasets/kaiferen/astra-prismgru-50m-svg-weights

Download directly into `./artifacts`:

```bash
kaggle datasets download -d kaiferen/astra-prismgru-50m-svg-weights -p ./artifacts --unzip
```

## Quick Start (100% Offline Local CPU Inference)

Requires Node.js 18+ and `gcc` (auto-compiles `prism.c` with `-O3 -mavx2 -mf16c -mfma -fopenmp` on first run):

```js
import { createSvgGenerator } from './infer.mjs';

const gen = await createSvgGenerator();
console.log(gen.getMeta());

const { svg, tokensGenerated, latencyMs } = await gen.generate(
  'a red rocket lifting off under a yellow crescent moon'
);
console.log(`Generated in ${latencyMs.toFixed(1)} ms (${tokensGenerated} tokens)`);
```

## Architecture (`0` Attention Layers)

```mermaid
flowchart LR
  P["Text Prompt\n(32,768 Word Emb)"] --> E["3-Layer BiGRU Encoder\n(384 hidden x 2 dirs)"]
  E --> S["6 Contextual Semantic Pools\n(Global / Clauses / Setting / Color / Layout)"]
  S --> PL["Residual 2,688-Wide\nPrompt Planner"]
  PL --> D["3x FiLM-Conditioned\n320-Wide Decoder GRUs"]
  D --> R["Normalized SiLU Readout\n(2,048 SVG Grammar Symbols)"]
  R --> X["Valid Standalone <svg> XML"]
```

- **Parameters:** `50,538,240` trainable parameters (`101,076,480` bytes in FP16)
- **Text Encoder:** `32,768`-row word embedding (`11,592` assigned word IDs) → `3` bidirectional GRU layers (`384` hidden units/direction) → `6` contextual semantic pools (global prompt, first clause, remaining clauses, setting, colors/lighting, spatial layout)
- **Conditioning & Decoder:** Residual `2,688`-wide prompt planner projects separate initial states, FiLM gains, and FiLM offsets into `3` stacked `320`-wide unidirectional Decoder GRUs + residual normalized SiLU readout over a `2,048`-symbol structured SVG grammar (`512` max tokens; curves, arcs, linear gradients, arbitrary RGB, rounded rects, strokes, opacity)
- **Local CPU Speed:** `220 ms` average (`212 ms` median, `512/512` top-1 GPU-to-C numerical parity with max abs logit error `9.9e-5`)

## Kaggle `2x Tesla T4` Training Summary

| Metric | Value |
|---|---|
| **Hardware** | `2x NVIDIA Tesla T4` (NCCL DDP, FP16 AMP, cuDNN GRU) |
| **Training Wall Time** | `56.04 min` (`17,175` steps, `536,068,599` target tokens) |
| **Curated Dataset** | `23,940` multi-shape SVGs filtered from `1,064,295` rows (`wexhi/text-to-svg`, `xingxm/SVGX-Core-250k`, `starvector/text2svg-stack`) |
| **Held-Out Validation Loss** | `2.8044` (11.2m) → `3.7841` (56.0m; overfit on strict `23.9k` subset) |
| **Valid SVG Rate** | `47.96%` raw unmasked greedy / `100%` (`18/18`) constrained local decoder |

---

## Original Astra Technical Notes

The trained model completed `17,175` steps on `536,068,599` target tokens over `56.04` minutes. Final held-out loss was `3.78415` on `4,512` encodable targets. The raw greedy grammar pass rate was `47.96%` on all `5,161` captions. Validation loss rose throughout the four checks on a fixed `512`-row subset even as mean training loss decreased. The constrained local decoder produced valid visible images on all `18` test prompts (`verification/01.svg` – `verification/18.svg`).

A backup of the initial 15M source code and metrics is preserved under `v1/`.

### Local Verification Suite

```bash
node verify_trained.mjs
```
