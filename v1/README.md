# PrismGRU

The arena imports `createSvgGenerator` from `infer.mjs`. It returns a shared generator with `getMeta()` and `generate(prompt, options)`. A single CPU worker owns the FP16 weights and processes requests in order. Loading and generation are offline.

```js
import { createSvgGenerator } from './infer.mjs';
const gen = await createSvgGenerator();
const result = await gen.generate('a sailboat on calm water');
console.log(result.svg);
```

Keep `infer.mjs`, `prism.c`, and the `artifacts` directory together. Node compiles a local worker with GCC if its build is missing. The worker requires x86-64 with AVX2, F16C and FMA. The build uses explicit SIMD intrinsics and FP32 accumulation. The process exits when its input pipe closes.

## Architecture

The word encoder pools 320-channel embeddings with positional decay. A learned projection and SiLU activation produce a normalized 640-channel plan. Separate projections of that plan initialize each GRU, provide a persistent 320-channel input to the first GRU, and scale and shift the input to the second. Both GRUs have a hidden width of 640. A residual connection joins their outputs before a normalized 640–1280–640 SiLU block and a 1,536-way symbol classifier.

The SVG vocabulary encodes primitive names, scalar coordinates, path commands, paint attributes, element boundaries and a document terminator. Each primitive has a fixed geometry field order. The XML serializer uses that order to label predicted coordinates. The decoder masks malformed continuations, including incomplete path groups. At the token limit, it drops incomplete geometry and closes the document. A very low limit can therefore return an empty SVG.

## Training and evaluation

`kaggle_kernel/train_svg.py` reads the two ordered Parquet shards of `wexhi/text-to-svg`. It builds vocabularies from the first 735,000 rows only. It oversamples the initial scene collection, varies foreground colors with corresponding caption edits, drops context words, and mixes in a random sample of icons. Each example has a domain token. The local generator requests scenes.

The last 5,161 rows are held out. The loss is teacher-forced cross-entropy in nats per non-padding target token over the first 160 positions, with the icon domain token for this portion of the corpus. Normalization keeps seven SVG primitives, rounds coordinates and omits unsupported markup such as groups, transforms, gradients and text. The loss therefore describes this tokenization of the data.

Kaggle runs greedy scene generation on all held-out captions for up to 160 steps. It checks for a positive canvas, at least one element, a predicted document terminator and successful XML parsing after detokenization. This score is in `metrics.json` and `getMeta().kaggleValidSvgRate`. It excludes any benefit from local grammar constraints or cutoff repair.

`getMeta().validSvgRate` reports the XML parse rate for the local decoder on the same 5,161 held-out captions with its default 256-token cap. `local-validation.json` records the number of nonempty outputs and budget cutoffs separately. If that evaluation file is missing or its checkpoint hash differs, the generator falls back to the Kaggle rate. `validationDecoder` names the source. Neither rate measures prompt fidelity.

## Checks

- `node verify_local.mjs` tests the arena interface from a different working directory, ten prompts, XML parsing, timing, parameter count, concurrent sampling and token limits. It uses Python's standard library for parsing.
- `node verify_local.mjs --verbose --render` also prints the SVGs and creates `preview.png` using local Playwright and Chromium with networking disabled.
- `python verify_math.py <path-to-compiled-worker>` compares per-token logits against a separate NumPy implementation and checks the exported tensor order.
- `python verify_heldout.py` downloads the held-out captions using Python requests and computes the local validity score. It runs the decoder offline and saves only aggregate counts and checkpoint metadata.

The private training script and metadata are in `kaggle_kernel`. The status watcher `watch.ps1` targets only the Astra kernel and downloads its outputs when it finishes.
