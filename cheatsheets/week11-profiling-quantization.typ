#import "common.typ": *
#show: setup.with(week: 12, topic: "Profiling & Quantization")

// ---------- local helpers ----------
#let tiny-note(body) = block(above: 4pt, below: 2pt, text(size: 8pt, fill: palette.muted, body))
#let pc(bad, good) = [#pitfall(bad) \ #check(good)]
#let gap = v(4pt)

#sheet-title(12, [Profiling, Quantization & Model Optimization], subtitle: [Make it fast and small — but only after you have measured where the time and memory actually go.], part: "eng")
#banner[Profile first, fix the obvious (load once, batch), then quantize — and re-measure size, latency and accuracy after every change.]
#v(3pt)

// =============================== PAGE 1 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · Mental model: four budgets])
  #card[
    #table(columns: (auto, 1fr, auto),
      [Budget], [Question], [Unit],
      [latency], [how long does *one* request wait?], [ms],
      [throughput], [how many predictions per second?], [items/s],
      [memory], [peak RAM / VRAM while running?], [MB, GB],
      [size], [how big is the file you ship?], [MB],
    )
    *Workflow:* measure → find the bottleneck → fix the cheapest big win → measure again → stop when the target is met.
    #tiny-note[Compute-bound: arithmetic is the limit. Memory-bound: moving bytes is (most LLM inference), so fewer bytes per weight help directly.]
  ]

  #gap
  #section-title([2 · Numbers: bytes per parameter])
  #card(accent: palette.teal)[
    #table(columns: (auto, auto, auto, 1fr),
      [Format], [Bits], [Bytes], [Typical use],
      [FP32], [32], [4], [training, default PyTorch],
      [FP16 / BF16], [16], [2], [GPU training + inference],
      [INT8], [8], [1], [CPU / edge inference],
      [INT4], [4], [0.5], [local LLMs (GGUF, GPTQ, AWQ)],
    )
    $ "size" approx "params" times "bytes per param" $
    `nn.Linear(a, b)` has $a dot b + b$ parameters (weights + biases).
    ```python
    import io, torch
    n = sum(p.numel() for p in model.parameters())
    def size_mb(m):          # size as saved
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        return buf.getbuffer().nbytes / 1e6
    ```
  ]

  #gap
  #section-title([3 · Time it properly])
  #card(accent: palette.blue)[
    ```python
    import time, statistics, torch
    model.eval()
    x = torch.randn(64, 784)
    with torch.inference_mode():
        for _ in range(10):          # warm-up
            model(x)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t0)
    ms = 1000 * statistics.median(ts)
    print(f"{ms:.2f} ms per batch of 64")
    ```
    #tiny-note[`perf_counter` = high-resolution clock. GPU: call `torch.cuda.synchronize()` before reading it (kernels are async). Jupyter: `%timeit model(x)`.]
  ]
],
[
  #section-title([4 · Which function is slow? cProfile])
  #card(accent: palette.purple)[
    ```python
    import cProfile, pstats

    with cProfile.Profile() as pr:
        for _ in range(10):
            slow_endpoint(sample)
    st = pstats.Stats(pr).strip_dirs()
    st.sort_stats("cumulative").print_stats(10)
    ```
    #tiny-note[Whole script: `python -m cProfile -s cumtime app.py`. Read `cumtime` (time inside the function *and everything it calls*) and `ncalls`. Per-line detail: `line_profiler` (`kernprof -l -v`).]
    #v(2pt)
    Typical finding — the model is not the problem, *loading* is:
    ```python
    # BAD: ~2.4 s per request
    def predict(text):
        model = joblib.load("model.pkl")
        return model.predict([text])

    # GOOD: load once at startup, ~1 ms
    model = joblib.load("model.pkl")
    def predict(text):
        return model.predict([text])
    ```
  ]

  #gap
  #section-title([5 · Inside a PyTorch model: torch.profiler])
  #card(accent: palette.purple)[
    ```python
    from torch.profiler import (
        profile, ProfilerActivity)

    acts = [ProfilerActivity.CPU]
    with profile(activities=acts,
                 record_shapes=True) as prof:
        with torch.inference_mode():
            model(x)
    print(prof.key_averages().table(
        sort_by="cpu_time_total", row_limit=10))
    ```
    #tiny-note[Add `ProfilerActivity.CUDA` on a GPU. Shows time per operator (`aten::linear`, `aten::conv2d`…).]
  ]

  #gap
  #section-title([6 · Memory])
  #card(accent: palette.teal)[
    ```python
    import tracemalloc
    tracemalloc.start()
    X = load_features()       # code to check
    cur, peak = tracemalloc.get_traced_memory()
    print(f"peak {peak / 1e6:.0f} MB")
    ```
    #tiny-note[Tracks Python + NumPy allocations. GPU: `torch.cuda.max_memory_allocated()`. Every `df.values`, `.copy()`, `astype` can silently double RAM; `dtype="float32"` halves it vs float64.]
  ]


],
)

#pagebreak()
// =============================== PAGE 2 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([7 · Quantization in three lines of math])
  #card(accent: palette.red)[
    Symmetric INT8, one scale per tensor:
    $ s = (max abs(W)) / 127, quad q = "round"(W / s) in [-127, 127], quad hat(W) = s dot q $
    Store `q` (1 byte each) + one float `s`; multiply back ("dequantize") when computing. Rounding error per weight $<= s / 2$.
    ```python
    import numpy as np
    w = np.array([-0.81, -0.42, -0.05,
                  0.12, 0.47, 0.79], np.float32)
    s = np.abs(w).max() / 127          # 0.006378
    q = np.clip(np.round(w / s), -127, 127)
    q = q.astype(np.int8)# [-127 -66 -8 19 74 124]
    w_hat = q * s
    ```
  ]

  #gap
  #section-title([8 · Worked example 1: six weights], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 94%))[
    $s = 0.81 / 127 = 0.006378$
    #table(columns: (auto, auto, auto, auto, auto),
      [$w$], [$w / s$], [$q$], [$hat(w) = s q$], [error],
      [−0.81], [−127.00], [−127], [−0.8100], [0.0000],
      [−0.42], [−65.85], [−66], [−0.4209], [0.0009],
      [−0.05], [−7.84], [−8], [−0.0510], [0.0010],
      [0.12], [18.81], [19], [0.1212], [0.0012],
      [0.47], [73.69], [74], [0.4720], [0.0020],
      [0.79], [123.86], [124], [0.7909], [0.0009],
    )
    Max error 0.0020 ≤ $s/2 = 0.0032$ ✓. Storage for 1 M such weights: 4 MB → 1 MB (+ 4 bytes for $s$): *4× smaller*.
    #v(2pt)
    *Outlier trap:* if one weight were 8.1, then $s = 0.064$ and every weight with $|w| < 0.032$ rounds to 0. Fix: one scale *per output channel* (row), which is what real toolkits do.
  ]

  #gap
  #section-title([9 · Worked example 2: will an LLM fit in 8 GB?], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 94%))[
    Weights only, 1 GB = $10^9$ bytes:
    #table(columns: (auto, auto, auto, auto, auto),
      [Model], [FP32], [FP16], [INT8], [INT4],
      [7 B], [28 GB], [14 GB], [7 GB], [3.5 GB],
      [13 B], [52 GB], [26 GB], [13 GB], [6.5 GB],
    )
    An 8 GB laptop has ≈ 5 GB free after the OS and apps; the runtime also needs room for activations and the KV cache (≈ 0.5–1 GB+), and 4-bit files are ≈ 10–20 % bigger than params × 0.5 (scales, some layers kept in higher precision).
    - 7 B at INT4: ≈ 4 GB → *fits*.
    - 7 B at INT8: 7 GB → *no*.
    - 13 B at INT4: ≈ 7.5 GB → *no* (needs ≈ 12–16 GB).
  ]
  #gap
  #section-title([10 · Batching: pay the overhead once])
  #card(accent: palette.green)[
    Each call costs a fixed 2 ms overhead + 0.05 ms per example:
    - 1 000 calls of 1: $1000 times 2.05 = 2050$ ms
    - 10 calls of 100: $10 times (2 + 5) = 70$ ms → *29× faster*
    Bigger batches raise throughput until memory runs out, but each request waits for its batch (latency ↑).
  ]

],
[
  #section-title([11 · PyTorch: dynamic INT8 in one call])
  #card(accent: palette.red)[
    ```python
    import torch, torch.nn as nn
    from torch.ao.quantization import (
        quantize_dynamic)

    model.eval()
    qmodel = quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8)

    print(size_mb(model), size_mb(qmodel))
    acc_fp32 = evaluate(model, test_loader)
    acc_int8 = evaluate(qmodel, test_loader)
    ```
    - *Weights* of every `nn.Linear` become INT8 once, at conversion.
    - *Activations* stay float; "dynamic" = their scale is computed on the fly at every forward pass (overhead per call).
    - Runs on CPU. On ARM / Apple silicon you may need `torch.backends.quantized.engine = "qnnpack"`.
    #tiny-note[Use `torch.ao.quantization` — `torch.quantization` is the old alias. Eager-mode quantization is in maintenance mode; new LLM work uses `torchao` or 4-bit formats.]
  ]

  #gap
  #section-title([12 · Why INT8 can be *slower*])
  #card(accent: palette.amber)[
    Typical Colab CPU, tiny MLP (64 → 128 → 10):
    #table(columns: (auto, auto, auto, auto),
      [model], [acc.], [size], [latency],
      [FP32], [0.955], [70 KB], [0.45 ms],
      [INT8 dynamic], [0.958], [22 KB], [2.14 ms],
    )
    The size win is always there. The speed win needs matrices big enough that quantize / dequantize overhead disappears — true for transformers and LLMs, not for toy MLPs. Accuracy ±0.3 % on 360 test items = noise: call it *the same*.
  ]

  #gap
  #section-title([13 · ONNX: export once, run anywhere])
  #card(accent: palette.blue)[
    ```python
    x = torch.randn(1, 64)
    torch.onnx.export(
        model, (x,), "model.onnx",
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch"}})
    ```
    ```python
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(
        "model.onnx",
        providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    feed = {name: X.astype(np.float32)}
    logits = sess.run(None, feed)[0]
    ```
    ```python
    from onnxruntime.quantization import (
        quantize_dynamic, QuantType)
    quantize_dynamic("model.onnx",
                     "model_int8.onnx",
                     weight_type=QuantType.QInt8)
    ```
    #tiny-note[`pip install onnx onnxscript onnxruntime`. Recent PyTorch uses the dynamo-based exporter by default (needs `onnxscript`). sklearn models: `skl2onnx.convert_sklearn`. Feed `float32` — ONNX won't cast float64 for you.]
  ]
],
)

#pagebreak()
// =============================== PAGE 3 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([14 · The compression toolbox])
  #card(accent: palette.navy)[
    #table(columns: (0.8fr, 1.5fr, 0.8fr),
      [Technique], [Idea], [Typical gain],
      [dynamic quant.], [INT8 weights, float activations; 1 line], [≈ 4× smaller],
      [static quant. / QAT], [activations INT8 too (calibration data); QAT simulates rounding while training], [faster; QAT most accurate],
      [4-bit LLMs], [GGUF = file format (`llama.cpp`, Ollama); GPTQ, AWQ = algorithms choosing 4-bit values], [≈ 8× vs FP32],
      [pruning], [zero smallest weights (unstructured) or drop whole channels (structured)], [only structured gives real speed-up],
      [distillation], [small student mimics a big teacher], [5–10× smaller, costs accuracy],
      [ONNX Runtime], [portable graph + fused kernels], [no PyTorch at runtime],
    )
    Stack them cheapest first: load once → batch → quantize → (distill / prune only if still not enough).
  ]

  #gap
  #section-title([15 · Decision guide])
  #card(accent: palette.navy)[
    #table(columns: (1fr, 1fr),
      [If…], […then],
      [slow, no idea why], [`cProfile` before changing anything],
      [time is in loading], [load model / data once at startup],
      [many small requests], [batch them],
      [Python loops over arrays], [vectorise with NumPy / torch],
      [file too big for the device], [dynamic INT8 (PyTorch or ORT)],
      [INT8 lost too much accuracy], [per-channel / static quant. with calibration, or QAT],
      [LLM on a laptop], [4-bit GGUF via `llama.cpp` / Ollama],
      [ship without Python / PyTorch], [ONNX + `onnxruntime`],
      [need much smaller *and* faster, can retrain], [distillation],
    )
  ]

  #gap
  #section-title([16 · Before / after report (fill it in)])
  #card(accent: palette.green, fill: soft(palette.green, amount: 95%))[
    #table(columns: (1.3fr, 1fr, 1fr, 1fr),
      [Variant], [size (MB)], [p50 ms], [accuracy],
      [FP32 baseline], [], [], [],
      [+ load once / batch], [], [], [],
      [dynamic INT8], [], [], [],
      [ONNX (+ INT8)], [], [], [],
    )
    Same test set, same batch size, same machine, warm-up done. Stop as soon as the target budget is met.
  ]
],
[
  #section-title([17 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pc[One `time.time()` around a single call.][`perf_counter`, warm-up, many repeats, report the median.]
    #v(2pt)
    #pc[Timing GPU code without `torch.cuda.synchronize()`.][Synchronize before reading the clock.]
    #v(2pt)
    #pc[Optimizing `predict()` when 99 % of time is `joblib.load`.][Profile first; fix the biggest `cumtime`.]
    #v(2pt)
    #pc[Expecting INT8 to speed up a tiny MLP.][Expect smaller files always; speed-ups only for big matmuls.]
    #v(2pt)
    #pc[Reporting size after quantization but not accuracy.][Always re-measure size *and* latency *and* accuracy on the same test set.]
    #v(2pt)
    #pc[Quantizing *before* training, or training in INT8.][Train in FP32 / BF16; quantize the finished model.]
    #v(2pt)
    #pc[Expecting 40 % unstructured pruning to shrink the `.pt` file.][Zeros still take 4 bytes in a dense tensor; use structured pruning or sparse formats + compression.]
    #v(2pt)
    #pc[Sizing an LLM from weights alone.][Add KV cache, activations, runtime, OS; GB ($10^9$) vs GiB ($2^30$) differ by 7 %.]
  ]

  #gap
  #section-title([18 · Self-check])
  #card(accent: palette.green)[
    + How many parameters does `nn.Linear(512, 256)` have? Its size in FP32 and INT8?
    + A layer has $max abs(W) = 2.54$. What is $s$? What are $q$ and $hat(w)$ for $w = 0.123$?
    + Your INT8 model is 3× smaller but 4× slower than FP32 on a tiny MLP. Bug or expected? Why?
    + Will a 13 B model at INT4 run comfortably on an 8 GB laptop? Show the arithmetic.
    + cProfile shows 95 % of `cumtime` in `read_csv` inside your request handler. What do you change?
    #v(2pt)
    #tiny-note[*Answers.* (1) $512 dot 256 + 256 = 131 328$; ≈ 525 KB vs ≈ 131 KB. (2) $s = 0.02$; $0.123 / 0.02 = 6.15 → q = 6$, $hat(w) = 0.12$ (error 0.003 ≤ $s/2$). (3) expected: per-call quantize/dequantize overhead beats the tiny matmul saving. (4) no: $13 times 0.5 = 6.5$ GB of weights + scales + KV cache + OS > 8 GB. (5) read the CSV once at startup (or cache it), not per request.]
  ]

  #gap
  #section-title([19 · Tools you will meet])
  #card(accent: palette.purple)[
    #table(columns: (auto, 1fr),
      [Tool], [Use it for],
      [`llama.cpp`, Ollama], [run 4-bit GGUF LLMs locally on CPU / laptop],
      [`bitsandbytes`], [load HF models in 8 / 4 bit (`BitsAndBytesConfig`), as in the Week 13 agents notebook],
      [`torchao`], [PyTorch's current quantization library],
      [vLLM, SGLang], [serve an LLM to many users efficiently],
      [`onnxruntime`], [fast CPU / mobile inference from `.onnx`],
    )
  ]
],
)
