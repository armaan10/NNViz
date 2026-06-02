# NNViz — Neural Network Visualizer

A real-time, interactive neural network training visualizer that runs entirely in the browser using **WebGPU compute shaders**. Forward passes, backpropagation, and batch statistics are all computed on the GPU — the same pipeline architecture used in production ML frameworks, running live in Chrome.

> **Requires Chrome 113+ or Edge 113+** (WebGPU must be enabled)

---

## What It Does

NNViz lets you build, train, and watch a fully-connected neural network learn in real time. Every neuron, every weight, and every gradient is rendered frame-by-frame as training progresses.

- **Configure** the network: input size, number of hidden layers, neurons per layer
- **Generate** a dataset: XOR (2 inputs) or random binary classification (n inputs)
- **Train** with SGD and watch the loss curve drop
- **Visualize** activations, weight magnitudes, and backpropagation gradient flow simultaneously

---

## Demo

| Element | What it shows |
|---|---|
| **Cyan nodes** | Input neurons |
| **Green nodes** | Hidden neurons — brightness = mean activation, cyan shift = variance across the dataset |
| **Pink node** | Output neuron |
| **Orange edges** | Positive weights — opacity scales with magnitude |
| **Cyan edges** | Negative weights — opacity scales with magnitude |
| **Magenta wave** | Gradient flow during backprop — only lights up edges where gradient actually flows |

---

## Architecture

### Tech Stack

| Layer | Technology |
|---|---|
| Language | TypeScript |
| GPU API | WebGPU (native browser API, no plugin) |
| Shader language | WGSL (WebGPU Shading Language) |
| Bundler | Webpack 5 + ts-loader + raw-loader |
| Deploy | GitHub Pages via `gh-pages` |

### File Structure

```
src/
├── main.ts               # App entry point, UI wiring, training loop
├── network-renderer.ts   # WebGPU render pipelines (neurons + edges)
├── forward-pass.ts       # GPU compute pipelines (forward, backward, reduce)
├── camera.ts             # Pan/zoom camera controls
├── dataset.ts            # XOR + random dataset generator
│
├── forward.wgsl          # Single-sample forward pass compute shader
├── forward-batch.wgsl    # Batch forward pass compute shader
├── reduce.wgsl           # Per-neuron mean/variance reduce shader
├── backward-delta.wgsl   # Backprop delta computation shader
├── backward-update.wgsl  # Weight + bias update shader
├── neuron.wgsl           # Neuron render shader (vertex + fragment)
├── edge.wgsl             # Edge render shader (weight color + gradient wave)
├── wgsl.d.ts             # TypeScript module declaration for .wgsl imports
│
└── index.html            # App shell + all CSS
```

---

## Technical Design

### Why WebGPU instead of CPU?

The forward and backward passes run as real GPU compute shaders — not simulated on CPU and drawn to a canvas. WebGPU is the modern successor to WebGL, exposing explicit buffer management, compute shaders, and bind groups directly in the browser. For a network this small there's no performance need; the choice is purely to demonstrate the actual GPU pipeline architecture.

### Training: Per-Sample SGD

Training uses one forward pass + one backward pass per sample (stochastic gradient descent). This keeps the backward shaders simple — no batch dimension, no gradient accumulation buffer, no separate averaging pass. Each weight update is immediate.

### Dual Buffer Architecture

Two completely separate activation buffers exist:

- **`activationsBuf`** — single-sample, used by the training loop (`run()` writes it, `backward()` reads it)
- **`batchActBuf`** — all samples at once, used for visualization only (`runBatch()` writes it, the reduce pass computes mean/variance from it)

`runBatch()` is called once per rendered frame purely to drive neuron colors. It has no effect on weight updates.

### GPU Buffer Layout — Section-Major

`batchActBuf` is laid out section-major: all samples for layer 0 first, then all samples for layer 1, etc.

```
[input_s0, input_s1, ..., input_sB | hidden_s0, hidden_s1, ..., hidden_sB | output_s0, ...]
```

This gives better cache locality — each layer's compute dispatch reads and writes contiguous memory for all samples.

### Procedural Circle Geometry

Neurons are rendered as quads (2 triangles = 6 vertices) with pixels outside the circle radius discarded in the fragment shader. No circle mesh needed — the GPU rasterizes the square and the `discard` call clips it to a circle.

### Gradient Wave Visualization

Backpropagation is visualized as a magenta traveling wave on edges, moving output→input, driven by `time + per-edge gradient magnitude`. Three components combine:

1. **Wave position** — `wave_pos = 1.0 - fract(time * 0.5)` sweeps from 1→0 every 2 seconds
2. **Gaussian falloff** — `exp(-dist² * 12)` gives a soft band rather than a hard cutoff
3. **Gradient magnitude** — edges with zero gradient don't glow even when the wave passes through

### Power Compression for Gradients

Before normalizing gradient magnitudes, `Math.pow(|delta|, 0.35)` is applied. Backpropagation through ReLU shrinks gradients layer by layer; without compression, earlier-layer gradients normalize to near zero and produce no visible glow. The power of 0.35 compresses the range while keeping zero at zero.

| Raw delta | Linear | ^0.35 |
|---|---|---|
| 1.0 | 1.00 | 1.00 |
| 0.1 | 0.10 | 0.45 |
| 0.01 | 0.01 | 0.20 |
| 0.0 | 0.00 | 0.00 |

### Weight Encoding

Edge opacity uses `w / (1 + |w|)` to squash any real weight into (−1, 1) smoothly. Magnitude then drives both color saturation and alpha — unimportant connections visually recede without disappearing entirely. This requires `GPUBlendState` to be configured for alpha compositing; without it, alpha is ignored.

### CPU Readback Strategy

`copyBufferToBuffer` + `mapAsync` is the only way to get data from GPU→CPU in WebGPU, and it stalls the pipeline. So readbacks are minimized:

- Weights stay on GPU permanently (edge shader reads them directly)
- Single-sample activations stay on GPU (backward shader reads them directly)
- Only mean/variance, batch outputs, and deltas are read back — once per rendered frame, not per epoch

### Layer-Sequential Compute Dispatches

Each layer's forward/backward dispatch is submitted in a single compute pass. GPU dispatches within one pass are guaranteed to execute in submission order, providing the layer dependency guarantee (layer N's output is layer N+1's input) while minimizing CPU→GPU roundtrips.

---

## Getting Started

### Prerequisites

- **Node.js** 18+
- **Chrome 113+** or **Edge 113+** (WebGPU support required)

### Install

```bash
git clone https://github.com/your-username/NNViz.git
cd NNViz
npm install
```

### Run (development)

```bash
npm start
```

Opens `http://localhost:8080` with hot module replacement.

### Build (production)

```bash
npm run build
```

Output goes to `dist/`.

### Deploy to GitHub Pages

```bash
npm run deploy
```

Builds and pushes `dist/` to the `gh-pages` branch.

---

## Usage

1. **Configure the network** — set input size, number of hidden layers, and neurons per hidden layer, then click **Build Network**
2. **Generate a dataset** — click **Generate Dataset** (XOR for input size 2, random binary classification otherwise)
3. **Set training parameters** — learning rate, number of iterations, and speed (epochs rendered per animation frame)
4. **Train** — click **Train** to start. Click again to stop early. The loss curve updates live.
5. **Step** — click **Step** to run a single epoch manually
6. **Camera** — click and drag to pan, scroll to zoom

After training completes, the dataset table shows each sample's prediction (`ŷ`) colored green (correct) or red (incorrect).

---

## Browser Compatibility

| Browser | Support |
|---|---|
| Chrome 113+ | Full support |
| Edge 113+ | Full support |
| Firefox | Not supported (WebGPU not enabled by default as of 2025) |
| Safari | Partial (WebGPU in Technology Preview only) |

If WebGPU is unavailable, the app displays an error message explaining the requirement.

---

## Limitations

- Max 10 neurons per layer, max 10 hidden layers (UI limit; GPU buffers support arbitrary sizes)
- Max 64 samples for batch visualization (`MAX_BATCH` constant in `forward-pass.ts`)
- Training uses per-sample SGD only — no mini-batch gradient accumulation
- No weight saving/loading

---

## Course Context

Built for **CS 494 — Interactive Computer Graphics** at the University of Illinois Chicago. The project demonstrates WebGPU's compute shader pipeline applied to machine learning visualization.
