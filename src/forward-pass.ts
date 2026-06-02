import forwardShader      from './forward.wgsl';
import forwardBatchShader from './forward-batch.wgsl';
import reduceShader       from './reduce.wgsl';
import backDeltaShader    from './backward-delta.wgsl';
import backUpdateShader   from './backward-update.wgsl';

const MAX_BATCH = 64; // max samples for batch visualization

interface LayerSpec {
  inSize:       number;
  outSize:      number;
  weightOffset: number;
  biasOffset:   number;
  inOffset:     number;
  outOffset:    number;
  isOutput:     boolean;
}

function randn(): number {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

export class ForwardPass {
  readonly device: GPUDevice;
  private layers:    LayerSpec[];
  readonly inputSize: number;

  // ── Shared weight / bias buffers ─────────────────────────────────────────
  readonly weightsBuf:        GPUBuffer;
  private  biasesBuf:         GPUBuffer;

  // ── Single-sample training buffers ───────────────────────────────────────
  readonly activationsBuf:    GPUBuffer;
  private  deltaBuf:          GPUBuffer;
  private  trainParamsBuf:    GPUBuffer;

  // ── Batch visualization buffers ──────────────────────────────────────────
  private batchActBuf:        GPUBuffer;
  private lastBatchSize = 0;
  readonly meanBuf:           GPUBuffer;
  readonly varBuf:            GPUBuffer;

  // ── Pipeline state ───────────────────────────────────────────────────────
  private fwdPipeline:         GPUComputePipeline;
  private fwdBindGroups:       GPUBindGroup[];

  private batchFwdPipeline:    GPUComputePipeline;
  private batchFwdBindGroups:  GPUBindGroup[];
  private batchFwdParamsBufs:  GPUBuffer[];   // rewritten per runBatch call

  private reducePipeline:      GPUComputePipeline;
  private reduceBindGroups:    GPUBindGroup[];
  private reduceParamsBufs:    GPUBuffer[];   // rewritten per runBatch call

  private bwdDeltaPipeline:    GPUComputePipeline;
  private bwdDeltaBindGroups:  GPUBindGroup[];
  private bwdUpdatePipeline:   GPUComputePipeline;
  private bwdUpdateBindGroups: GPUBindGroup[];

  readonly totalActivations: number;

  // Exposed for the edge renderer to compute weight_idx per edge
  readonly layerWeightOffsets: number[];

  constructor(device: GPUDevice, allSizes: number[]) {
    this.device    = device;
    this.inputSize = allSizes[0];

    // ── Layer specs ──────────────────────────────────────────────────────────
    let weightTotal = 0, biasTotal = 0, actOffset = 0;
    this.layers = [];

    for (let l = 0; l < allSizes.length - 1; l++) {
      const inSize  = allSizes[l];
      const outSize = allSizes[l + 1];
      this.layers.push({
        inSize, outSize,
        weightOffset: weightTotal,
        biasOffset:   biasTotal,
        inOffset:     actOffset,
        outOffset:    actOffset + inSize,
        isOutput:     l === allSizes.length - 2,
      });
      weightTotal += inSize * outSize;
      biasTotal   += outSize;
      actOffset   += inSize;
    }
    this.totalActivations   = actOffset + allSizes[allSizes.length - 1];
    this.layerWeightOffsets = this.layers.map(s => s.weightOffset);

    // ── He-initialized weights; small random biases for hidden layers ────────
    const weights = new Float32Array(weightTotal);
    const biases  = new Float32Array(biasTotal);
    for (const s of this.layers) {
      const std = Math.sqrt(2.0 / s.inSize);
      for (let k = s.weightOffset; k < s.weightOffset + s.inSize * s.outSize; k++) {
        weights[k] = randn() * std;
      }
      // Hidden biases: small N(0, 0.1) to avoid zero-input dead zones with ReLU.
      // Output bias stays 0.
      if (!s.isOutput) {
        for (let k = s.biasOffset; k < s.biasOffset + s.outSize; k++) {
          biases[k] = randn() * 0.1;
        }
      }
    }

    // ── GPU buffers ──────────────────────────────────────────────────────────
    this.weightsBuf = this.upload(weights, GPUBufferUsage.STORAGE);
    this.biasesBuf  = this.upload(biases,  GPUBufferUsage.STORAGE);

    this.activationsBuf = device.createBuffer({
      size:  Math.max(this.totalActivations * 4, 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const deltaTotal = this.totalActivations - this.inputSize;
    this.deltaBuf = device.createBuffer({
      size:  Math.max(deltaTotal * 4, 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.trainParamsBuf = device.createBuffer({
      size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.batchActBuf = device.createBuffer({
      size:  Math.max(MAX_BATCH * this.totalActivations * 4, 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.meanBuf = device.createBuffer({
      size:  Math.max(this.totalActivations * 4, 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.varBuf = device.createBuffer({
      size:  Math.max(this.totalActivations * 4, 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    // ── Forward (single-sample) pipeline ────────────────────────────────────
    const fwdBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ]});
    this.fwdPipeline = device.createComputePipeline({
      layout:  device.createPipelineLayout({ bindGroupLayouts: [fwdBgl] }),
      compute: { module: device.createShaderModule({ code: forwardShader }), entryPoint: 'main' },
    });
    this.fwdBindGroups = this.layers.map(s => {
      const p = new Uint32Array([
        s.inSize, s.outSize, s.weightOffset, s.biasOffset,
        s.inOffset, s.outOffset, s.isOutput ? 1 : 0, 0,
      ]);
      return device.createBindGroup({
        layout: fwdBgl,
        entries: [
          { binding: 0, resource: { buffer: this.weightsBuf } },
          { binding: 1, resource: { buffer: this.biasesBuf } },
          { binding: 2, resource: { buffer: this.activationsBuf } },
          { binding: 3, resource: { buffer: this.upload(p, GPUBufferUsage.UNIFORM) } },
        ],
      });
    });

    // ── Batch forward pipeline ───────────────────────────────────────────────
    // Same bind group layout as forward; params buffer is rewritten per call.
    this.batchFwdPipeline = device.createComputePipeline({
      layout:  device.createPipelineLayout({ bindGroupLayouts: [fwdBgl] }),
      compute: { module: device.createShaderModule({ code: forwardBatchShader }), entryPoint: 'main' },
    });
    this.batchFwdParamsBufs = this.layers.map(() =>
      device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    );
    this.batchFwdBindGroups = this.layers.map((_, l) =>
      device.createBindGroup({
        layout: fwdBgl,
        entries: [
          { binding: 0, resource: { buffer: this.weightsBuf } },
          { binding: 1, resource: { buffer: this.biasesBuf } },
          { binding: 2, resource: { buffer: this.batchActBuf } },
          { binding: 3, resource: { buffer: this.batchFwdParamsBufs[l] } },
        ],
      })
    );

    // ── Reduce pipeline ──────────────────────────────────────────────────────
    const reduceBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ]});
    this.reducePipeline = device.createComputePipeline({
      layout:  device.createPipelineLayout({ bindGroupLayouts: [reduceBgl] }),
      compute: { module: device.createShaderModule({ code: reduceShader }), entryPoint: 'main' },
    });
    // One reduce section per layer output + one for the input layer
    const numSections = this.layers.length + 1;
    this.reduceParamsBufs = Array.from({ length: numSections }, () =>
      device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    );
    this.reduceBindGroups = this.reduceParamsBufs.map(pb =>
      device.createBindGroup({
        layout: reduceBgl,
        entries: [
          { binding: 0, resource: { buffer: this.batchActBuf } },
          { binding: 1, resource: { buffer: this.meanBuf } },
          { binding: 2, resource: { buffer: this.varBuf } },
          { binding: 3, resource: { buffer: pb } },
        ],
      })
    );

    // ── Backward delta pipeline ───────────────────────────────────────────────
    const bwdDeltaBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ]});
    this.bwdDeltaPipeline = device.createComputePipeline({
      layout:  device.createPipelineLayout({ bindGroupLayouts: [bwdDeltaBgl] }),
      compute: { module: device.createShaderModule({ code: backDeltaShader }), entryPoint: 'main' },
    });
    this.bwdDeltaBindGroups = this.layers.map((s, l) => {
      const next = this.layers[l + 1];
      const p = new Uint32Array([
        s.outSize,
        next ? next.outSize      : 0,
        next ? next.weightOffset : 0,
        s.outOffset,
        s.outOffset - this.inputSize,
        next ? next.outOffset - this.inputSize : 0,
        s.isOutput ? 1 : 0, 0,
      ]);
      return device.createBindGroup({
        layout: bwdDeltaBgl,
        entries: [
          { binding: 0, resource: { buffer: this.weightsBuf } },
          { binding: 1, resource: { buffer: this.activationsBuf } },
          { binding: 2, resource: { buffer: this.deltaBuf } },
          { binding: 3, resource: { buffer: this.upload(p, GPUBufferUsage.UNIFORM) } },
          { binding: 4, resource: { buffer: this.trainParamsBuf } },
        ],
      });
    });

    // ── Backward update pipeline ─────────────────────────────────────────────
    const bwdUpdateBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ]});
    this.bwdUpdatePipeline = device.createComputePipeline({
      layout:  device.createPipelineLayout({ bindGroupLayouts: [bwdUpdateBgl] }),
      compute: { module: device.createShaderModule({ code: backUpdateShader }), entryPoint: 'main' },
    });
    this.bwdUpdateBindGroups = this.layers.map(s => {
      const p = new Uint32Array([
        s.inSize, s.outSize, s.weightOffset, s.biasOffset,
        s.inOffset, s.outOffset - this.inputSize, 0, 0,
      ]);
      return device.createBindGroup({
        layout: bwdUpdateBgl,
        entries: [
          { binding: 0, resource: { buffer: this.weightsBuf } },
          { binding: 1, resource: { buffer: this.biasesBuf } },
          { binding: 2, resource: { buffer: this.activationsBuf } },
          { binding: 3, resource: { buffer: this.deltaBuf } },
          { binding: 4, resource: { buffer: this.upload(p, GPUBufferUsage.UNIFORM) } },
          { binding: 5, resource: { buffer: this.trainParamsBuf } },
        ],
      });
    });
  }

  // ── Public API ───────────────────────────────────────────────────────────

  run(inputs: number[]): void {
    this.device.queue.writeBuffer(this.activationsBuf, 0, new Float32Array(inputs));
    const enc  = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.fwdPipeline);
    for (let l = 0; l < this.layers.length; l++) {
      pass.setBindGroup(0, this.fwdBindGroups[l]);
      pass.dispatchWorkgroups(Math.ceil(this.layers[l].outSize / 64));
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  // Run all samples simultaneously; updates meanBuf + varBuf with per-neuron statistics.
  runBatch(inputs: number[][]): void {
    const B = Math.min(inputs.length, MAX_BATCH);
    this.lastBatchSize = B;

    // Write all inputs into the input section of batchActBuf (section-major layout)
    const inputFlat = new Float32Array(B * this.inputSize);
    for (let s = 0; s < B; s++) {
      for (let i = 0; i < this.inputSize; i++) {
        inputFlat[s * this.inputSize + i] = inputs[s][i];
      }
    }
    this.device.queue.writeBuffer(this.batchActBuf, 0, inputFlat);

    // Write batch forward params (depend on B via in_base / out_base)
    for (let l = 0; l < this.layers.length; l++) {
      const s = this.layers[l];
      const p = new Uint32Array([
        s.inSize, s.outSize, s.weightOffset, s.biasOffset,
        s.inOffset * B, s.outOffset * B, B, s.isOutput ? 1 : 0,
      ]);
      this.device.queue.writeBuffer(this.batchFwdParamsBufs[l], 0, p);
    }

    // Write reduce params (section_base also depends on B)
    // Section 0 = input layer
    this.writeReduceParams(0, 0, this.inputSize, B, 0);
    // Sections 1..L = each layer's output
    for (let l = 0; l < this.layers.length; l++) {
      const s = this.layers[l];
      this.writeReduceParams(l + 1, s.outOffset * B, s.outSize, B, s.outOffset);
    }

    // Batch forward pass
    const enc1  = this.device.createCommandEncoder();
    const pass1 = enc1.beginComputePass();
    pass1.setPipeline(this.batchFwdPipeline);
    for (let l = 0; l < this.layers.length; l++) {
      pass1.setBindGroup(0, this.batchFwdBindGroups[l]);
      pass1.dispatchWorkgroups(Math.ceil(B / 8), Math.ceil(this.layers[l].outSize / 8));
    }
    pass1.end();
    this.device.queue.submit([enc1.finish()]);

    // Reduction pass (mean + variance per neuron across batch)
    const enc2  = this.device.createCommandEncoder();
    const pass2 = enc2.beginComputePass();
    pass2.setPipeline(this.reducePipeline);
    for (let sec = 0; sec < this.reduceBindGroups.length; sec++) {
      const size = sec === 0 ? this.inputSize : this.layers[sec - 1].outSize;
      pass2.setBindGroup(0, this.reduceBindGroups[sec]);
      pass2.dispatchWorkgroups(Math.ceil(size / 64));
    }
    pass2.end();
    this.device.queue.submit([enc2.finish()]);
  }

  async readMeanVar(): Promise<{ mean: Float32Array; variance: Float32Array }> {
    const byteLen = this.totalActivations * 4;
    const rMean   = this.device.createBuffer({ size: Math.max(byteLen, 32), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rVar    = this.device.createBuffer({ size: Math.max(byteLen, 32), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.meanBuf, 0, rMean, 0, byteLen);
    enc.copyBufferToBuffer(this.varBuf,  0, rVar,  0, byteLen);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([rMean.mapAsync(GPUMapMode.READ), rVar.mapAsync(GPUMapMode.READ)]);
    const mean     = new Float32Array(rMean.getMappedRange(0, byteLen).slice(0));
    const variance = new Float32Array(rVar.getMappedRange(0, byteLen).slice(0));
    rMean.unmap(); rMean.destroy();
    rVar.unmap();  rVar.destroy();
    return { mean, variance };
  }

  backward(label: number, lr: number): void {
    this.device.queue.writeBuffer(this.trainParamsBuf, 0, new Float32Array([label, lr, 0, 0]));
    const enc  = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.bwdDeltaPipeline);
    for (let l = this.layers.length - 1; l >= 0; l--) {
      pass.setBindGroup(0, this.bwdDeltaBindGroups[l]);
      pass.dispatchWorkgroups(Math.ceil(this.layers[l].outSize / 64));
    }
    pass.setPipeline(this.bwdUpdatePipeline);
    for (let l = 0; l < this.layers.length; l++) {
      pass.setBindGroup(0, this.bwdUpdateBindGroups[l]);
      pass.dispatchWorkgroups(Math.ceil(this.layers[l].outSize / 64));
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  train(samples: Array<{ inputs: number[]; label: number }>, iters: number, lr: number): void {
    for (let i = 0; i < iters; i++) {
      for (const s of samples) {
        this.run(s.inputs);
        this.backward(s.label, lr);
      }
    }
  }

  // Read one output activation per sample from the last runBatch call.
  // Layout: batchActBuf[(totalActivations - 1) * B + s] = output for sample s.
  async readBatchOutputs(): Promise<Float32Array> {
    const B = this.lastBatchSize;
    if (B === 0) return new Float32Array(0);
    const byteOffset = (this.totalActivations - 1) * B * 4;
    const byteLen    = B * 4;
    const read = this.device.createBuffer({ size: Math.max(byteLen, 32), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc  = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.batchActBuf, byteOffset, read, 0, byteLen);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(read.getMappedRange(0, byteLen).slice(0));
    read.unmap(); read.destroy();
    return result;
  }

  async readDeltas(): Promise<Float32Array> {
    const deltaTotal = this.totalActivations - this.inputSize;
    const byteLen = deltaTotal * 4;
    const read = this.device.createBuffer({ size: Math.max(byteLen, 32), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.deltaBuf, 0, read, 0, byteLen);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(read.getMappedRange(0, byteLen).slice(0));
    read.unmap(); read.destroy();
    return result;
  }

  async readActivations(): Promise<Float32Array> {
    const byteLen = this.totalActivations * 4;
    const read    = this.device.createBuffer({ size: Math.max(byteLen, 32), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.activationsBuf, 0, read, 0, byteLen);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(read.getMappedRange(0, byteLen).slice(0));
    read.unmap(); read.destroy();
    return result;
  }

  // ── Helpers ──────────────────────────────────────────────────────────────

  private writeReduceParams(
    sec: number, sectionBase: number, neuronSize: number, batchSize: number, meanOffset: number,
  ): void {
    this.device.queue.writeBuffer(
      this.reduceParamsBufs[sec], 0,
      new Uint32Array([sectionBase, neuronSize, batchSize, meanOffset, 0, 0, 0, 0]),
    );
  }

  private upload(data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
    const buf = this.device.createBuffer({
      size:  Math.max(data.byteLength, 32),
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    return buf;
  }
}
