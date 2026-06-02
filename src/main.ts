import { NetworkRenderer, NetworkConfig } from './network-renderer';
import { createCamera, setupCameraControls } from './camera';
import { generateDataset, Sample } from './dataset';
import { ForwardPass } from './forward-pass';

async function init() {
  const errorEl = document.getElementById('error')!;

  if (!navigator.gpu) {
    errorEl.textContent = 'WebGPU is not supported in this browser. Use Chrome 113+ or Edge 113+.';
    return;
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    errorEl.textContent = 'No WebGPU adapter found.';
    return;
  }

  const device = await adapter.requestDevice();

  const canvas = document.getElementById('webgpu-canvas') as HTMLCanvasElement;
  const dpr = window.devicePixelRatio || 1;
  const cssWidth  = canvas.clientWidth  || 1100;
  const cssHeight = canvas.clientHeight || 600;
  canvas.width  = Math.round(cssWidth  * dpr);
  canvas.height = Math.round(cssHeight * dpr);

  const context = canvas.getContext('webgpu') as unknown as GPUCanvasContext;
  const format  = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format });

  // Camera
  const camera = createCamera();
  const cameraUniformBuffer = device.createBuffer({
    size: 16, // vec2f position + f32 zoom + f32 padding
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  function updateCameraUniform() {
    device.queue.writeBuffer(
      cameraUniformBuffer, 0,
      new Float32Array([camera.x, camera.y, camera.zoom, 0.0]),
    );
  }
  updateCameraUniform();

  // Bind group layout: binding 0 = neuron storage, binding 1 = edge storage, binding 2 = camera uniform
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
    ],
  });

  const renderer = new NetworkRenderer(device, context, format, bindGroupLayout, cameraUniformBuffer);
  let forwardPass: ForwardPass | null = null;

  // Camera controls wired after renderer exists so re-render fires on move
  setupCameraControls(canvas, camera, () => {
    updateCameraUniform();
    renderer.render();
  });

  // ── UI wiring ────────────────────────────────────────────────────────────

  const inputSizeEl  = document.getElementById('input-size')  as HTMLInputElement;
  const numLayersEl  = document.getElementById('num-layers')  as HTMLInputElement;
  const layerSizesEl = document.getElementById('layer-sizes') as HTMLDivElement;
  const buildBtn     = document.getElementById('build-btn')   as HTMLButtonElement;

  function clamp(v: number, lo: number, hi: number) { return Math.max(lo, Math.min(hi, v)); }

  function rebuildLayerInputs(count: number) {
    layerSizesEl.innerHTML = '';
    for (let i = 0; i < count; i++) {
      const inp = document.createElement('input');
      inp.type  = 'number';
      inp.value = '4';
      inp.min   = '1';
      inp.max   = '10';
      inp.title = `Hidden layer ${i + 1} size`;
      layerSizesEl.appendChild(inp);
    }
  }

  function readConfig(): NetworkConfig {
    const inputSize = clamp(parseInt(inputSizeEl.value) || 2, 1, 10);
    const numLayers = clamp(parseInt(numLayersEl.value) || 1, 1, 10);
    const inputs = layerSizesEl.querySelectorAll('input');
    const hiddenLayerSizes: number[] = [];
    for (let i = 0; i < numLayers; i++) {
      const v = inputs[i] ? clamp(parseInt((inputs[i] as HTMLInputElement).value) || 4, 1, 10) : 4;
      hiddenLayerSizes.push(v);
    }
    return { inputSize, hiddenLayerSizes };
  }

  numLayersEl.addEventListener('change', () => {
    rebuildLayerInputs(clamp(parseInt(numLayersEl.value) || 1, 1, 10));
  });

  function buildAndWire() {
    lossHistory = [];
    drawLossChart();
    const config   = readConfig();
    const allSizes = [config.inputSize, ...config.hiddenLayerSizes, 1];
    forwardPass    = new ForwardPass(device, allSizes);
    renderer.buildNetwork(config);
    renderer.setWeightsBuf(forwardPass.weightsBuf, forwardPass.layerWeightOffsets);
    renderer.render();
  }

  buildBtn.addEventListener('click', buildAndWire);

  const datasetBtn     = document.getElementById('dataset-btn')     as HTMLButtonElement;
  const datasetSection = document.getElementById('dataset-section') as HTMLDivElement;
  const datasetTable   = document.getElementById('dataset-table')   as HTMLTableElement;

  let currentSamples: Sample[] = [];

  function renderDatasetTable(samples: Sample[], inputSize: number, preds?: number[]) {
    const headers = Array.from({ length: inputSize }, (_, i) => `x${i + 1}`).concat('y');
    if (preds) headers.push('ŷ');
    datasetTable.innerHTML =
      `<tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr>` +
      samples.map((s, i) => {
        const predCell = preds
          ? `<td style="color:${Math.round(preds[i]) === s.label ? '#6fbf73' : '#ff6b6b'}">${preds[i].toFixed(3)}</td>`
          : '';
        return `<tr>${s.inputs.map(v => `<td>${v}</td>`).join('')}<td>${s.label}</td>${predCell}</tr>`;
      }).join('');
    datasetSection.style.display = 'block';
  }

  datasetBtn.addEventListener('click', () => {
    const config  = readConfig();
    currentSamples = generateDataset(config.inputSize);
    renderDatasetTable(currentSamples, config.inputSize);
    lossHistory = [];
    drawLossChart();
  });

  const lrEl    = document.getElementById('lr')        as HTMLInputElement;
  const itersEl = document.getElementById('iters')     as HTMLInputElement;
  const speedEl = document.getElementById('speed')     as HTMLInputElement;
  const trainBtn = document.getElementById('train-btn') as HTMLButtonElement;
  const stepBtn  = document.getElementById('step-btn')  as HTMLButtonElement;

  const lossCanvas = document.getElementById('loss-canvas') as HTMLCanvasElement;
  const lossCtx    = lossCanvas.getContext('2d')!;
  let lossHistory: number[] = [];

  function drawLossChart() {
    const W = lossCanvas.width, H = lossCanvas.height;
    const PL = 44, PR = 12, PT = 10, PB = 22;
    const cw = W - PL - PR, ch = H - PT - PB;

    lossCtx.clearRect(0, 0, W, H);
    lossCtx.fillStyle = '#0a0812';
    lossCtx.fillRect(0, 0, W, H);

    if (lossHistory.length === 0) {
      lossCtx.fillStyle = '#2d1f45';
      lossCtx.font = '11px "Segoe UI", sans-serif';
      lossCtx.textAlign = 'center';
      lossCtx.fillText('Loss will appear here during training', W / 2, H / 2 + 4);
      return;
    }

    const maxLoss = Math.max(...lossHistory, 0.01);

    lossCtx.strokeStyle = '#1e1535';
    lossCtx.lineWidth = 1;
    lossCtx.beginPath();
    lossCtx.moveTo(PL, PT); lossCtx.lineTo(PL, PT + ch); lossCtx.lineTo(PL + cw, PT + ch);
    lossCtx.stroke();

    lossCtx.fillStyle = '#7b5fa0';
    lossCtx.font = '9px monospace';
    lossCtx.textAlign = 'right';
    lossCtx.fillText(maxLoss.toFixed(2), PL - 4, PT + 9);
    lossCtx.fillText('0', PL - 4, PT + ch);

    const n = lossHistory.length;
    lossCtx.strokeStyle = '#ff2d9b';
    lossCtx.lineWidth = 1.5;
    lossCtx.shadowColor = '#ff2d9b';
    lossCtx.shadowBlur = 4;
    lossCtx.beginPath();
    lossHistory.forEach((loss, i) => {
      const x = PL + (i / Math.max(n - 1, 1)) * cw;
      const y = PT + ch - (loss / maxLoss) * ch;
      if (i === 0) lossCtx.moveTo(x, y); else lossCtx.lineTo(x, y);
    });
    lossCtx.stroke();
    lossCtx.shadowBlur = 0;

    lossCtx.fillStyle = '#ff2d9b';
    lossCtx.font = '10px monospace';
    lossCtx.textAlign = 'left';
    lossCtx.fillText(`loss ${lossHistory[n - 1].toFixed(4)}  epoch ${n}`, PL + 4, PT + 12);
  }

  // Batch viz update + BCE loss. Shared by Train and Step.
  async function updateViz(): Promise<Float32Array> {
    forwardPass!.runBatch(currentSamples.map(s => s.inputs));
    const [{ mean, variance }, deltas, outputs] = await Promise.all([
      forwardPass!.readMeanVar(),
      forwardPass!.readDeltas(),
      forwardPass!.readBatchOutputs(),
    ]);
    renderer.updateActivationsBatch(mean, variance);
    renderer.updateEdgeGradients(deltas);
    renderer.render();

    const bce = outputs.reduce((sum, p, i) => {
      const y = currentSamples[i].label;
      const q = Math.max(1e-7, Math.min(1 - 1e-7, p));
      return sum - y * Math.log(q) - (1 - y) * Math.log(1 - q);
    }, 0) / outputs.length;
    lossHistory.push(bce);
    drawLossChart();
    if (lossHistory.length <= 5 || lossHistory.length % 100 === 0) {
      console.log(`epoch ${lossHistory.length}  outputs: [${Array.from(outputs).map(v => v.toFixed(3)).join(', ')}]  loss: ${bce.toFixed(4)}`);
    }
    return outputs;
  }

  let stopTraining = false;

  trainBtn.addEventListener('click', async () => {
    if (stopTraining === false && trainBtn.textContent?.startsWith('Stop')) {
      stopTraining = true;
      return;
    }

    if (!forwardPass) { alert('Build the network first.'); return; }
    if (currentSamples.length === 0) { alert('Generate a dataset first.'); return; }

    const lr    = parseFloat(lrEl.value)  || 0.01;
    const iters = parseInt(itersEl.value) || 1000;

    renderer.setShowWeights(true);
    stopTraining = false;
    trainBtn.textContent = 'Stop';

    let epochsDone = 0;
    while (epochsDone < iters && !stopTraining) {
      const speed = Math.max(1, parseInt(speedEl.value) || 1);
      const epochsThisFrame = Math.min(speed, iters - epochsDone);
      for (let e = 0; e < epochsThisFrame; e++) {
        for (const s of currentSamples) {
          forwardPass.run(s.inputs);
          forwardPass.backward(s.label, lr);
        }
        epochsDone++;
      }
      await updateViz();
      trainBtn.textContent = `Stop  (${epochsDone} / ${iters})`;
      await new Promise<void>(r => requestAnimationFrame(() => r()));
    }

    renderer.clearEdgeGradients();
    trainBtn.textContent = 'Train';
    stopTraining = false;
    const finalOutputs = await updateViz();
    renderDatasetTable(currentSamples, currentSamples[0].inputs.length, Array.from(finalOutputs));
  });

  stepBtn.addEventListener('click', async () => {
    if (trainBtn.textContent?.startsWith('Stop')) return;
    if (!forwardPass) { alert('Build the network first.'); return; }
    if (currentSamples.length === 0) { alert('Generate a dataset first.'); return; }

    const lr = parseFloat(lrEl.value) || 0.01;
    renderer.setShowWeights(true);
    for (const s of currentSamples) {
      forwardPass.run(s.inputs);
      forwardPass.backward(s.label, lr);
    }
    await updateViz();
  });

  // Initial render
  rebuildLayerInputs(parseInt(numLayersEl.value) || 2);
  buildAndWire();
}

init();
