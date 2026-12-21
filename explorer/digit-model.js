"use strict";
// Shared by index.html (explorer), digit-app.html and arena.html: reading a model.json that
// students save from Python, the forward pass, and the preprocessing of a drawn digit.
// A dropped file is parsed with JSON.parse and checked; nothing in it is executed and
// nothing leaves the browser.
const DigitModel = (() => {
  function numbers(row, width, name) {
    if (!Array.isArray(row) || row.length !== width) throw new Error(`${name} の形が違います`);
    if (!row.every(v => typeof v === "number" && Number.isFinite(v))) throw new Error(`${name} に数でない値（nan など）があります`);
    return row;
  }

  function matrix(rows, height, width, name) {
    if (!Array.isArray(rows) || rows.length !== height) throw new Error(`${name} の形が違います（${height} 行必要）`);
    return rows.map(row => numbers(row, width, name));
  }

  // A model as the NumPy code saves it: the network itself, a list of two layers
  // [{W: m x 785}, {W: 10 x (m + 1)}], one row per node and the bias b as the last column; the
  // width m is free. Returned split into the weights W1, W2 and the biases b1, b2 (plain lists of
  // numbers), which the forward pass below uses. Files in an older layout are refused with a
  // message, not converted. A sample is displayed under the name the caller passes.
  function check(d, name) {
    if (d !== null && typeof d === "object" && !Array.isArray(d) && "W1" in d)
      throw new Error("古い形の model.json です（W1、b1、W2、b2）。今のスライドのコードで学習し、保存し直してください");
    if (!Array.isArray(d) || d.length !== 2) throw new Error("JSON の中身が、2層分の W を並べたリストではありません");
    for (const layer of d) if (layer === null || typeof layer !== "object" || !Array.isArray(layer.W)) throw new Error("W がない層があります");
    const m = d[0].W.length;
    if (m === 0) throw new Error("隠れ層の W が空です");
    const hidden = matrix(d[0].W, m, 785, "隠れ層の W"), output = matrix(d[1].W, 10, m + 1, "出力層の W");
    return {
      name,
      W1: hidden.map(row => row.slice(0, 784)), b1: hidden.map(row => row[784]),
      W2: output.map(row => row.slice(0, m)), b2: output.map(row => row[m]),
    };
  }

  function parse(text, fileName) {
    let d;
    try { d = JSON.parse(text); } catch (e) {
      throw new Error(/\b(NaN|Infinity)\b/.test(text) ? "nan か inf が含まれています（学習に失敗しています）" : "JSON として読めません");
    }
    return check(d, fileName);
  }

  // the same calculation as the NumPy forward; returns the 10 probabilities
  function forward(model, x) {
    const { W1, b1, W2, b2 } = model;
    const H = [], Z2 = [];
    for (let j = 0; j < b1.length; j++) {
      let z = b1[j];
      for (let i = 0; i < x.length; i++)
        z += W1[j][i] * x[i];
      H.push(Math.max(0, z));
    }
    for (let k = 0; k < b2.length; k++) {
      let z = b2[k];
      for (let j = 0; j < H.length; j++)
        z += W2[k][j] * H[j];
      Z2.push(z);
    }
    const top = Math.max(...Z2);
    const E = Z2.map(z => Math.exp(z - top));
    const sum = E.reduce((a, e) => a + e, 0);
    return E.map(e => e / sum);
  }

  // What is drawn (opaque) on a square canvas, in the form of MNIST: cropped, long side 20,
  // centre of mass in the middle. 784 values in 0..1, or null when nothing is drawn.
  function read(canvas) {
    const N = canvas.width;
    const d = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data;
    let top = N, bottom = -1, left = N, right = -1;
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) if (d[(r * N + c) * 4 + 3] > 76) {
      top = Math.min(top, r); bottom = Math.max(bottom, r);
      left = Math.min(left, c); right = Math.max(right, c);
    }
    if (bottom < 0) return null;
    const h = bottom - top + 1, w = right - left + 1, s = 20 / Math.max(h, w);
    const sh = Math.max(1, Math.round(h * s)), sw = Math.max(1, Math.round(w * s));
    const small = document.createElement("canvas");
    small.width = small.height = 28;
    const g = small.getContext("2d");
    g.drawImage(canvas, left, top, w, h, Math.floor((28 - sw) / 2), Math.floor((28 - sh) / 2), sw, sh);
    const a = g.getImageData(0, 0, 28, 28).data;
    let sum = 0, cy = 0, cx = 0;
    for (let i = 0; i < 784; i++) {
      const v = a[i * 4 + 3];
      sum += v; cy += v * Math.floor(i / 28); cx += v * (i % 28);
    }
    const dy = Math.round(14 - cy / sum), dx = Math.round(14 - cx / sum), x = new Array(784).fill(0);
    for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++)
      x[((r + dy + 28) % 28) * 28 + (c + dx + 28) % 28] = a[(r * 28 + c) * 4 + 3] / 255;
    return x;
  }

  // The whole canvas shrunk to 28x28, the digit where it was drawn: 784 values in 0..1, or null when
  // nothing is drawn.
  function shrink(canvas) {
    const small = document.createElement("canvas");
    small.width = small.height = 28;
    const g = small.getContext("2d");
    g.imageSmoothingQuality = "high";    // average the pixels: the canvas is about 10 times as wide
    g.drawImage(canvas, 0, 0, 28, 28);
    const a = g.getImageData(0, 0, 28, 28).data;
    const x = Array.from({ length: 784 }, (_, i) => a[i * 4 + 3] / 255);
    return x.some(v => v > 0) ? x : null;
  }

  // For each of 28 output pixels, the source pixels it is made of and their weights: the bicubic filter
  // of Pillow's Image.resize, which the Python code uses, so that both feed the NN the same values.
  function bicubicWeights(n) {
    const cubic = t => t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0;
    const scale = n / 28, stretch = Math.max(scale, 1);
    return Array.from({ length: 28 }, (_, k) => {
      const mid = (k + 0.5) * scale;
      const from = Math.max(Math.trunc(mid - 2 * stretch + 0.5), 0), to = Math.min(Math.trunc(mid + 2 * stretch + 0.5), n);
      const w = [];
      for (let i = from; i < to; i++) w.push(cubic(Math.abs(i - mid + 0.5) / stretch));
      const sum = w.reduce((a, v) => a + v, 0);
      return { from, w: w.map(v => v / sum) };
    });
  }

  // normalize_data of digit-app.qmd for one 28x28 image: cut out the range of the pixels that are not 0
  // and enlarge it to 28x28
  function normalize(x) {
    const at = (r, c) => Math.round(x[r * 28 + c] * 255);
    let top = 28, bottom = -1, left = 28, right = -1;
    for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) if (at(r, c) > 0) {
      top = Math.min(top, r); bottom = Math.max(bottom, r);
      left = Math.min(left, c); right = Math.max(right, c);
    }
    if (bottom < 0) throw new Error("normalize: the image is empty");
    const byte = v => Math.min(Math.max(Math.floor(v + 0.5), 0), 255);
    const across = bicubicWeights(right - left + 1), down = bicubicWeights(bottom - top + 1);
    const wide = [];    // the rows of the range, each 28 values wide
    for (let r = top; r <= bottom; r++)
      wide.push(across.map(({ from, w }) => byte(w.reduce((a, v, i) => a + v * at(r, left + from + i), 0))));
    const out = [];
    for (const { from, w } of down) for (let c = 0; c < 28; c++)
      out.push(byte(w.reduce((a, v, i) => a + v * wide[from + i][c], 0)) / 255);
    return out;
  }

  // 784 values in 0..1 as a 28x28 canvas, black ink on white paper
  function paint(canvas, x) {
    canvas.width = canvas.height = 28;
    const g = canvas.getContext("2d"), im = g.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      im.data.fill(255 - Math.round(x[i] * 255), i * 4, i * 4 + 3);
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }

  // One entry point for model.json files: a button and drag & drop anywhere on the page.
  // Files that cannot be read are reported by name; the readable ones still arrive.
  function acceptFiles({ button, multiple, onModels, showErrors }) {
    const input = document.createElement("input");
    input.type = "file"; input.accept = ".json,application/json"; input.multiple = multiple;
    const read = async files => {
      const models = [], errors = [];
      for (const f of multiple ? files : files.slice(0, 1)) {
        try { models.push(parse(await f.text(), f.name.replace(/\.json$/i, ""))); }
        catch (e) { errors.push(`${f.name}：${e.message}`); }
      }
      showErrors(errors.join("\n"));
      if (models.length) onModels(models);
    };
    button.onclick = () => input.click();
    input.onchange = () => { const files = [...input.files]; input.value = ""; read(files); };
    document.addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("drop"); });
    document.addEventListener("dragleave", e => { if (e.relatedTarget === null) document.body.classList.remove("drop"); });
    document.addEventListener("drop", e => {
      e.preventDefault();
      document.body.classList.remove("drop");
      if (e.dataTransfer.files.length) read([...e.dataTransfer.files]);
    });
    return read;
  }

  return { check, parse, forward, read, shrink, normalize, paint, acceptFiles };
})();
