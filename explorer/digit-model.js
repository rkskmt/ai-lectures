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

  // A model as the NumPy code saves it: {name, W1 (m x 784), b1 (m x 1), W2 (10 x m), b2 (10 x 1)},
  // one row per node and the biases as columns; the width m is free. Returned with b1 and b2 as
  // plain lists of numbers. Files saved before the decks used this layout (W1 784 x m, b1 a plain
  // list) are refused with a message, not converted.
  function check(d, fallbackName) {
    if (d === null || typeof d !== "object") throw new Error("JSON の中身が辞書ではありません");
    for (const key of ["W1", "b1", "W2", "b2"]) if (!Array.isArray(d[key])) throw new Error(`${key} がありません`);
    const m = d.b1.length;
    if (m === 0) throw new Error("b1 が空です");
    if (typeof d.b1[0] === "number") throw new Error("古い形の model.json です（W1 が 784 行）。今のスライドのコードで学習し、保存し直してください");
    return {
      name: typeof d.name === "string" && d.name.trim() !== "" ? d.name.trim() : fallbackName,
      W1: matrix(d.W1, m, 784, "W1"), b1: matrix(d.b1, m, 1, "b1").map(row => row[0]),
      W2: matrix(d.W2, 10, m, "W2"), b2: matrix(d.b2, 10, 1, "b2").map(row => row[0]),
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

  return { check, parse, forward, read, paint, acceptFiles };
})();
