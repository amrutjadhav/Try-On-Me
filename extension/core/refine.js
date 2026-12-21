// Image refinements for the try-on playground: edge matting, shading/colour transfer,
// silhouette profiles and LaMa inpainting. All on-device.

const ORT_URL = new URL('../vendor/ort/ort.webgpu.bundle.min.mjs', import.meta.url).href;
const LAMA_URL = 'https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx';
const LAMA_SIZE = 512;

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

export function luminance(data, n) {
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) L[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
  return L;
}

// ---------- guided filter (edge-aware alpha refinement) ----------
function boxFilter(src, w, h, r) {
  const W = w + 1;
  const I = new Float64Array(W * (h + 1));
  for (let y = 0; y < h; y++) {
    let row = 0;
    for (let x = 0; x < w; x++) {
      row += src[y * w + x];
      I[(y + 1) * W + x + 1] = I[y * W + x + 1] + row;
    }
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(h, y + r + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(w, x + r + 1);
      const s = I[y1 * W + x1] - I[y0 * W + x1] - I[y1 * W + x0] + I[y0 * W + x0];
      out[y * w + x] = s / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

function guidedFilter(I, p, w, h, r, eps) {
  const n = w * h;
  const II = new Float32Array(n), Ip = new Float32Array(n);
  for (let i = 0; i < n; i++) { II[i] = I[i] * I[i]; Ip[i] = I[i] * p[i]; }
  const mI = boxFilter(I, w, h, r), mp = boxFilter(p, w, h, r);
  const mII = boxFilter(II, w, h, r), mIp = boxFilter(Ip, w, h, r);
  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = mII[i] - mI[i] * mI[i], c = mIp[i] - mI[i] * mp[i];
    a[i] = c / (v + eps); b[i] = mp[i] - a[i] * mI[i];
  }
  const ma = boxFilter(a, w, h, r), mb = boxFilter(b, w, h, r);
  const q = new Float32Array(n);
  for (let i = 0; i < n; i++) q[i] = ma[i] * I[i] + mb[i];
  return q;
}

// Refine a coarse 0/255 mask against the image so it snaps to real edges (hair, collars, cuffs).
// 1) band of width r around the mask edge is "unknown"; 2) each unknown pixel is classified by
// colour distance to the local mean of definitely-inside vs definitely-outside pixels;
// 3) a small guided filter feathers the result along image edges.
export function refineAlpha(imageData, alpha, w, h) {
  const n = w * h;
  const p = new Float32Array(n);
  for (let i = 0; i < n; i++) p[i] = alpha[i] > 127 ? 1 : 0;
  // radius must exceed the coarse mask's misalignment (segformer masks are upsampled ~4-8x)
  const r = Math.max(4, Math.round(Math.min(w, h) / 80));
  const cover = boxFilter(p, w, h, r);
  const inside = new Float32Array(n), outside = new Float32Array(n);
  for (let i = 0; i < n; i++) { inside[i] = cover[i] > 0.999 ? 1 : 0; outside[i] = cover[i] < 0.001 ? 1 : 0; }
  const R = r * 2;
  const cntIn = boxFilter(inside, w, h, R), cntOut = boxFilter(outside, w, h, R);
  const meanIn = [], meanOut = [];
  for (let c = 0; c < 3; c++) {
    const ch = new Float32Array(n), chIn = new Float32Array(n), chOut = new Float32Array(n);
    for (let i = 0; i < n; i++) { ch[i] = imageData[i * 4 + c]; chIn[i] = ch[i] * inside[i]; chOut[i] = ch[i] * outside[i]; }
    meanIn.push(boxFilter(chIn, w, h, R)); meanOut.push(boxFilter(chOut, w, h, R));
  }
  const q0 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (inside[i] || outside[i] || cntIn[i] < 1e-3 || cntOut[i] < 1e-3) { q0[i] = p[i]; continue; }
    let dIn = 0, dOut = 0;
    for (let c = 0; c < 3; c++) {
      const v = imageData[i * 4 + c];
      dIn += (v - meanIn[c][i] / cntIn[i]) ** 2;
      dOut += (v - meanOut[c][i] / cntOut[i]) ** 2;
    }
    dIn = Math.sqrt(dIn); dOut = Math.sqrt(dOut);
    // similar colours on both sides (low contrast) -> keep the original mask
    q0[i] = dIn + dOut < 20 ? p[i] : dOut / (dIn + dOut);
  }
  const I = luminance(imageData, n);
  const q = guidedFilter(I, q0, w, h, 2, 1e-3);
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const v = q[i] < 0.05 ? 0 : q[i] > 0.95 ? 1 : q[i];
    out[i] = Math.round(v * 255);
  }
  return out;
}

// Colour decontamination: soft-edge pixels (0 < alpha < 250) still contain the colour of what
// was behind them in the source photo (e.g. the model's neck skin around a collar). Replace their
// RGB with the local mean of solid foreground pixels so edges carry only garment colour.
export function decontaminate(data, w, h, r = 4) {
  const n = w * h;
  const solid = new Float32Array(n);
  for (let i = 0; i < n; i++) solid[i] = data[i * 4 + 3] >= 250 ? 1 : 0;
  const cnt = boxFilter(solid, w, h, r);
  const means = [0, 1, 2].map((c) => {
    const ch = new Float32Array(n);
    for (let i = 0; i < n; i++) ch[i] = data[i * 4 + c] * solid[i];
    return boxFilter(ch, w, h, r);
  });
  for (let i = 0; i < n; i++) {
    const a = data[i * 4 + 3];
    if (a === 0 || a >= 250 || cnt[i] < 1e-3) continue;
    for (let c = 0; c < 3; c++) data[i * 4 + c] = means[c][i] / cnt[i];
  }
}

// ---------- shading transfer ----------
// From the person's original clothes: fine folds (small/large blur ratio) and broad lighting
// (large blur / mean), computed with masked (normalised) blurs. 1.0 outside the clothes.
export function buildShading(canvas, hole, w, h) {
  const n = w * h;
  const d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  const L = luminance(d, n);
  const src = makeCanvas(w, h);
  const sctx = src.getContext('2d');
  const id = sctx.createImageData(w, h);
  let sum = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    const v = Math.round(L[i] * 255);
    id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v;
    id.data[i * 4 + 3] = hole[i] ? 255 : 0;
    if (hole[i]) { sum += L[i]; cnt++; }
  }
  sctx.putImageData(id, 0, 0);
  const shade = new Float32Array(n).fill(1);
  if (cnt < 100) return shade;
  const mean = sum / cnt;
  const blurred = (px) => {
    const c = makeCanvas(w, h);
    const ctx = c.getContext('2d');
    ctx.filter = `blur(${px}px)`;
    ctx.drawImage(src, 0, 0);
    return ctx.getImageData(0, 0, w, h).data;   // un-premultiplied => normalised convolution
  };
  const fine = blurred(2), broad = blurred(Math.max(8, Math.round(w / 25)));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  for (let i = 0; i < n; i++) {
    if (!hole[i] || broad[i * 4 + 3] < 8 || fine[i * 4 + 3] < 8) continue;
    const f = fine[i * 4] / Math.max(1, broad[i * 4]);
    const l = broad[i * 4] / 255 / Math.max(0.02, mean);
    shade[i] = Math.pow(clamp(f, 0.6, 1.5), 0.5) * Math.pow(clamp(l, 0.7, 1.3), 0.6);
  }
  return shade;
}

// Gray-world white balance + exposure match between the garment photo and the person photo
export function colourGains(personCanvas, garmentCanvas) {
  const mean = (c) => {
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let r = 0, g = 0, b = 0, n = 0;
    for (let i = 0; i < d.length; i += 16) { r += d[i]; g += d[i + 1]; b += d[i + 2]; n++; }
    return [r / n, g / n, b / n];
  };
  const P = mean(personCanvas), G = mean(garmentCanvas);
  const pg = (P[0] + P[1] + P[2]) / 3, gg = (G[0] + G[1] + G[2]) / 3;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const expo = clamp(Math.pow(pg / gg, 0.25), 0.88, 1.12);
  return [0, 1, 2].map((c) => expo * clamp(Math.pow((P[c] / pg) / (G[c] / gg), 0.5), 0.92, 1.08));
}

// Apply gains * shade to every visible pixel of an RGBA buffer (in place)
export function applyTone(data, shade, gains) {
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    if (!data[i + 3]) continue;
    const s = shade ? shade[p] : 1;
    data[i] = Math.min(255, data[i] * gains[0] * s);
    data[i + 1] = Math.min(255, data[i + 1] * gains[1] * s);
    data[i + 2] = Math.min(255, data[i + 2] * gains[2] * s);
  }
}

// ---------- silhouette profile ----------
function segDist(p, A, B) {
  const vx = B.x - A.x, vy = B.y - A.y, L2 = vx * vx + vy * vy || 1;
  const t = Math.max(0, Math.min(1, ((p.x - A.x) * vx + (p.y - A.y) * vy) / L2));
  return Math.hypot(p.x - (A.x + t * vx), p.y - (A.y + t * vy));
}

// Torso run in row y: expand from the torso centre line while inside `mask` and away from arms.
// arms: [{A,B,r}]. Returns {l, r} (pixel x) or null.
export function torsoRun(mask, w, y, cx, arms) {
  const yi = Math.round(y), xi = Math.round(cx);
  if (yi < 0 || xi < 0 || xi >= w) return null;
  const ok = (x) => mask[yi * w + x] && !arms.some((a) => segDist({ x, y: yi }, a.A, a.B) < a.r);
  if (!ok(xi)) return null;
  let l = xi, r = xi;
  while (l > 0 && ok(l - 1)) l--;
  while (r < w - 1 && ok(r + 1)) r++;
  return { l, r };
}

// Lowest face pixel near the face centre (chin), in mask coordinates
export function chinPoint(face, w, h) {
  if (!face) return null;
  let x0 = w, x1 = -1;
  for (let i = 0; i < face.length; i++) if (face[i] > 127) { const x = i % w; if (x < x0) x0 = x; if (x > x1) x1 = x; }
  if (x1 < 0) return null;
  const cx = (x0 + x1) / 2, half = (x1 - x0) * 0.2;
  let best = null;
  for (let i = 0; i < face.length; i++) if (face[i] > 127) {
    const x = i % w, y = (i / w) | 0;
    if (Math.abs(x - cx) < half && (!best || y > best.y)) best = { x, y };
  }
  return best;
}

// ---------- LaMa inpainting ----------
let lamaSession = null, ort = null;
async function getLama(onStatus) {
  if (lamaSession) return lamaSession;
  ort = await import(ORT_URL);
  ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
  // download once, keep in the Cache API (stays on this device)
  const cache = await caches.open('tryon-models');
  let resp = await cache.match(LAMA_URL);
  if (!resp) {
    onStatus?.('Downloading LaMa inpainting model (93 MB, first use only)...');
    const r = await fetch(LAMA_URL);
    if (!r.ok) throw new Error('LaMa download failed: ' + r.status);
    await cache.put(LAMA_URL, r.clone());
    resp = r;
  }
  lamaBuf = await resp.arrayBuffer();
  onStatus?.('Loading LaMa model...');
  return lamaSessionOn(['webgpu', 'wasm']);
}

let lamaBuf = null, lamaEp = null;
async function lamaSessionOn(eps) {
  for (const ep of eps) {
    try {
      lamaSession = await ort.InferenceSession.create(lamaBuf, { executionProviders: [ep] });
      lamaEp = ep;
      console.info('LaMa running on', ep);
      return lamaSession;
    } catch (e) { console.warn('LaMa', ep, 'failed', e); }
  }
  throw new Error('LaMa could not start on WebGPU or wasm');
}

// Fill `hole` (Uint8 1/0) in `canvas` with LaMa; returns a new canvas (original outside the hole)
export async function inpaintLama(canvas, hole, onStatus) {
  const w = canvas.width, h = canvas.height;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let i = 0; i < hole.length; i++) if (hole[i]) {
    const x = i % w, y = (i / w) | 0;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return canvas;
  // square crop around the hole with context margin
  const side = Math.min(Math.max(w, h), Math.round(Math.max(x1 - x0, y1 - y0) * 1.25) + 32);
  const cx = Math.round((x0 + x1) / 2 - side / 2), cy = Math.round((y0 + y1) / 2 - side / 2);
  const sx = Math.max(0, Math.min(w - side, cx)), sy = Math.max(0, Math.min(h - side, cy));
  const sw = Math.min(side, w), sh = Math.min(side, h);

  const S = LAMA_SIZE;
  const ic = makeCanvas(S, S), mc = makeCanvas(S, S);
  ic.getContext('2d').drawImage(canvas, sx, sy, sw, sh, 0, 0, S, S);
  const holeC = makeCanvas(w, h);
  const hid = holeC.getContext('2d').createImageData(w, h);
  for (let i = 0; i < hole.length; i++) if (hole[i]) { hid.data[i * 4] = 255; hid.data[i * 4 + 3] = 255; }
  holeC.getContext('2d').putImageData(hid, 0, 0);
  mc.getContext('2d').drawImage(holeC, sx, sy, sw, sh, 0, 0, S, S);

  const session = await getLama(onStatus);
  onStatus?.('Inpainting background (LaMa)...');
  const id = ic.getContext('2d').getImageData(0, 0, S, S).data;
  const md = mc.getContext('2d').getImageData(0, 0, S, S).data;
  const img = new Float32Array(3 * S * S), msk = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) {
    img[i] = id[i * 4] / 255; img[S * S + i] = id[i * 4 + 1] / 255; img[2 * S * S + i] = id[i * 4 + 2] / 255;
    msk[i] = md[i * 4 + 3] > 0 ? 1 : 0;
  }
  const feeds = {};
  const [nImg, nMask] = session.inputNames.includes('image') ? ['image', 'mask'] : session.inputNames;
  feeds[nImg] = new ort.Tensor('float32', img, [1, 3, S, S]);
  feeds[nMask] = new ort.Tensor('float32', msk, [1, 1, S, S]);
  let res;
  try {
    res = await session.run(feeds);
  } catch (e) {
    // some LaMa ops (FFT conv) have no WebGPU kernel: rerun on CPU (wasm)
    if (lamaEp !== 'webgpu') throw e;
    console.warn('LaMa WebGPU run failed, retrying on wasm', e);
    onStatus?.('Inpainting on CPU (slower)...');
    lamaSession = null;
    res = await (await lamaSessionOn(['wasm'])).run(feeds);
  }
  const out = res[Object.keys(res)[0]].data;
  let mx = 0;
  for (let i = 0; i < out.length; i += 97) mx = Math.max(mx, out[i]);
  const k = mx <= 1.5 ? 255 : 1;   // model may return 0..1 or 0..255

  const oc = makeCanvas(S, S);
  const octx = oc.getContext('2d');
  const od = octx.createImageData(S, S);
  for (let i = 0; i < S * S; i++) {
    od.data[i * 4] = out[i] * k; od.data[i * 4 + 1] = out[S * S + i] * k; od.data[i * 4 + 2] = out[2 * S * S + i] * k;
    od.data[i * 4 + 3] = 255;
  }
  octx.putImageData(od, 0, 0);

  // paste back only inside the hole
  const up = makeCanvas(w, h);
  up.getContext('2d').drawImage(oc, 0, 0, S, S, sx, sy, sw, sh);
  const ud = up.getContext('2d').getImageData(0, 0, w, h).data;
  const result = makeCanvas(w, h);
  const rctx = result.getContext('2d');
  rctx.drawImage(canvas, 0, 0);
  const rd = rctx.getImageData(0, 0, w, h);
  for (let i = 0; i < hole.length; i++) {
    const x = i % w, y = (i / w) | 0;
    if (hole[i] && x >= sx && x < sx + sw && y >= sy && y < sy + sh) {
      rd.data[i * 4] = ud[i * 4]; rd.data[i * 4 + 1] = ud[i * 4 + 1]; rd.data[i * 4 + 2] = ud[i * 4 + 2];
    }
  }
  rctx.putImageData(rd, 0, 0);
  return result;
}
