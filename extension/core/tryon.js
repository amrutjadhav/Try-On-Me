// Try-on pipeline (shared by the playground and the extension's offscreen document).
// All libraries are local (vendor/): MV3 extension pages may not load remote scripts.
import { pipeline, env } from '../vendor/transformers/transformers.min.js';
import { PoseLandmarker, FilesetResolver } from '../vendor/mediapipe/vision_bundle.mjs';

import { refineAlpha, decontaminate, buildShading, colourGains, applyTone, torsoRun, chinPoint, inpaintLama } from './refine.js';

env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = new URL('../vendor/transformers/', import.meta.url).href;

const SEG_MODEL = 'Xenova/segformer_b2_clothes';
const MP_WASM = new URL('../vendor/mediapipe/wasm', import.meta.url).href;
// heavy = most accurate MediaPipe pose model (~31 MB, downloaded once)
const POSE_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task';
const MAX_DIM = 1024;

export const COLORS = {
  'Hat': [255, 128, 0], 'Hair': [139, 69, 19], 'Sunglasses': [0, 0, 0],
  'Upper-clothes': [255, 0, 0], 'Skirt': [255, 0, 255], 'Pants': [0, 0, 255],
  'Dress': [255, 105, 180], 'Belt': [255, 255, 0], 'Left-shoe': [0, 255, 255],
  'Right-shoe': [0, 200, 200], 'Face': [255, 220, 177], 'Left-leg': [0, 255, 0],
  'Right-leg': [0, 200, 0], 'Left-arm': [150, 255, 150], 'Right-arm': [100, 220, 100],
  'Bag': [128, 0, 128], 'Scarf': [255, 165, 0],
};
const RESTORE_LABELS = ['Face', 'Hair', 'Hat', 'Sunglasses', 'Scarf'];

// Options (the playground binds these to its controls; the extension sets them from settings)
export const cfg = {
  mode: 'model',    // 'model' (worn by a model) | 'flat' (flat-lay, plain background)
  cover: 'auto',    // 'auto' | 'top' | 'full'
  tol: 40,          // flat-lay background tolerance
  fitW: 1, fitL: 1, fitY: 0,   // flat-lay fit tweaks
  warp: true, tone: true, lama: false, debug: false,
  hemFit: true,     // top mode: stretch the garment to the person's current top length (off for kurtas)
};
let statusFn = () => {};
export function onStatus(fn) { statusFn = fn || (() => {}); }
const setStatus = (t) => statusFn(t);

// ---------- state ----------
let segmenter = null;
let poseLm = null;
let person = null;   // {w,h,canvas,segs:Map,lm,clean,restore}
let garment = null;  // {file, cut}

// ---------- canvas helpers ----------
function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

export async function fileToCanvas(file) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
  const s = Math.min(1, MAX_DIM / Math.max(img.width, img.height));
  const c = makeCanvas(Math.round(img.width * s), Math.round(img.height * s));
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  URL.revokeObjectURL(url);
  return c;
}

// ---------- models ----------
async function getSegmenter() {
  if (segmenter) return segmenter;
  const progress_callback = (p) => {
    if (p.status === 'progress') setStatus(`Downloading ${p.file}: ${Math.round(p.progress)}%`);
  };
  try {
    setStatus('Loading segmentation model (WebGPU)...');
    segmenter = await pipeline('image-segmentation', SEG_MODEL, { device: 'webgpu', progress_callback });
  } catch (e) {
    console.warn('WebGPU failed, falling back to wasm', e);
    setStatus('Loading segmentation model (wasm)...');
    segmenter = await pipeline('image-segmentation', SEG_MODEL, { device: 'wasm', dtype: 'q8', progress_callback });
  }
  return segmenter;
}

async function getPose() {
  if (poseLm) return poseLm;
  setStatus('Loading pose model...');
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: POSE_MODEL, delegate },
    runningMode: 'IMAGE',
    numPoses: 1,
  });
  try {
    poseLm = await PoseLandmarker.createFromOptions(fileset, opts('GPU'));
  } catch (e) {
    console.warn('Pose GPU delegate failed, using CPU', e);
    poseLm = await PoseLandmarker.createFromOptions(fileset, opts('CPU'));
  }
  return poseLm;
}

export async function segment(canvas) {
  const seg = await getSegmenter();
  const results = await seg(canvas.toDataURL('image/png'));
  const map = new Map();
  for (const r of results) map.set(r.label, r.mask.data); // Uint8 0/255, size w*h
  return map;
}

// ---------- person preparation ----------
function maskToAlphaCanvas(mask, w, h, labels) {
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d');
  const id = ctx.createImageData(w, h);
  for (const l of labels) {
    const m = mask.get(l);
    if (!m) continue;
    for (let i = 0; i < m.length; i++) if (m[i] > 127) { id.data[i * 4] = 255; id.data[i * 4 + 1] = 255; id.data[i * 4 + 2] = 255; id.data[i * 4 + 3] = 255; }
  }
  ctx.putImageData(id, 0, 0);
  return c;
}

// Remove the person's current clothes (given labels): dilate mask, then fill hole row-wise
// from surroundings. Returns { clean: canvas, hole: Uint8Array }.
function buildClean(p, labels, extra) {
  const { w, h, canvas, segs } = p;
  const holeSrc = maskToAlphaCanvas(segs, w, h, labels);
  const dil = makeCanvas(w, h);
  const dctx = dil.getContext('2d');
  dctx.filter = 'blur(4px)';
  dctx.drawImage(holeSrc, 0, 0);
  const hole = dctx.getImageData(0, 0, w, h).data;
  const holeArr = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (extra && extra[i]) hole[i * 4 + 3] = 255;   // e.g. collar rib the segmenter missed
    holeArr[i] = hole[i * 4 + 3] > 20 ? 1 : 0;
  }

  const img = canvas.getContext('2d').getImageData(0, 0, w, h);
  const d = img.data;
  const isHole = (p) => hole[p * 4 + 3] > 20;
  // Row-wise fill: interpolate colour between the nearest valid pixels left/right of each hole run
  for (let y = 0; y < h; y++) {
    let x = 0;
    while (x < w) {
      if (!isHole(y * w + x)) { x++; continue; }
      let x1 = x;
      while (x1 < w && isHole(y * w + x1)) x1++;
      const li = x > 0 ? (y * w + x - 1) * 4 : -1;
      const ri = x1 < w ? (y * w + x1) * 4 : -1;
      // If exactly one side is background, use that side's colour flat (no skin->white gradient)
      const bgm = segs.get('Background');
      const lBg = li >= 0 && bgm && bgm[y * w + x - 1] > 127;
      const rBg = ri >= 0 && bgm && bgm[y * w + x1] > 127;
      const useL = li >= 0 && (ri < 0 || (lBg && !rBg));
      const useR = ri >= 0 && (li < 0 || (rBg && !lBg));
      for (let xx = x; xx < x1; xx++) {
        const i = (y * w + xx) * 4;
        for (let c = 0; c < 3; c++) {
          if (useL) d[i + c] = d[li + c];
          else if (useR) d[i + c] = d[ri + c];
          else if (li >= 0 && ri >= 0) {
            const t = (xx - x + 1) / (x1 - x + 1);
            d[i + c] = d[li + c] * (1 - t) + d[ri + c] * t;
          } else if (li >= 0) d[i + c] = d[li + c];
          else if (ri >= 0) d[i + c] = d[ri + c];
        }
        d[i + 3] = 255;
      }
      x = x1;
    }
  }
  const out = makeCanvas(w, h);
  out.getContext('2d').putImageData(img, 0, 0);
  return { clean: out, hole: holeArr };
}

// Extent of the old top in a frame rotated by the shoulder angle (percentiles to ignore strays)
function shirtExtents(p, angle) {
  const m = p.segs.get('Upper-clothes');
  if (!m) return null;
  const ux = Math.cos(angle), uy = Math.sin(angle), vx = -uy, vy = ux;
  const us = [], vs = [];
  for (let i = 0; i < m.length; i += 3) {
    if (m[i] > 127) {
      const x = i % p.w, y = (i / p.w) | 0;
      us.push(x * ux + y * uy);
      vs.push(x * vx + y * vy);
    }
  }
  if (us.length < 100) return null;
  const pct = (arr, q) => { arr.sort((a, b) => a - b); return arr[Math.floor(q * (arr.length - 1))]; };
  const ext = { uMin: pct(us.slice(), 0.01), uMax: pct(us.slice(), 0.99) };
  // vertical extent: top overall, bottom measured on the central (torso) columns so cuffs don't count
  const uc0 = (ext.uMin + ext.uMax) / 2, bw = (ext.uMax - ext.uMin) * 0.15;
  const vBody = [];
  for (let k = 0; k < us.length; k++) if (Math.abs(us[k] - uc0) < bw) vBody.push(vs[k]);
  ext.vMin = pct(vs.slice(), 0.01);
  ext.vMax = vBody.length > 50 ? pct(vBody, 0.99) : pct(vs.slice(), 0.99);
  // Extend the bottom to the top of the pants/skirt so no gap shows between top and bottoms
  const pv = [];
  for (const l of ['Pants', 'Skirt']) {
    const pm = p.segs.get(l);
    if (!pm) continue;
    for (let i = 0; i < pm.length; i += 3) if (pm[i] > 127) pv.push((i % p.w) * vx + ((i / p.w) | 0) * vy);
  }
  if (pv.length > 100) ext.vMax = Math.max(ext.vMax, pct(pv, 0.01) + (ext.vMax - ext.vMin) * 0.03);
  return ext;
}

// Neck zone: between the chin and just below the shoulder line, under the face. Pixels there that
// aren't face/hair and don't look like skin are clothing (collar ribs, necklines) the segmenter
// missed; they must be erased too or they show through the new garment's neckline.
function neckExtraHole(p) {
  const { w, h, segs, lm, canvas, skin } = p;
  const chin = chinPoint(segs.get('Face'), w, h);
  if (!chin || !lm || !skin) return null;
  const face = segs.get('Face');
  let fx0 = w, fx1 = -1;
  for (let i = 0; i < face.length; i++) if (face[i] > 127) { const x = i % w; if (x < fx0) fx0 = x; if (x > fx1) fx1 = x; }
  const fw = fx1 - fx0;
  const sY = (lm[11].y + lm[12].y) / 2 * h, hY = (lm[23].y + lm[24].y) / 2 * h;
  const y1 = Math.min(h - 1, Math.round(sY + (hY - sY) * 0.12));
  const x0 = Math.max(0, Math.round(chin.x - fw * 0.9)), x1 = Math.min(w - 1, Math.round(chin.x + fw * 0.9));
  // skin test on chromaticity (hue) + luminance: a mustard rib can be close to skin in RGB
  const chroma = (r, g, b) => { const s = r + g + b || 1; return [r / s, g / s, (r + g + b) / 3]; };
  const sk = chroma(skin[0], skin[1], skin[2]);
  const notSkin = (i) => {
    const c = chroma(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]);
    return Math.hypot(c[0] - sk[0], c[1] - sk[1]) > 0.035 || Math.abs(c[2] - sk[2]) > 70;
  };
  const d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  const keep = ['Face', 'Hair'].map((l) => segs.get(l)).filter(Boolean);
  const bg = segs.get('Background');
  const bgc = [d[0], d[1], d[2]];   // corner colour = photo background
  const dist = (i, c) => Math.hypot(d[i * 4] - c[0], d[i * 4 + 1] - c[1], d[i * 4 + 2] - c[2]);
  const extra = new Uint8Array(w * h);
  for (let y = chin.y + 1; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * w + x;
    if (keep.some((m) => m[i] > 127)) continue;                  // face/hair stay
    if (bg && bg[i] > 127 && dist(i, bgc) < 40) continue;        // real background beside the neck
    if (notSkin(i)) extra[i] = 1;                                // not skin -> missed clothing
  }
  return extra;
}

// Bottom of the person's current top on the torso centre columns, extended to the top of the
// pants/skirt so a new top never leaves a gap above the bottoms
function topHemY(p) {
  const { w, h, segs, lm } = p;
  if (!lm) return null;
  const hx = (lm[23].x + lm[24].x) / 2 * w, hw = Math.abs(lm[23].x - lm[24].x) * w;
  const x0 = Math.max(0, Math.round(hx - hw * 0.3)), x1 = Math.min(w - 1, Math.round(hx + hw * 0.3));
  const up = segs.get('Upper-clothes');
  let hem = -1;
  if (up) for (let x = x0; x <= x1; x++) for (let y = h - 1; y >= 0; y--) if (up[y * w + x] > 127) { hem = Math.max(hem, y); break; }
  let pantsTop = h;
  for (const l of ['Pants', 'Skirt']) {
    const m = segs.get(l);
    if (m) for (let x = x0; x <= x1; x++) for (let y = 0; y < h; y++) if (m[y * w + x] > 127) { pantsTop = Math.min(pantsTop, y); break; }
  }
  if (hem < 0) return pantsTop < h ? pantsTop + 4 : null;
  return pantsTop < h ? Math.max(hem, pantsTop + 4) : hem;
}

// Waist columns (between the hips, with margin) where the hem may be extended, and skin colour
function buildGapInfo(p) {
  const { w, h, lm, segs, canvas } = p;
  if (lm) {
    const a = lm[23].x * w, b = lm[24].x * w;
    const hw = Math.abs(a - b);
    p.waist = { x0: Math.min(a, b) - hw * 0.4, x1: Math.max(a, b) + hw * 0.4 };
  }
  // Skin colour: median of visible arm/hand pixels, else face
  const d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  const pick = (labels) => {
    const rs = [], gs = [], bs = [];
    for (const l of labels) {
      const m = segs.get(l);
      if (m) for (let i = 0; i < m.length; i += 2) if (m[i] > 127) { rs.push(d[i * 4]); gs.push(d[i * 4 + 1]); bs.push(d[i * 4 + 2]); }
    }
    if (rs.length < 50) return null;
    const med = (a) => { a.sort((x, y) => x - y); return a[a.length >> 1]; };
    return [med(rs), med(gs), med(bs)];
  };
  p.skin = pick(['Left-arm', 'Right-arm']) || pick(['Face']) || [200, 160, 130];
  // Per-arm skin colour: visible arm/hand pixels near that arm's wrist (lighting differs per side)
  p.skinSide = {};
  if (lm) {
    const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
    const r = Math.hypot(P(11).x - P(12).x, P(11).y - P(12).y) * 0.35;
    for (const wi of [15, 16]) {
      const q = P(wi), rs = [], gs = [], bs = [];
      for (const l of ['Left-arm', 'Right-arm']) {
        const m = segs.get(l);
        if (m) for (let i = 0; i < m.length; i += 2) {
          if (m[i] <= 127) continue;
          const x = i % w, y = (i / w) | 0;
          if (Math.hypot(x - q.x, y - q.y) < r) { rs.push(d[i * 4]); gs.push(d[i * 4 + 1]); bs.push(d[i * 4 + 2]); }
        }
      }
      if (rs.length >= 30) {
        const med = (a) => { a.sort((x, y) => x - y); return a[a.length >> 1]; };
        p.skinSide[wi] = [med(rs), med(gs), med(bs)];
      }
    }
  }
}

// Limb segments (MediaPipe ids) and radius as a fraction of shoulder width
const LIMBS = [
  [11, 13, 0.13], [13, 15, 0.10], [12, 14, 0.13], [14, 16, 0.10],   // arms
  [23, 25, 0.20], [25, 27, 0.13], [24, 26, 0.20], [26, 28, 0.13],   // legs
];

// Full-outfit mode: where the new garment leaves the person's limbs uncovered (e.g. 3/4 sleeves
// over a long-sleeve original), paint skin along the limb with simple round shading.
function paintLimbs(d, ga, hole, legs) {
  const { w, h, lm, skinSide } = person;
  if (!lm) return;
  const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
  const shoulderW = Math.hypot(P(11).x - P(12).x, P(11).y - P(12).y);
  for (const [a, b, f] of LIMBS) {
    if (!legs && a >= 23) continue;
    const A = P(a), B = P(b), r = shoulderW * f;
    const side = a === 11 || a === 13 ? 15 : a === 12 || a === 14 ? 16 : 0;
    const skin = skinSide[side] || person.skin;
    const vx = B.x - A.x, vy = B.y - A.y, L2 = vx * vx + vy * vy || 1;
    const x0 = Math.max(0, Math.floor(Math.min(A.x, B.x) - r)), x1 = Math.min(w - 1, Math.ceil(Math.max(A.x, B.x) + r));
    const y0 = Math.max(0, Math.floor(Math.min(A.y, B.y) - r)), y1 = Math.min(h - 1, Math.ceil(Math.max(A.y, B.y) + r));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const p = y * w + x;
      if (!hole[p] || ga[p * 4 + 3] > 128) continue;
      const t = Math.max(0, Math.min(1, ((x - A.x) * vx + (y - A.y) * vy) / L2));
      const dist = Math.hypot(x - (A.x + t * vx), y - (A.y + t * vy));
      if (dist > r) continue;
      const shade = 1 - 0.18 * (dist / r) ** 2;          // darker towards the edges
      const alpha = Math.min(1, (r - dist) / 1.5);         // soft outline
      const i = p * 4;
      for (let c = 0; c < 3; c++) d[i + c] = d[i + c] * (1 - alpha) + skin[c] * shade * alpha;
    }
  }
}

// After the garment is drawn: fill old-clothes pixels it left uncovered
// - top mode, waist columns: uncovered hole pixels below the hem -> extend hem colour downwards
// - above the hem: uncovered hole pixels -> extend pixels above them (neck/background) downwards
// - full mode: paint uncovered limbs with skin
function fillGaps(ctx, ga, extV, hole, cover) {
  const { w, h, waist } = person;
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  // low threshold: the garment's soft (blurred) edge counts as garment, so it is never smeared
  const isG = (p) => ga[p * 4 + 3] > 10;
  const maxSmear = Math.round(extV * 0.2);
  for (let x = 0; x < w; x++) {
    let yTop = -1, yBot = -1;
    for (let y = 0; y < h; y++) if (isG(y * w + x)) { if (yTop < 0) yTop = y; yBot = y; }
    if (yTop < 0) continue;
    if (cover === 'top' && waist && x >= waist.x0 && x <= waist.x1 && hole[Math.min(h - 1, yBot + 1) * w + x]) {
      // sample a solid (opaque) hem pixel above the soft edge, and overwrite the soft edge too
      let yS = yBot;
      while (yS > yTop && ga[(yS * w + x) * 4 + 3] < 240) yS--;
      yS = Math.max(yTop, yS - 2);
      const s = (yS * w + x) * 4;
      for (let y = yS + 1; y < Math.min(h, yBot + 1 + maxSmear); y++) {
        const p = y * w + x;
        if (y > yBot && !hole[p]) break;
        const i = p * 4;
        d[i] = d[s]; d[i + 1] = d[s + 1]; d[i + 2] = d[s + 2];
      }
    }
    // Above the hem: extend whatever sits above the old top (neck skin or background) downwards,
    // never copying garment pixels, so the collar opening shows neck with real shading
    for (let y = 1; y < yBot; y++) {
      const p = y * w + x;
      if (hole[p] && !isG(p) && !isG(p - w)) {
        const i = p * 4, j = (p - w) * 4;
        d[i] = d[j]; d[i + 1] = d[j + 1]; d[i + 2] = d[j + 2];
      }
    }
  }
  paintLimbs(d, ga, hole, cover === 'full');   // arms always; legs only when the outfit replaces bottoms
  ctx.putImageData(img, 0, 0);
}

// Original pixels under `keep` (0/255), edge-refined against the photo, as an RGBA canvas
function maskedCopy(p, keep) {
  const { w, h, canvas } = p;
  const orig = canvas.getContext('2d').getImageData(0, 0, w, h);
  const a = refineAlpha(orig.data, keep, w, h);
  // refined edges may shrink the mask but never grow into the old clothes (their colour would
  // be drawn over the new garment as a fringe)
  const cloth = CLOTH_LABELS.filter((l) => !RESTORE_LABELS.includes(l)).map((l) => p.segs.get(l)).filter(Boolean);
  for (let i = 0; i < w * h; i++) {
    if (!keep[i] && ((p.neck && p.neck[i]) || cloth.some((m) => m[i] > 127))) a[i] = 0;
    orig.data[i * 4 + 3] = a[i];
  }
  decontaminate(orig.data, w, h);   // hair/face edges without the old clothes' colour
  const c = makeCanvas(w, h);
  c.getContext('2d').putImageData(orig, 0, 0);
  return c;
}

// Pixels of face/hair etc. to redraw on top of the garment
function buildRestore(p) {
  const { w, h, segs } = p;
  const keep = new Uint8Array(w * h);
  for (const l of RESTORE_LABELS) {
    const m = segs.get(l);
    if (m) for (let i = 0; i < m.length; i++) if (m[i] > 127) keep[i] = 255;
  }
  return maskedCopy(p, keep);
}

// Hands are almost always in front of clothing (pockets, hands on hips): visible arm-skin pixels
// near each wrist get redrawn over the garment
function buildHands(p) {
  const { w, h, segs, lm } = p;
  if (!lm) return null;
  const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
  const r = Math.hypot(P(11).x - P(12).x, P(11).y - P(12).y) * 0.22;
  const keep = new Uint8Array(w * h);
  let n = 0;
  for (const l of ['Left-arm', 'Right-arm']) {
    const m = segs.get(l);
    if (!m) continue;
    for (let i = 0; i < m.length; i++) {
      if (m[i] <= 127) continue;
      const x = i % w, y = (i / w) | 0;
      for (const wi of [15, 16]) {
        const q = P(wi);
        if (Math.hypot(x - q.x, y - q.y) < r) { keep[i] = 255; n++; break; }
      }
    }
  }
  return n > 20 ? maskedCopy(p, keep) : null;
}

// ---------- garment cutout ----------
function cropWithAlpha(src, alpha) {
  const { width: w, height: h } = src;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (alpha[y * w + x] > 127) {
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
  }
  if (x1 < 0) return null;
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
  const id = src.getContext('2d').getImageData(x0, y0, cw, ch);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    id.data[(y * cw + x) * 4 + 3] = alpha[(y + y0) * w + (x + x0)];
  }
  decontaminate(id.data, cw, ch);   // no model-skin / backdrop colour on soft edges
  const out = makeCanvas(cw, ch);
  out.getContext('2d').putImageData(id, 0, 0);
  out.offX = x0; out.offY = y0;   // crop offset in source image, to map keypoints
  return out;
}

// Plain-background removal: flood fill from the borders using the corner colour
function floodFillAlpha(canvas, tol) {
  const { width: w, height: h } = canvas;
  const d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  const corner = [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]];
  let br = 0, bg = 0, bb = 0;
  for (const [x, y] of corner) { const i = (y * w + x) * 4; br += d[i]; bg += d[i + 1]; bb += d[i + 2]; }
  br /= 4; bg /= 4; bb /= 4;
  const tol2 = tol * tol;
  const isBg = (p) => {
    const i = p * 4;
    const dr = d[i] - br, dg = d[i + 1] - bg, db = d[i + 2] - bb;
    return dr * dr + dg * dg + db * db < tol2;
  };
  const visited = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  let qh = 0, qt = 0;
  const push = (p) => { if (!visited[p] && isBg(p)) { visited[p] = 1; queue[qt++] = p; } };
  for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
  while (qh < qt) {
    const p = queue[qh++];
    const x = p % w, y = (p / w) | 0;
    if (x > 0) push(p - 1);
    if (x < w - 1) push(p + 1);
    if (y > 0) push(p - w);
    if (y < h - 1) push(p + w);
  }
  const alpha = new Uint8Array(w * h);
  for (let i = 0; i < alpha.length; i++) alpha[i] = visited[i] ? 0 : 255;
  // erode 1px to drop the white fringe
  const eroded = alpha.slice();
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const p = y * w + x;
    if (alpha[p] && (!alpha[p - 1] || !alpha[p + 1] || !alpha[p - w] || !alpha[p + w])) eroded[p] = 0;
  }
  return eroded;
}

async function buildCutout() {
  if (!garment) return;
  const src = garment.canvas;
  let alpha;
  garment.cover = 'top';
  garment.segs = null;
  if (cfg.mode === 'flat') {
    alpha = floodFillAlpha(src, +cfg.tol);
  } else {
    setStatus('Segmenting garment...');
    const segs = await segment(src);
    // Auto: full outfit if the model wears a dress/skirt/pants of real size (kurta sets, dresses, sarees)
    const area = (l) => { const m = segs.get(l); let n = 0; if (m) for (let i = 0; i < m.length; i += 4) if (m[i] > 127) n++; return n; };
    const top = area('Upper-clothes'), lower = area('Dress') + area('Skirt') + area('Pants');
    const sel = cfg.cover;
    garment.cover = sel === 'auto' ? (lower > 0.25 * (top + lower) ? 'full' : 'top') : sel;
    garment.segs = segs;
    const labels = garment.cover === 'full' ? CLOTH_LABELS : ['Upper-clothes'];
    alpha = new Uint8Array(src.width * src.height);
    for (const l of labels) { const m = segs.get(l); if (m) for (let i = 0; i < m.length; i++) if (m[i] > 127) alpha[i] = 255; }
  }
  // snap the coarse mask to real garment edges (soft collars, cuffs, hems)
  alpha = refineAlpha(src.getContext('2d').getImageData(0, 0, src.width, src.height).data, alpha, src.width, src.height);
  garment.cut = cropWithAlpha(src, alpha);
  if (!garment.cut) { setStatus('Garment cutout is empty. Adjust tolerance or type.'); return; }
  garment.parts = garment.cover === 'full'
    ? { legs: cutPart(LEG_LABELS, BODY_LABELS), body: cutPart(BODY_LABELS, LEG_LABELS) }
    : { body: garment.cut };
  // Hem = lowest opaque pixel on the central columns (ignores dangling cuffs)
  {
    const { width: cw, height: ch } = garment.cut;
    const px = garment.cut.getContext('2d').getImageData(0, 0, cw, ch).data;
    let hem = 0;
    for (let x = Math.floor(cw * 0.4); x < Math.ceil(cw * 0.6); x++) {
      for (let y = ch - 1; y > hem; y--) if (px[(y * cw + x) * 4 + 3] > 127) { hem = y; break; }
    }
    garment.hem = hem > ch * 0.3 ? hem : ch;
  }
  // Pose of the garment's model, in cutout pixel coords (used by the keypoint warp)
  garment.lm = null;
  if (cfg.mode === 'model') {
    const lm = (await getPose()).detect(src).landmarks?.[0];
    if (lm) {
      garment.lm = lm.map((l) => ({
        x: l.x * src.width - garment.cut.offX,
        y: l.y * src.height - garment.cut.offY,
        visibility: l.visibility,
      }));
      if (garment.parts.body) symmetricFill(garment.parts.body, garment.lm);
    }
  }
}

// ---------- placement + render ----------
function keyPoints() {
  if (!person?.lm) return null;
  const { w, h, lm } = person;
  const pt = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
  let [sL, sR] = [pt(11), pt(12)];
  if (sL.x > sR.x) [sL, sR] = [sR, sL];
  const hips = [pt(23), pt(24)];
  const sMid = { x: (sL.x + sR.x) / 2, y: (sL.y + sR.y) / 2 };
  const hMid = { x: (hips[0].x + hips[1].x) / 2, y: (hips[0].y + hips[1].y) / 2 };
  return { sL, sR, sMid, hMid, hips };
}

// ---------- keypoint warp (thin-plate spline + triangle mesh) ----------
let warpInfo = null;
// shoulders, elbows, wrists, hips (MediaPipe indices; same anatomy in both images)
const WARP_IDS = [11, 12, 13, 14, 15, 16, 23, 24];
// full outfit adds knees and ankles
const FULL_IDS = [...WARP_IDS, 25, 26, 27, 28];
const CLOTH_LABELS = ['Upper-clothes', 'Dress', 'Skirt', 'Pants', 'Scarf', 'Belt'];

// Similarity transform (scale+rotate+shift) taking the garment model's shoulder-mid -> hip-mid
// line onto the person's: keeps garment proportions, used to pin cutout corners in full mode.
function bodySimilarity() {
  const g = garment.lm, p = person.lm;
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const px = (l) => ({ x: l.x * person.w, y: l.y * person.h });
  const gS = mid(g[11], g[12]), gH = mid(g[23], g[24]);
  const pS = mid(px(p[11]), px(p[12])), pH = mid(px(p[23]), px(p[24]));
  const vg = { x: gH.x - gS.x, y: gH.y - gS.y }, vp = { x: pH.x - pS.x, y: pH.y - pS.y };
  const s = Math.hypot(vp.x, vp.y) / (Math.hypot(vg.x, vg.y) || 1);
  const rot = Math.atan2(vp.y, vp.x) - Math.atan2(vg.y, vg.x);
  const c = Math.cos(rot) * s, sn = Math.sin(rot) * s;
  return (x, y) => {
    const dx = x - gS.x, dy = y - gS.y;
    return { x: pS.x + dx * c - dy * sn, y: pS.y + dx * sn + dy * c };
  };
}

function solveLinear(A, b) {   // Gaussian elimination with partial pivoting
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

// Fit a TPS mapping src -> dst; lambda > 0 smooths (points needn't be hit exactly)
function tpsFit(src, dst, lambda) {
  const n = src.length, N = n + 3;
  const U = (r2) => (r2 < 1e-12 ? 0 : r2 * Math.log(r2));
  const d2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
  const A = Array.from({ length: N }, () => new Array(N).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) A[i][j] = U(d2(src[i], src[j])) + (i === j ? lambda : 0);
    A[i][n] = A[n][i] = 1;
    A[i][n + 1] = A[n + 1][i] = src[i].x;
    A[i][n + 2] = A[n + 2][i] = src[i].y;
  }
  const wx = solveLinear(A, [...dst.map((p) => p.x), 0, 0, 0]);
  const wy = solveLinear(A, [...dst.map((p) => p.y), 0, 0, 0]);
  if (!wx || !wy) return null;
  return (p) => {
    let x = wx[n] + wx[n + 1] * p.x + wx[n + 2] * p.y;
    let y = wy[n] + wy[n + 1] * p.x + wy[n + 2] * p.y;
    for (let i = 0; i < n; i++) {
      const u = U(d2(p, src[i]));
      x += wx[i] * u; y += wy[i] * u;
    }
    return { x, y };
  };
}

// Correspondences: garment model's keypoints -> person's keypoints, plus cutout corners pinned
// to the global fit so overall size/placement stays tied to the person's old top.
function buildWarp(affine, gw, gh, ids = WARP_IDS) {
  const g = garment.lm, p = person.lm;
  if (!g || !p) return null;
  const S = Math.max(gw, gh);    // normalise source coords for a well-conditioned system
  const vis = (l) => (l.visibility ?? 1) >= 0.5;
  const pairs = [];
  for (const i of ids) {
    if (!vis(g[i]) || !vis(p[i])) continue;
    pairs.push({ src: { x: g[i].x, y: g[i].y }, dst: { x: p[i].x * person.w, y: p[i].y * person.h } });
  }
  if (pairs.length < 3) return null;
  const src = pairs.map((q) => ({ x: q.src.x / S, y: q.src.y / S }));
  const dst = pairs.map((q) => q.dst);
  for (const [x, y] of [[0, 0], [gw, 0], [0, gh], [gw, gh]]) {
    src.push({ x: x / S, y: y / S });
    dst.push(affine(x, y));
  }
  const f = tpsFit(src, dst, 0.01);
  if (!f) return null;
  return { map: (x, y) => f({ x: x / S, y: y / S }), pairs };
}

// ---------- 2D skinning (full outfit): each garment part follows its own body bone ----------
const LIMB_BONES = [
  [11, 13], [13, 15], [12, 14], [14, 16],   // upper arms, forearms
  [23, 25], [25, 27], [24, 26], [26, 28],   // thighs, shins
];

function segDist(p, A, B) {
  const vx = B.x - A.x, vy = B.y - A.y, L2 = vx * vx + vy * vy || 1;
  const t = Math.max(0, Math.min(1, ((p.x - A.x) * vx + (p.y - A.y) * vy) / L2));
  return Math.hypot(p.x - (A.x + t * vx), p.y - (A.y + t * vy));
}
function polyDist(p, poly) {   // 0 inside, else distance to the outline
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a.y > p.y) !== (b.y > p.y) && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  if (inside) return 0;
  let m = Infinity;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) m = Math.min(m, segDist(p, poly[i], poly[j]));
  return m;
}
// Least-squares affine from point pairs
function affineFrom(src, dst) {
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], bx = [0, 0, 0], by = [0, 0, 0];
  for (let k = 0; k < src.length; k++) {
    const r = [src[k].x, src[k].y, 1];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) A[i][j] += r[i] * r[j];
      bx[i] += r[i] * dst[k].x; by[i] += r[i] * dst[k].y;
    }
  }
  const cx = solveLinear(A, bx), cy = solveLinear(A, by);
  if (!cx || !cy) return null;
  return (p) => ({ x: cx[0] * p.x + cx[1] * p.y + cx[2], y: cy[0] * p.x + cy[1] * p.y + cy[2] });
}
// Bone transform: along the bone scale by length ratio, across it by the body scale
// (so a foreshortened arm in the product photo gets longer, not fatter)
function boneTransform(A, B, A2, B2, across) {
  const L1 = Math.hypot(B.x - A.x, B.y - A.y) || 1, L2 = Math.hypot(B2.x - A2.x, B2.y - A2.y) || 1;
  const u1 = { x: (B.x - A.x) / L1, y: (B.y - A.y) / L1 }, u2 = { x: (B2.x - A2.x) / L2, y: (B2.y - A2.y) / L2 };
  const along = Math.min(L2 / L1, across * 2.5);
  return (p) => {
    const dx = p.x - A.x, dy = p.y - A.y;
    const a = dx * u1.x + dy * u1.y, c = -dx * u1.y + dy * u1.x;
    return { x: A2.x + a * along * u2.x - c * across * u2.y, y: A2.y + a * along * u2.y + c * across * u2.x };
  };
}

// Garment parts warped separately: pants follow the legs; kurta/dress/skirt/dupatta hang from
// torso + "skirt" bone only (so crossed legs don't tear a kurta panel)
const LEG_LABELS = ['Pants'];
const BODY_LABELS = ['Upper-clothes', 'Dress', 'Skirt', 'Scarf', 'Belt'];

// Copy of the cutout without pixels labelled as `other` (keeps this part and its soft edges)
function cutPart(labels, other) {
  const { cut, segs, canvas: src } = garment;
  const cw = cut.width, ch = cut.height, sw = src.width;
  const id = cut.getContext('2d').getImageData(0, 0, cw, ch);
  const mine = labels.map((l) => segs.get(l)).filter(Boolean);
  const theirs = other.map((l) => segs.get(l)).filter(Boolean);
  let n = 0;
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const si = (y + cut.offY) * sw + (x + cut.offX);
    const i = (y * cw + x) * 4 + 3;
    if (!id.data[i]) continue;
    if (theirs.some((m) => m[si] > 127)) id.data[i] = 0;
    else if (mine.some((m) => m[si] > 127)) n++;
  }
  if (n < 50) return null;
  const c = makeCanvas(cw, ch);
  c.getContext('2d').putImageData(id, 0, 0);
  return c;
}

// Torso pixels hidden behind the model's own arm/hand: copy them from the mirror side of the
// garment (most garments are left/right symmetric). Only fills pixels the model's arm covered.
function symmetricFill(canvas, lm) {
  const { segs, canvas: src } = garment;
  const bg = segs.get('Background');   // fill anything occluded (arm, hand, hair), never background
  if (!bg) return;
  const cw = canvas.width, ch = canvas.height, sw = src.width, { offX, offY } = garment.cut;
  const ctx = canvas.getContext('2d');
  const id = ctx.getImageData(0, 0, cw, ch), d = id.data, o = new Uint8ClampedArray(d);
  const sM = { x: (lm[11].x + lm[12].x) / 2, y: (lm[11].y + lm[12].y) / 2 };
  const hM = { x: (lm[23].x + lm[24].x) / 2, y: (lm[23].y + lm[24].y) / 2 };
  const shW = Math.abs(lm[11].x - lm[12].x), tH = hM.y - sM.y;
  if (shW < 5 || tH < 5) return;
  const y0 = Math.max(0, Math.round(sM.y - tH * 0.15)), y1 = Math.min(ch - 1, Math.round(hM.y));
  for (let y = y0; y <= y1; y++) {
    const t = Math.max(0, (y - sM.y) / tH), cx = sM.x + (hM.x - sM.x) * t;
    for (let x = Math.max(0, Math.round(cx - shW * 0.6)); x <= Math.min(cw - 1, Math.round(cx + shW * 0.6)); x++) {
      const i = (y * cw + x) * 4;
      if (o[i + 3] > 127) continue;
      const si = (y + offY) * sw + (x + offX);
      if (bg[si] > 127) continue;
      const mx = Math.round(2 * cx - x);
      if (mx < 0 || mx >= cw) continue;
      const j = (y * cw + mx) * 4;
      if (o[j + 3] < 200) continue;
      d[i] = o[j]; d[i + 1] = o[j + 1]; d[i + 2] = o[j + 2]; d[i + 3] = o[j + 3];
    }
  }
  ctx.putImageData(id, 0, 0);
}

// Left/right swap of MediaPipe body ids (for mirroring)
const MIRROR = { 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15, 23: 24, 24: 23, 25: 26, 26: 25, 27: 28, 28: 27 };

// If the model's arm is in front of her body (no usable sleeve), build that sleeve by mirroring
// the other arm's sleeve. Returns [{ canvas, lm }] to warp with buildSkinWarp(lm, false).
function mirroredSleeves(bodyCanvas) {
  const g = garment.lm;
  const cw = bodyCanvas.width, ch = bodyCanvas.height;
  const gp = (lm, i) => ({ x: lm[i].x, y: lm[i].y });
  const torso = (lm) => [gp(lm, 11), gp(lm, 12), gp(lm, 24), gp(lm, 23)];
  const out = [];
  const gTorso = Math.hypot((g[23].x + g[24].x - g[11].x - g[12].x) / 2, (g[23].y + g[24].y - g[11].y - g[12].y) / 2);
  for (const [s, e, wr] of [[11, 13, 15], [12, 14, 16]]) {
    // arm is across the body if the wrist is on/near the torso or raised above the elbow
    const across = polyDist(gp(g, wr), torso(g)) < gTorso * 0.15 || g[wr].y < g[e].y;
    if (!across) continue;                                // arm hangs beside the body: sleeve is fine
    // mirrored image + keypoints: the other arm now sits on this side
    const m = makeCanvas(cw, ch);
    const mctx = m.getContext('2d');
    mctx.translate(cw, 0); mctx.scale(-1, 1);
    mctx.drawImage(bodyCanvas, 0, 0);
    const mlm = [];
    for (const k of Object.keys(MIRROR)) mlm[k] = { x: cw - g[MIRROR[k]].x, y: g[MIRROR[k]].y, visibility: 1 };
    // keep only pixels belonging to this arm (closer to its bones than to torso), outside the torso
    const id = mctx.getImageData(0, 0, cw, ch);
    const tp = torso(mlm);
    const gT = Math.hypot((mlm[23].x + mlm[24].x - mlm[11].x - mlm[12].x) / 2, (mlm[23].y + mlm[24].y - mlm[11].y - mlm[12].y) / 2);
    let n = 0;
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const i = (y * cw + x) * 4;
      if (!id.data[i + 3]) continue;
      const p = { x, y };
      const dArm = Math.min(segDist(p, gp(mlm, s), gp(mlm, e)), segDist(p, gp(mlm, e), gp(mlm, wr)));
      if (dArm > gT * 0.22 || polyDist(p, tp) <= 0 || dArm > polyDist(p, tp)) id.data[i + 3] = 0; else n++;
    }
    if (n < 50) continue;
    mctx.setTransform(1, 0, 0, 1, 0, 0);
    mctx.putImageData(id, 0, 0);
    out.push({ canvas: m, lm: mlm });
  }
  return out;
}

// Per-row width/centre correction so the garment's torso matches the person's silhouette.
// Compares the garment torso width (after the torso transform) with the person's body width
// in the same row, arms excluded. Returns q -> q' or null if too few rows could be measured.
const EASE = 1.03;   // garments sit slightly outside the body
function silhouetteCorrection(gp, pp, torsoT, bodyCanvas) {
  if (!person.body || !bodyCanvas) return null;
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const gS = mid(gp(11), gp(12)), gH = mid(gp(23), gp(24));
  const pS = mid(pp(11), pp(12)), pH = mid(pp(23), pp(24));
  const gSh = Math.hypot(gp(11).x - gp(12).x, gp(11).y - gp(12).y);
  const pSh = Math.hypot(pp(11).x - pp(12).x, pp(11).y - pp(12).y);
  const arms = (pt, sh) => [[11, 13, 0.13], [13, 15, 0.10], [12, 14, 0.13], [14, 16, 0.10]]
    .map(([a, b, f]) => ({ A: pt(a), B: pt(b), r: sh * f }));
  const gArms = arms(gp, gSh), pArms = arms(pp, pSh);
  const bw = bodyCanvas.width, bh = bodyCanvas.height;
  const bd = bodyCanvas.getContext('2d').getImageData(0, 0, bw, bh).data;
  const gMask = new Uint8Array(bw * bh);
  for (let i = 0; i < gMask.length; i++) gMask[i] = bd[i * 4 + 3] > 127 ? 1 : 0;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const samples = [];
  for (let gy = gS.y + (gH.y - gS.y) * 0.1; gy <= gH.y; gy += 2) {
    if (gy < 0 || gy >= bh) continue;
    const t = (gy - gS.y) / ((gH.y - gS.y) || 1);
    const gr = torsoRun(gMask, bw, gy, gS.x + t * (gH.x - gS.x), gArms);
    if (!gr || gr.r - gr.l < 5) continue;
    const L = torsoT({ x: gr.l, y: gy }), R = torsoT({ x: gr.r + 1, y: gy });
    const yd = (L.y + R.y) / 2, wd = Math.hypot(R.x - L.x, R.y - L.y), cd = (L.x + R.x) / 2;
    if (yd < 0 || yd >= person.h) continue;
    const tp = (yd - pS.y) / ((pH.y - pS.y) || 1);
    const pr = torsoRun(person.body, person.w, yd, pS.x + tp * (pH.x - pS.x), pArms);
    if (!pr) continue;
    samples.push({ y: yd, c: cd, s: clamp(((pr.r - pr.l + 1) * EASE) / wd, 0.8, 1.25), dx: clamp((pr.l + pr.r) / 2 - cd, -0.1 * pSh, 0.1 * pSh) });
  }
  if (samples.length < 5) return null;
  samples.sort((a, b) => a.y - b.y);
  // smooth scale and shift along the body (moving average, window 7)
  const sm = samples.map((_, i) => {
    const win = samples.slice(Math.max(0, i - 3), i + 4);
    return { y: samples[i].y, c: samples[i].c, s: win.reduce((a, v) => a + v.s, 0) / win.length, dx: win.reduce((a, v) => a + v.dx, 0) / win.length };
  });
  const at = (y) => {
    if (y <= sm[0].y) return sm[0];
    if (y >= sm[sm.length - 1].y) return sm[sm.length - 1];
    let i = 1;
    while (sm[i].y < y) i++;
    const a = sm[i - 1], b = sm[i], t = (y - a.y) / ((b.y - a.y) || 1);
    return { c: a.c + (b.c - a.c) * t, s: a.s + (b.s - a.s) * t, dx: a.dx + (b.dx - a.dx) * t };
  };
  return (q) => { const v = at(q.y); return { x: v.c + (q.x - v.c) * v.s + v.dx, y: q.y }; };
}

function buildSkinWarp(g = garment.lm, useLegs = true, opts = {}) {
  const P = person.lm;
  if (!g || !P) return null;
  const gp = (i) => ({ x: g[i].x, y: g[i].y });
  const pp = (i) => ({ x: P[i].x * person.w, y: P[i].y * person.h });
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const gS = mid(gp(11), gp(12)), gH = mid(gp(23), gp(24)), gK = mid(gp(25), gp(26));
  const pS = mid(pp(11), pp(12)), pH = mid(pp(23), pp(24)), pK = mid(pp(25), pp(26));
  const gTorso = Math.hypot(gH.x - gS.x, gH.y - gS.y) || 1;
  const across = Math.hypot(pH.x - pS.x, pH.y - pS.y) / gTorso;

  const torsoIds = [11, 12, 23, 24];
  const torsoT = affineFrom(torsoIds.map(gp), torsoIds.map(pp));
  if (!torsoT) return null;
  const torsoPoly = [gp(11), gp(12), gp(24), gp(23)];
  // torso + skirt follow the person's silhouette width (row by row)
  const corr = opts.silhouette ? silhouetteCorrection(gp, pp, torsoT, opts.bodyCanvas) : null;
  // top mode: stretch vertically (about the shoulder line) so the hem reaches the old top's hem
  let kL = 1;
  if (opts.hem && garment.hem && person.topHemY) {
    const hemD = torsoT({ x: gS.x + (gH.x - gS.x) * ((garment.hem - gS.y) / ((gH.y - gS.y) || 1)), y: garment.hem });
    if (hemD.y - pS.y > 10) kL = Math.max(0.85, Math.min(1.35, (person.topHemY - pS.y) / (hemD.y - pS.y)));
  }
  const stretch = (q) => (kL === 1 ? q : { x: q.x, y: pS.y + (q.y - pS.y) * kL });
  const fit = (T) => (p) => { let q = stretch(T(p)); if (corr) q = corr(q); return q; };
  const bones = [
    { dist: (p) => polyDist(p, torsoPoly), T: fit(torsoT) },
    // "skirt" bone between the legs: keeps kurta / dress panels in one piece
    { dist: (p) => segDist(p, gH, gK), T: fit(boneTransform(gH, gK, pH, pK, across)) },
    ...LIMB_BONES.filter(([a]) => useLegs || a < 23).map(([a, b]) => ({
      dist: (p) => segDist(p, gp(a), gp(b)),
      T: boneTransform(gp(a), gp(b), pp(a), pp(b), across),
    })),
  ];
  const sigma = gTorso * 0.06;
  const map = (x, y) => {
    const p = { x, y };
    const ds = bones.map((b) => b.dist(p));
    const dmin = Math.min(...ds);
    let sx = 0, sy = 0, sw = 0;
    for (let i = 0; i < bones.length; i++) {
      const wgt = Math.exp(-(ds[i] - dmin) / sigma);
      if (wgt < 1e-4) continue;
      const q = bones[i].T(p);
      sx += q.x * wgt; sy += q.y * wgt; sw += wgt;
    }
    return { x: sx / sw, y: sy / sw };
  };
  const pairs = FULL_IDS.map((i) => ({ src: gp(i), dst: pp(i) }));
  return { map, pairs };
}

// Draw one source triangle of img onto dest triangle (affine per triangle, clipped)
function drawTri(ctx, img, s0, s1, s2, d0, d1, d2) {
  const sx1 = s1.x - s0.x, sy1 = s1.y - s0.y, sx2 = s2.x - s0.x, sy2 = s2.y - s0.y;
  const det = sx1 * sy2 - sx2 * sy1;
  if (Math.abs(det) < 1e-9) return;
  const dx1 = d1.x - d0.x, dy1 = d1.y - d0.y, dx2 = d2.x - d0.x, dy2 = d2.y - d0.y;
  const a = (dx1 * sy2 - dx2 * sy1) / det, c = (dx2 * sx1 - dx1 * sx2) / det;
  const b = (dy1 * sy2 - dy2 * sy1) / det, d = (dy2 * sx1 - dy1 * sx2) / det;
  const e = d0.x - a * s0.x - c * s0.y, f = d0.y - b * s0.x - d * s0.y;
  // grow the clip triangle ~0.8px to hide seams between neighbours
  const cx = (d0.x + d1.x + d2.x) / 3, cy = (d0.y + d1.y + d2.y) / 3;
  const grow = (p) => { const vx = p.x - cx, vy = p.y - cy, l = Math.hypot(vx, vy) || 1; return [p.x + vx / l * 0.8, p.y + vy / l * 0.8]; };
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(...grow(d0)); ctx.lineTo(...grow(d1)); ctx.lineTo(...grow(d2));
  ctx.closePath();
  ctx.clip();
  ctx.setTransform(a, b, c, d, e, f);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

// Warp img with an n x n grid: vertices mapped through `map`, each cell drawn as two triangles
function drawMesh(ctx, img, map, n) {
  const gw = img.width, gh = img.height;
  const alpha = img.getContext('2d').getImageData(0, 0, gw, gh).data;
  const S = [], D = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const s = { x: (i / n) * gw, y: (j / n) * gh };
    S.push(s); D.push(map(s.x, s.y));
  }
  const cellHasPixels = (x0, y0, x1, y1) => {
    for (let y = Math.floor(y0); y < Math.min(gh, Math.ceil(y1)); y += 2)
      for (let x = Math.floor(x0); x < Math.min(gw, Math.ceil(x1)); x += 2)
        if (alpha[(y * gw + x) * 4 + 3] > 0) return true;
    return false;
  };
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const k00 = j * (n + 1) + i, k10 = k00 + 1, k01 = k00 + n + 1, k11 = k01 + 1;
    if (!cellHasPixels(S[k00].x, S[k00].y, S[k11].x, S[k11].y)) continue;
    drawTri(ctx, img, S[k00], S[k10], S[k11], D[k00], D[k10], D[k11]);
    drawTri(ctx, img, S[k00], S[k11], S[k01], D[k00], D[k11], D[k01]);
  }
}

// Garment rotation: average of shoulder-line and hip-line angles (shoulders often lean, hips stay level)
function bodyAngle(lm, w, h) {
  const lineAngle = (a, b) => {
    let p = { x: lm[a].x * w, y: lm[a].y * h }, q = { x: lm[b].x * w, y: lm[b].y * h };
    if (p.x > q.x) [p, q] = [q, p];
    return Math.atan2(q.y - p.y, q.x - p.x);
  };
  return (lineAngle(11, 12) + lineAngle(23, 24)) / 2;
}

export function render(res) {
  if (!person?.top) return;
  const { w, h } = person;
  res.width = w; res.height = h;
  const ctx = res.getContext('2d');
  const cover = garment?.cut ? garment.cover : 'top';
  const variant = cover === 'full' ? person.full : person.top;
  ctx.drawImage(variant.clean, 0, 0);
  warpInfo = null;

  const k = keyPoints();
  const layer = makeCanvas(w, h);
  const lctx = layer.getContext('2d');
  let extV = 0, drawn = false;

  if (garment?.cut && k && garment.lm) {
    // Model-worn garment (top or full outfit): bone skinning, silhouette width, neck alignment
    if (cfg.warp) {
      const opts = { silhouette: true, hem: cover === 'top' && cfg.hemFit, bodyCanvas: garment.parts.body };
      const bodyW = buildSkinWarp(garment.lm, false, opts);
      warpInfo = bodyW;
      // draw order: pants (leg bones) -> mirrored sleeves -> top/kurta/dress
      if (cover === 'full' && garment.parts.legs) {
        const legsW = buildSkinWarp(garment.lm, true, { silhouette: false });
        if (legsW) drawMesh(lctx, garment.parts.legs, legsW.map, 32);
      }
      if (garment.parts.body && bodyW) {
        for (const s of mirroredSleeves(garment.parts.body)) {
          const sw = buildSkinWarp(s.lm, false);
          if (sw) drawMesh(lctx, s.canvas, sw.map, 32);
        }
        drawMesh(lctx, garment.parts.body, bodyW.map, 32);
      }
    } else {
      const sim = bodySimilarity();
      drawMesh(lctx, garment.cut, (x, y) => sim(x, y), 32);
    }
    extV = Math.hypot(k.hMid.x - k.sMid.x, k.hMid.y - k.sMid.y) * 1.2;
    drawn = true;
  } else if (garment?.cut && k && cover === 'full') {
    setStatus('Full outfit needs a model-worn photo where the pose is detectable.');
  } else if (garment?.cut && k) {
    // Flat-lay (no garment pose): fit to the old top's extent, optional TPS
    const angle = bodyAngle(person.lm, w, h);
    const gw = garment.cut.width, gh = garment.cut.height;
    let ext = person.ext;
    if (!ext) {  // fallback: derive extents from keypoints
      const shoulderW = Math.hypot(k.sR.x - k.sL.x, k.sR.y - k.sL.y);
      const torsoH = Math.hypot(k.hMid.x - k.sMid.x, k.hMid.y - k.sMid.y);
      const ux = Math.cos(angle), uy = Math.sin(angle);
      const uc = k.sMid.x * ux + k.sMid.y * uy;
      const vTop = k.sMid.x * -uy + k.sMid.y * ux - torsoH * 0.1;
      ext = { uMin: uc - shoulderW * 0.75, uMax: uc + shoulderW * 0.75, vMin: vTop, vMax: vTop + torsoH * 1.3 };
    }
    const extU = ext.uMax - ext.uMin;
    extV = ext.vMax - ext.vMin;
    const sx = (extU * +cfg.fitW) / gw;
    const sy = (extV * +cfg.fitL) / (garment.hem || gh);
    const uc = (ext.uMin + ext.uMax) / 2;
    const v0 = ext.vMin + extV * +cfg.fitY;
    const ux = Math.cos(angle), uy = Math.sin(angle);
    const topX = uc * ux + v0 * -uy, topY = uc * uy + v0 * ux;

    const cos = Math.cos(angle), sin = Math.sin(angle);
    // Global fit: cutout px -> photo px
    const affine = (x, y) => {
      const lx = (x - gw / 2) * sx, ly = y * sy;
      return { x: topX + lx * cos - ly * sin, y: topY + lx * sin + ly * cos };
    };
    warpInfo = cfg.warp ? buildWarp(affine, gw, gh) : null;
    if (warpInfo) {
      drawMesh(lctx, garment.cut, warpInfo.map, 24);
    } else {
      lctx.translate(topX, topY);
      lctx.rotate(angle);
      lctx.scale(sx, sy);
      lctx.drawImage(garment.cut, -gw / 2, 0);
      lctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    drawn = true;
  }

  if (drawn) {
    // soften edges, then transfer the person's lighting/folds and match white balance/exposure
    const tmp = makeCanvas(w, h);
    const t = tmp.getContext('2d');
    t.filter = 'blur(0.8px)';
    t.drawImage(layer, 0, 0);
    t.filter = 'none';
    const gd = t.getImageData(0, 0, w, h);
    if (cfg.tone) {
      if (!variant.shade) variant.shade = buildShading(person.canvas, variant.hole, w, h);
      applyTone(gd.data, variant.shade, colourGains(person.canvas, garment.canvas));
      t.putImageData(gd, 0, 0);
    }
    ctx.drawImage(tmp, 0, 0);
    fillGaps(ctx, gd.data, extV, variant.hole, cover);
    if (person.hands) ctx.drawImage(person.hands, 0, 0);   // hands in front of the garment
    ctx.drawImage(person.restore, 0, 0);                    // face/hair on top
  }

  if (cfg.debug && k) {
    ctx.fillStyle = 'lime';
    for (const p of [k.sL, k.sR, k.hips[0], k.hips[1], k.sMid, k.hMid]) {
      ctx.beginPath(); ctx.arc(p.x, p.y, 5, 0, Math.PI * 2); ctx.fill();
    }
    if (warpInfo) {   // target points (green ring) vs. where garment keypoints landed (magenta)
      for (const { src, dst } of warpInfo.pairs) {
        const m = warpInfo.map(src.x, src.y);
        ctx.strokeStyle = 'lime'; ctx.beginPath(); ctx.arc(dst.x, dst.y, 8, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = 'magenta'; ctx.beginPath(); ctx.arc(m.x, m.y, 3, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
}


// ---------- public API ----------
// Analyse the user's photo once (segmentation, pose, erase variants). Returns the person.
export async function preparePerson(canvas) {
  const { width: w, height: h } = canvas;
  const t0 = performance.now();
  const segs = await segment(canvas);
  setStatus('Detecting pose...');
  const pose = await getPose();
  const pr = pose.detect(canvas);
  const lm = pr.landmarks?.[0] || null;
  if (!lm) setStatus('No pose detected. Use a clear full-body, front-facing photo.');

  person = { w, h, canvas, segs, lm, visible: new Set(['Upper-clothes']) };
  if (!segs.get('Upper-clothes')) setStatus('No upper-clothes found in your photo.');
  person.ext = shirtExtents(person, lm ? bodyAngle(lm, w, h) : 0);
  buildGapInfo(person);
  const neck = neckExtraHole(person);
  person.neck = neck;
  person.top = buildClean(person, ['Upper-clothes'], neck);
  person.full = buildClean(person, CLOTH_LABELS, neck);
  for (const v of [person.top, person.full]) v.basic = v.clean;
  person.restore = buildRestore(person);
  person.hands = buildHands(person);
  // body silhouette (everything that isn't background) for width fitting; chin for the collar
  const bg = segs.get('Background');
  person.body = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) person.body[i] = bg && bg[i] > 127 ? 0 : 1;
  person.chin = chinPoint(segs.get('Face'), w, h);
  person.topHemY = topHemY(person);
  if (cfg.lama) await applyLama();
  if (lm) setStatus(`Photo ready in ${Math.round(performance.now() - t0)} ms.`);
  return person;
}

// Cut the garment out of a product image (uses cfg.mode / cfg.cover / cfg.tol)
export async function prepareGarment(canvas) {
  garment = { canvas, cut: null };
  await buildCutout();
  return garment;
}
export { buildCutout };
export const getPerson = () => person;
export const getGarment = () => garment;
export function setPerson(p) { person = p; }

// LaMa background fill for both erase variants (cached); falls back to the row fill on error
export async function applyLama() {
  if (!person) return;
  try {
    for (const v of [person.top, person.full]) {
      if (!v.lama) v.lama = await inpaintLama(person.canvas, v.hole, setStatus);
      v.clean = v.lama;
    }
    setStatus('LaMa background fill applied.');
  } catch (err) {
    console.error(err);
    setStatus('LaMa failed, using simple fill: ' + err.message);
    for (const v of [person.top, person.full]) v.clean = v.basic;
  }
}
export function useBasicFill() {
  if (person) for (const v of [person.top, person.full]) v.clean = v.basic;
}

// How usable a product image is for try-on: 0 = unusable (no pose, back view, cropped torso).
// Front view: the model's left shoulder (11) appears on the image's right, and the nose is visible.
export async function poseScore(canvas) {
  const lm = (await getPose()).detect(canvas).landmarks?.[0];
  if (!lm) return 0;
  const vis = (i) => lm[i].visibility ?? 1;
  const torso = Math.min(vis(11), vis(12), vis(23), vis(24));
  if (torso < 0.5 || vis(0) < 0.5 || lm[11].x <= lm[12].x) return 0;
  return torso;
}
