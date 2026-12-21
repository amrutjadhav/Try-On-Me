// Try-on engine: runs all models on-device. Keeps the analysed user photo in memory so each
// try-on only has to cut out and warp the garment.
import {
  cfg, onStatus, fileToCanvas, preparePerson, prepareGarment, render, getPerson, poseScore,
  applyLama, useBasicFill,
} from '../core/tryon.js';
import { getPhoto } from '../lib/store.js';

let statusTab = null;
const status = (text) => chrome.runtime.sendMessage({ target: 'background', type: 'status', tabId: statusTab, text }).catch(() => {});
onStatus(status);

let preparedAt = 0;            // photo.updated of the analysed photo
let garmentKey = null;         // url|cover|hemFit of the current cutout
const scores = new Map();      // image url -> pose score
const images = new Map();      // image url -> canvas

// one job at a time (models and the pipeline's state are shared)
let queue = Promise.resolve();
const serial = (fn) => (queue = queue.then(fn, fn));

async function loadImage(url) {
  if (images.has(url)) return images.get(url);
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Image download failed (${r.status})`);
  const c = await fileToCanvas(await r.blob());
  images.set(url, c);
  return c;
}

async function ensurePerson(settings) {
  const photo = await getPhoto();
  if (!photo) return { ok: false, code: 'nophoto', error: 'Add your photo first.' };
  if (photo.updated !== preparedAt || !getPerson()) {
    status('Analysing your photo (first time only)...');
    cfg.lama = settings.lama;
    await preparePerson(await fileToCanvas(photo.blob));
    preparedAt = photo.updated;
  } else if (settings.lama && !cfg.lama) {
    cfg.lama = true;
    await applyLama();
  } else if (!settings.lama && cfg.lama) {
    cfg.lama = false;
    useBasicFill();
  }
  if (!getPerson().lm) return { ok: false, code: 'nopose', error: 'No body pose found in your photo. Use a full-body, front-facing photo.' };
  return { ok: true };
}

// First product image that shows a front view with the full torso (skips close-ups, back views)
async function pickImage(urls) {
  for (const url of urls.slice(0, 5)) {
    if (!scores.has(url)) {
      try { scores.set(url, await poseScore(await loadImage(url))); } catch (e) { console.warn(e); scores.set(url, 0); }
    }
    if (scores.get(url) > 0) return url;
  }
  return urls[0];
}

async function tryOn({ images: urls, pick, cover = 'auto', hemFit = true, settings }) {
  const p = await ensurePerson(settings);
  if (!p.ok) return p;
  status('Finding the best product photo...');
  const url = pick || await pickImage(urls);
  Object.assign(cfg, { mode: 'model', cover, hemFit, tone: settings.tone });
  const key = `${url}|${cover}|${hemFit}`;
  if (key !== garmentKey) {
    status('Cutting out the garment...');
    const g = await prepareGarment(await loadImage(url));
    if (!g.cut) return { ok: false, error: 'Could not find the garment in this photo.' };
    garmentKey = key;
  }
  status('Fitting...');
  const out = document.createElement('canvas');
  render(out);
  return { ok: true, image: out.toDataURL('image/jpeg', 0.92), used: url };
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'offscreen') return;
  const run = msg.type === 'tryon' ? () => tryOn(msg)
    : msg.type === 'prepare' ? () => ensurePerson(msg.settings)
    : null;
  if (!run) return;
  serial(async () => {
    statusTab = msg.tabId;
    try { sendResponse(await run()); } catch (e) { console.error(e); sendResponse({ ok: false, error: e.message }); }
  });
  return true;
});
