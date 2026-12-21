// Playground UI over the shared pipeline in extension/core (serve the repo root, open /playground/)
import {
  cfg, onStatus, fileToCanvas, preparePerson, prepareGarment, buildCutout, render as renderTo,
  getPerson, getGarment, applyLama, useBasicFill, COLORS,
} from '../extension/core/tryon.js';

const $ = (id) => document.getElementById(id);
const setStatus = (t) => { $('status').textContent = t; };
onStatus(setStatus);

// controls -> cfg
function readCfg() {
  Object.assign(cfg, {
    mode: $('mode').value, cover: $('cover').value, tol: +$('tol').value,
    fitW: +$('fitW').value, fitL: +$('fitL').value, fitY: +$('fitY').value,
    warp: $('warp').checked, tone: $('tone').checked, lama: $('lama').checked, debug: $('debug').checked,
  });
}
const render = () => { readCfg(); renderTo($('result')); };

function showCutout() {
  const g = getGarment();
  if (!g?.cut) return;
  const c = $('cutout');
  c.width = g.cut.width; c.height = g.cut.height;
  c.getContext('2d').drawImage(g.cut, 0, 0);
}

// ---------- segmentation mask debug overlay ----------
function drawMaskOverlay() {
  const person = getPerson();
  const ov = $('overlay');
  const ctx = ov.getContext('2d');
  ctx.clearRect(0, 0, ov.width, ov.height);
  if (!person || !$('showMasks').checked) return;
  const out = ctx.createImageData(ov.width, ov.height);
  for (const [label, m] of person.segs) {
    if (!person.visible.has(label)) continue;
    const c = COLORS[label] || [255, 255, 255];
    for (let i = 0; i < m.length; i++) if (m[i] > 127) {
      out.data[i * 4] = c[0]; out.data[i * 4 + 1] = c[1]; out.data[i * 4 + 2] = c[2]; out.data[i * 4 + 3] = 140;
    }
  }
  ctx.putImageData(out, 0, 0);
}

function buildLabelToggles() {
  const person = getPerson();
  const el = $('labels');
  el.innerHTML = '';
  for (const label of person.segs.keys()) {
    if (label === 'Background') continue;
    const c = COLORS[label] || [255, 255, 255];
    const lab = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = person.visible.has(label);
    cb.onchange = () => { cb.checked ? person.visible.add(label) : person.visible.delete(label); drawMaskOverlay(); };
    const sw = document.createElement('span');
    sw.className = 'sw';
    sw.style.background = `rgb(${c.join(',')})`;
    lab.append(cb, sw, document.createTextNode(label));
    el.appendChild(lab);
  }
}

// ---------- events ----------
$('personFile').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    readCfg();
    const canvas = await fileToCanvas(file);
    const photo = $('photo'), ov = $('overlay');
    photo.width = ov.width = canvas.width; photo.height = ov.height = canvas.height;
    photo.getContext('2d').drawImage(canvas, 0, 0);
    ov.style.width = photo.clientWidth + 'px';
    ov.style.height = photo.clientHeight + 'px';
    const person = await preparePerson(canvas);
    buildLabelToggles();
    drawMaskOverlay();
    render();
    if (person.lm) setStatus($('status').textContent + ' Now upload a garment.');
  } catch (err) {
    console.error(err);
    setStatus('Error: ' + err.message);
  }
});

$('garmentFile').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    readCfg();
    await prepareGarment(await fileToCanvas(file));
    showCutout();
    render();
    setStatus(getPerson() ? 'Done. Tune fit with the sliders.' : 'Garment ready. Upload your photo.');
  } catch (err) {
    console.error(err);
    setStatus('Error: ' + err.message);
  }
});

$('lama').addEventListener('change', async () => {
  if (!getPerson()) return;
  if ($('lama').checked) await applyLama();
  else useBasicFill();
  render();
});
$('tone').addEventListener('change', render);

async function rebuildCutoutAndRender() { readCfg(); await buildCutout(); showCutout(); render(); }
$('mode').addEventListener('change', rebuildCutoutAndRender);
$('cover').addEventListener('change', rebuildCutoutAndRender);
$('tol').addEventListener('input', () => { $('tolVal').textContent = $('tol').value; rebuildCutoutAndRender(); });
for (const id of ['fitW', 'fitL', 'fitY']) {
  $(id).addEventListener('input', () => { $(id + 'Val').textContent = $(id).value; render(); });
}
$('debug').addEventListener('change', render);
$('warp').addEventListener('change', render);
$('showMasks').addEventListener('change', drawMaskOverlay);
