import { getPhoto, savePhoto, getSettings, saveSettings, deleteAll } from '../lib/store.js';

const $ = (id) => document.getElementById(id);
const setStatus = (t, cls = '') => { $('status').textContent = t; $('status').className = 'status ' + cls; };

function showPhoto(blob) {
  const img = $('preview');
  if (img.src) URL.revokeObjectURL(img.src);
  img.src = blob ? URL.createObjectURL(blob) : '';
  img.classList.toggle('on', !!blob);
  $('empty').hidden = !!blob;
}

// Analyse the photo in the engine now, so the first try-on is fast and pose problems show here
async function prepare() {
  setStatus('Checking your photo...');
  const r = await chrome.runtime.sendMessage({ target: 'background', type: 'prepare' });
  if (r?.ok) setStatus('Photo ready. Open a product on Myntra and click "Try on me".', 'ok');
  else setStatus(r?.error || 'Something went wrong.', 'warn');
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.target === 'options' && msg.type === 'status') setStatus(msg.text);
});

$('file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  await savePhoto(file);
  showPhoto(file);
  await prepare();
});

for (const id of ['tone', 'lama']) {
  $(id).addEventListener('change', async () => {
    await saveSettings({ ...(await getSettings()), [id]: $(id).checked });
    if (id === 'lama' && $(id).checked && (await getPhoto())) await prepare();   // downloads LaMa now
  });
}

$('delete').addEventListener('click', async () => {
  if (!confirm('Delete your photo, settings and downloaded models from this browser?')) return;
  await deleteAll();
  await chrome.runtime.sendMessage({ target: 'background', type: 'reset' });
  showPhoto(null);
  const s = await getSettings();
  $('tone').checked = s.tone; $('lama').checked = s.lama;
  setStatus('Deleted.');
});

(async () => {
  const s = await getSettings();
  $('tone').checked = s.tone; $('lama').checked = s.lama;
  const photo = await getPhoto();
  showPhoto(photo?.blob);
  if (!photo) setStatus('Add a photo to get started.');
})();
