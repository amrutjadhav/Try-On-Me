// "Try on me" button + result overlay for supported shop pages. Site-specific extraction lives in
// content/<site>.js (globalThis.TryOnSites). UI is in a shadow root so shop CSS can't touch it.
(() => {
  const CSS = `
    :host { all: initial; }
    .fab { position: fixed; right: 24px; bottom: 24px; z-index: 2147483646; padding: 12px 18px; border: 0;
      border-radius: 24px; background: #ff3f6c; color: #fff; font: 600 14px system-ui, sans-serif; cursor: pointer;
      box-shadow: 0 4px 14px rgba(0,0,0,.25); }
    .fab:hover { background: #e7335d; }
    .back { position: fixed; inset: 0; z-index: 2147483647; background: rgba(0,0,0,.55); display: grid; place-items: center;
      font: 14px/1.4 system-ui, sans-serif; color: #1d1d1f; }
    .card { background: #fff; border-radius: 14px; width: min(560px, 94vw); max-height: 94vh; display: flex; flex-direction: column; overflow: hidden; }
    .head { display: flex; align-items: center; justify-content: space-between; padding: 12px 16px; border-bottom: 1px solid #eee; }
    .head b { font-size: 15px; }
    .x { border: 0; background: none; font-size: 22px; cursor: pointer; color: #666; }
    .view { flex: 1; min-height: 300px; display: grid; place-items: center; background: #f4f4f5; overflow: hidden; }
    .view img { max-width: 100%; max-height: 70vh; display: block; }
    .status { padding: 10px 16px; color: #444; min-height: 20px; }
    .status a { color: #ff3f6c; cursor: pointer; text-decoration: underline; }
    .thumbs { display: flex; gap: 6px; padding: 0 16px 14px; overflow-x: auto; }
    .thumbs img { width: 48px; height: 64px; object-fit: cover; border-radius: 6px; cursor: pointer; border: 2px solid transparent; }
    .thumbs img.on { border-color: #ff3f6c; }
    .spin { width: 36px; height: 36px; border: 4px solid #ddd; border-top-color: #ff3f6c; border-radius: 50%; animation: s 1s linear infinite; }
    @keyframes s { to { transform: rotate(360deg); } }
    .foot { padding: 0 16px 12px; color: #888; font-size: 12px; }
  `;

  let host, root, product = null, busy = false;
  const site = () => (globalThis.TryOnSites || []).find((s) => s.matches());

  function mount() {
    if (host) return;
    host = document.createElement('div');
    host.id = 'tryon-me-root';
    root = host.attachShadow({ mode: 'open' });
    root.innerHTML = `<style>${CSS}</style><button class="fab" hidden>Try on me</button>`;
    root.querySelector('.fab').onclick = () => open();
    document.documentElement.appendChild(host);
  }

  const fab = () => root?.querySelector('.fab');

  // Show the button only on supported product pages (re-checked on in-app navigation)
  let lastUrl = null;
  async function refresh() {
    if (location.href === lastUrl) return;
    lastUrl = location.href;
    close();
    product = null;
    const s = site();
    mount();
    fab().hidden = true;
    if (!s) return;
    const p = await s.extract().catch((e) => { console.warn('[TryOn]', e); return null; });
    if (location.href !== lastUrl || !p || !p.images.length) return;
    product = p;
    fab().hidden = false;
  }

  function close() { root?.querySelector('.back')?.remove(); }

  function open(pick) {
    if (!product) return;
    close();
    const back = document.createElement('div');
    back.className = 'back';
    back.innerHTML = `
      <div class="card">
        <div class="head"><b></b><button class="x" title="Close">×</button></div>
        <div class="view"><div class="spin"></div></div>
        <div class="status"></div>
        <div class="thumbs"></div>
        <div class="foot">Processed on your device. Your photo is never uploaded.</div>
      </div>`;
    back.querySelector('b').textContent = product.name || 'Try on';
    back.querySelector('.x').onclick = close;
    back.onclick = (e) => { if (e.target === back) close(); };
    const thumbs = back.querySelector('.thumbs');
    for (const url of product.images.slice(0, 8)) {
      const t = document.createElement('img');
      t.src = url; t.title = 'Use this photo of the garment';
      t.onclick = () => !busy && run(url);
      thumbs.appendChild(t);
    }
    root.appendChild(back);
    if (product.unsupported) { setView(null); setStatus(product.unsupported); return; }
    run(pick);
  }

  function setStatus(text, link) {
    const el = root?.querySelector('.back .status');
    if (!el) return;
    el.textContent = text;
    if (link) {
      const a = document.createElement('a');
      a.textContent = link;
      a.onclick = () => chrome.runtime.sendMessage({ target: 'background', type: 'openOptions' });
      el.append(' ', a);
    }
  }

  function setView(src) {
    const v = root?.querySelector('.back .view');
    if (!v) return;
    v.innerHTML = '';
    if (src === undefined) v.innerHTML = '<div class="spin"></div>';
    else if (src) { const img = document.createElement('img'); img.src = src; v.appendChild(img); }
  }

  async function run(pick) {
    busy = true;
    setView(undefined);
    setStatus('Starting...');
    try {
      const r = await chrome.runtime.sendMessage({
        target: 'background', type: 'tryon',
        images: product.images, pick, cover: product.cover, hemFit: product.hemFit,
      });
      if (!root.querySelector('.back')) return;   // closed meanwhile
      if (r?.ok) {
        setView(r.image);
        setStatus('Not right? Pick another product photo below.');
        root.querySelectorAll('.thumbs img').forEach((t) => t.classList.toggle('on', t.src === r.used));
      } else {
        setView(null);
        if (r?.code === 'nophoto') setStatus('Add your photo once to start.', 'Add photo');
        else if (r?.code === 'nopose') setStatus(r.error, 'Change photo');
        else setStatus('Try-on failed: ' + (r?.error || 'unknown error'));
      }
    } catch (e) {
      setView(null);
      setStatus('Try-on failed: ' + e.message + ' (reload the page if the extension was updated)');
    } finally {
      busy = false;
    }
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.type === 'status' && busy) setStatus(msg.text);
  });

  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  refresh();
  setInterval(refresh, 1000);   // SPA navigation (no URL-change event for content scripts)
})();
