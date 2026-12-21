// Myntra product pages: product data comes from the page's `window.__myx = {...}` JSON
// (images + category), so no gallery scraping is needed. Registers on globalThis.TryOnSites.
(() => {
  const SIZE = [['($height)', 1080], ['($qualityPercentage)', 90], ['($width)', 810]];
  const productId = () => location.pathname.match(/\/(\d+)\/buy\/?$/)?.[1] || null;

  function parseMyx(scriptsText) {
    for (const t of scriptsText) {
      const i = t.indexOf('window.__myx = {');
      if (i < 0) continue;
      try { return JSON.parse(t.slice(t.indexOf('{', i), t.lastIndexOf('}') + 1)); } catch { /* next */ }
    }
    return null;
  }

  // After in-app navigation the inline JSON still describes the first product: fetch this page's HTML
  async function pdpData(id) {
    let myx = parseMyx([...document.scripts].map((s) => s.textContent));
    if (String(myx?.pdpData?.id) !== id) {
      const html = await (await fetch(location.href, { credentials: 'include' })).text();
      const doc = new DOMParser().parseFromString(html, 'text/html');
      myx = parseMyx([...doc.scripts].map((s) => s.textContent));
    }
    const pd = myx?.pdpData;
    return String(pd?.id) === id ? pd : null;
  }

  // Which try-on mode a product needs, from Myntra's category
  function coverFor(a) {
    if (a.masterCategory !== 'Apparel') return null;
    const art = (a.articleType || '').toLowerCase(), sub = (a.subCategory || '').toLowerCase();
    if (/kurta set|co-ords|clothing set|lehenga|saree|dress|jumpsuit|playsuit|salwar|dungaree/.test(art + ' ' + sub)) return { cover: 'full' };
    if (/kurta|kurti|tunic/.test(art)) return { cover: 'top', hemFit: false };   // long tops: keep their length
    if (sub === 'topwear') return { cover: 'top' };
    if (sub === 'bottomwear') return { unsupported: 'Bottoms (jeans, trousers, skirts alone) are not supported yet.' };
    return { unsupported: `${a.articleType || 'This item'} is not supported yet. Try tops, kurtas, dresses or sarees.` };
  }

  function domImages() {   // fallback: gallery background images
    return [...document.querySelectorAll('.image-grid-image')]
      .map((el) => getComputedStyle(el).backgroundImage.match(/url\("?(.*?)"?\)/)?.[1])
      .filter(Boolean);
  }

  (globalThis.TryOnSites ||= []).push({
    name: 'Myntra',
    matches: () => location.hostname.endsWith('myntra.com') && !!productId(),
    productId,
    // -> { id, name, images: [url], cover, hemFit, unsupported? } or null
    async extract() {
      const id = productId();
      if (!id) return null;
      const pd = await pdpData(id).catch(() => null);
      if (!pd) {
        const images = domImages();
        return images.length ? { id, name: document.title, images, cover: 'auto' } : null;
      }
      const kind = coverFor(pd.analytics || {});
      if (!kind) return null;   // not clothing: no button
      const album = pd.media?.albums?.find((a) => a.name === 'default') || pd.media?.albums?.[0];
      const images = (album?.images || [])
        .map((im) => SIZE.reduce((u, [k, v]) => u.replaceAll(k, v), im.secureSrc || im.src || ''))
        .filter((u) => u.startsWith('http'))
        .map((u) => u.replace(/^http:/, 'https:'));
      return { id, name: pd.name, images, cover: kind.cover, hemFit: kind.hemFit ?? true, unsupported: kind.unsupported };
    },
  });
})();
