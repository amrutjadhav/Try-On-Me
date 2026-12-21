// On-device storage: user photo in IndexedDB (extension origin only), settings in chrome.storage.
const DB = 'tryon', STORE = 'photos', KEY = 'default';

function open() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

async function tx(mode, fn) {
  const db = await open();
  return new Promise((res, rej) => {
    const t = db.transaction(STORE, mode);
    const req = fn(t.objectStore(STORE));
    t.oncomplete = () => { db.close(); res(req?.result); };
    t.onerror = () => { db.close(); rej(t.error); };
  });
}

// { blob, updated } or undefined
export const getPhoto = () => tx('readonly', (s) => s.get(KEY));
export const savePhoto = (blob) => tx('readwrite', (s) => s.put({ blob, updated: Date.now() }, KEY));
export const deletePhoto = () => tx('readwrite', (s) => s.delete(KEY));

export const DEFAULT_SETTINGS = { tone: true, lama: false };
export async function getSettings() {
  const { settings } = await chrome.storage.local.get('settings');
  return { ...DEFAULT_SETTINGS, ...settings };
}
export const saveSettings = (settings) => chrome.storage.local.set({ settings });

// Everything this extension stored: photo, settings, downloaded models
export async function deleteAll() {
  await new Promise((res) => { const r = indexedDB.deleteDatabase(DB); r.onsuccess = r.onerror = r.onblocked = res; });
  await chrome.storage.local.clear();
  for (const k of await caches.keys()) await caches.delete(k);
}
