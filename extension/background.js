import { getSettings } from './lib/store.js';

// Routes try-on requests from content scripts to the offscreen document (where the models run)
// and relays progress back to the requesting tab.

const OFFSCREEN = 'offscreen/offscreen.html';
let creating = null;

async function ensureOffscreen() {
  const url = chrome.runtime.getURL(OFFSCREEN);
  const existing = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'], documentUrls: [url] });
  if (existing.length) return;
  creating ??= chrome.offscreen.createDocument({
    url: OFFSCREEN,
    reasons: ['WORKERS', 'BLOBS'],
    justification: 'Run on-device image models (segmentation, pose, warping) for virtual try-on.',
  }).finally(() => { creating = null; });
  await creating;
}

chrome.action.onClicked.addListener(() => chrome.runtime.openOptionsPage());

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.target !== 'background') return;

  if (msg.type === 'tryon' || msg.type === 'prepare') {
    // tryon: from a content script (tab id known); prepare: from the options page
    const tabId = sender.tab?.id ?? null;
    Promise.all([ensureOffscreen(), getSettings()])
      .then(([, settings]) => chrome.runtime.sendMessage({ ...msg, target: 'offscreen', tabId, settings }))
      .then(sendResponse)
      .catch((e) => sendResponse({ ok: false, error: e.message }));
    return true;   // async response
  }

  if (msg.type === 'status') {   // offscreen -> tab or options page
    if (msg.tabId != null) chrome.tabs.sendMessage(msg.tabId, { type: 'status', text: msg.text }).catch(() => {});
    else chrome.runtime.sendMessage({ target: 'options', type: 'status', text: msg.text }).catch(() => {});
    return;
  }

  if (msg.type === 'openOptions') chrome.runtime.openOptionsPage();

  if (msg.type === 'reset') {   // "delete my data": drop the analysed photo held in memory
    chrome.offscreen.closeDocument().catch(() => {}).finally(() => sendResponse({ ok: true }));
    return true;
  }
});
