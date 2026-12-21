# Try On Me (Chrome extension)

On-device virtual try-on for shopping sites (Myntra for now). Nothing is uploaded.

## Build
```sh
npm install
sh scripts/vendor.sh   # copies the model runtimes into vendor/
```

## Load
chrome://extensions → Developer mode → Load unpacked → this folder.
Click the toolbar icon to add your photo, then open a Myntra product page and click **Try on me**.

## Layout
- `core/` – try-on pipeline (shared with `../playground`)
- `offscreen/` – runs the models; keeps your analysed photo in memory
- `background.js` – message routing, offscreen lifecycle
- `content/` – `myntra.js` extractor (images + category from `window.__myx`), `content.js` button and overlay
- `options/` – photo upload, settings, delete-my-data
- `lib/store.js` – IndexedDB photo + chrome.storage settings

Playground: from the repo root run a static server and open `/playground/index.html`.
