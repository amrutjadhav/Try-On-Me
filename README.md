# Try On Me

A Chrome extension for virtual try-on of clothes. Upload your photo once; on a supported shop page, one click shows you wearing the garment.

**Everything runs on your device.** Your photo and the results are never uploaded. The only network traffic is the one-time model download and fetching the product image from the shop.

Currently supports **Myntra** (tops, T-shirts, kurtas, kurta sets, dresses, sarees). Clothes only, no accessories.

## Examples

Output of the pipeline from the playground: a stock photo of a man wearing a different sweater, with a model-worn shirt (left) and a kurta set (right) fitted onto him.

| Shirt (top only) | Kurta set (full outfit) |
| --- | --- |
| <img src="docs/images/result-shirt.png" width="300"> | <img src="docs/images/result-kurta.png" width="300"> |

Known weak spot: the kurta's left shoulder and sleeve are rebuilt from the mirrored side because the model's own arm hid them, and the collar edge is still rough.

## How it works

A 2D warp pipeline built from small on-device models, with no generative model:

1. **Segment** clothes, skin and hair on your photo and on the model-worn product photo (`segformer_b2_clothes`, via Transformers.js, WebGPU with a wasm fallback).
2. **Pose** keypoints on both photos (MediaPipe Pose Landmarker, heavy).
3. **Erase** your current clothes and fill in the background. Optional LaMa inpainting (`opencv/inpainting_lama`, ONNX) gives a better fill on busy backgrounds.
4. **Cut out** the garment from the product photo and refine its edges (colour matting plus guided filter).
5. **Warp** the garment onto your body: 2D bone skinning from the pose, with a silhouette-width fit, mirrored sleeves when the model's arm hides one, and separate handling for pants.
6. **Composite**: transfer your lighting and folds onto the garment, match white balance, fill neck and waist gaps, then redraw your face, hair and hands on top.

## Repository layout

| Path | What it is |
| --- | --- |
| `extension/` | The MV3 Chrome extension (see [extension/README.md](extension/README.md)) |
| `extension/core/` | The try-on pipeline, shared by the extension and the playground |
| `extension/content/` | Site extractors (`myntra.js`) and the "Try on me" button and result overlay |
| `extension/offscreen/` | Offscreen document where the models run |
| `extension/options/` | Photo upload, settings, delete-my-data |
| `playground/` | Standalone test page for the pipeline, with debug controls |

## Setup

```sh
cd extension
npm install
sh scripts/vendor.sh     # copies the model runtimes into extension/vendor/ (not committed)
```

Then open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked**, and pick the `extension/` folder.

1. Click the toolbar icon, upload a full-body, front-facing photo (arms slightly away from the body works best).
2. Open a Myntra product page and click **Try on me**.

The first run downloads about 150 MB of models, which are cached locally. LaMa (93 MB) is an opt-in setting.

## Playground

From the repo root:

```sh
python3 -m http.server 8080
# open http://localhost:8080/playground/index.html
```

Upload a photo and a garment image (flat-lay or model-worn) to tune and debug the pipeline.

## Limitations

- Best with a single clothing layer and arms away from the torso. Jackets over tops, crossed arms and heavy occlusion give poor results.
- It's a warped 2D cut-out, so loose or draped garments and sarees look flat compared with a generative approach.
- Product photos must be model-worn with a visible front-facing pose. Bottoms on their own are not supported yet.
- LaMa on WebGPU can fail on some ops; it retries on CPU (wasm), which is slower.
- Desktop Chrome 116+ with WebGPU is recommended.

## Privacy

- No backend, no analytics, no API keys.
- The photo is stored in the extension's IndexedDB; settings in `chrome.storage.local`.
- Options → **Delete my photo, settings and models** wipes all of it.
