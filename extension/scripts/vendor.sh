#!/bin/sh
# Copy runtime libraries from node_modules into vendor/ (MV3 pages may only load local scripts).
# Run after `npm install`: sh scripts/vendor.sh
set -e
cd "$(dirname "$0")/.."
NM=node_modules
rm -rf vendor
mkdir -p vendor/transformers vendor/mediapipe/wasm vendor/ort

# Transformers.js bundles its own ONNX Runtime JS; the matching wasm files sit next to it
cp $NM/@huggingface/transformers/dist/transformers.min.js \
   $NM/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.mjs \
   $NM/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.wasm vendor/transformers/

cp $NM/@mediapipe/tasks-vision/vision_bundle.mjs vendor/mediapipe/
cp $NM/@mediapipe/tasks-vision/wasm/vision_wasm_internal.js \
   $NM/@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm vendor/mediapipe/wasm/

# Standalone ONNX Runtime for LaMa inpainting
cp $NM/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs \
   $NM/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs \
   $NM/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm vendor/ort/

du -sh vendor
