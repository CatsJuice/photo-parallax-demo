# Photo Parallax Demo

A minimal Vite + React demo for testing uploaded photos with browser-side 2.5D parallax generation.

## Run

```bash
npm install
npm run dev
```

## Current scope

- Upload a local image.
- Run `onnx-community/depth-anything-v2-large` in the browser through `@huggingface/transformers`.
- In the default `Mesh` mode, keep the original photo as a single sRGB texture and displace a dense Three.js mesh with the predicted depth map.
- Keep `LDI fallback` available for comparison: it detects depth discontinuities, inpaints narrow occlusion bands, and builds depth slices over the inpainted background.
- Run OpenCV's Apache-2.0 LaMa ONNX model in the browser for depth-edge background inpainting.
- Try WebGPU first and fall back to ONNX Runtime Web WASM when WebGPU is unavailable or fails.
- Build a Three.js depth mesh by default to avoid browser-side transparent layer stacking artifacts.
- Preview the photo with a Three.js depth mesh, driven by pointer movement, gyroscope input, or browser-side camera face tracking.
- Use the bottom control switch to choose `Manual` or `Camera`; camera mode uses a local MediaPipe WASM face detector and exposes a camera picker.
- Use the default template images from the empty state, or upload a local image.
- Use `Mesh` or `LDI fallback` mode. `Mesh` is the default.

No server, Python process, or native bridge is used. Model weights are fetched in the browser at runtime and then cached by the browser. First run is intentionally slow because the large Depth Anything model is hundreds of MB, and the optional LaMa fallback model is about 92 MB.

## Quality notes

The default high-quality path is `Depth Anything V2 Large + dense depth mesh + original sRGB source texture`. The older LDI path remains as a fallback, but it is not the default because a browser-only transparent stack without the original vt-vl-lab edge/depth/color PyTorch inpainting networks produces visible compositing artifacts.
