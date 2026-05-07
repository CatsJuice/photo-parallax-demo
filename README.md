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
- Keep the original photo as a single sRGB texture and displace a dense Three.js mesh with the predicted depth map.
- Try WebGPU first and fall back to ONNX Runtime Web WASM when WebGPU is unavailable or fails.
- Preview the photo with a Three.js depth mesh, driven by pointer movement or browser-side camera face tracking.
- Use the bottom control switch to choose `Manual` or `Camera`; camera mode uses a local MediaPipe WASM face detector and exposes a camera picker.
- Use the default template images from the empty state, or upload a local image.
- Show model resource count, size, cache status, and a manual download action in the empty state.
- Show an unsupported notice and disable upload when the browser cannot provide the required image, WebAssembly, Canvas, and WebGL APIs.

No server, Python process, or native bridge is used. Model weights are fetched in the browser at runtime and then cached by the browser. First run is intentionally slow because the large Depth Anything model is hundreds of MB.

## Quality notes

The rendering path is `Depth Anything V2 Large + dense depth mesh + original sRGB source texture`. The app no longer exposes the older LDI fallback because the transparent layer stack produced visible compositing artifacts and made the UX harder to reason about.
