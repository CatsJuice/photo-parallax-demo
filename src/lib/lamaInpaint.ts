import * as ort from 'onnxruntime-web/all'

type LaMaRuntime = 'webgpu' | 'wasm'
type LaMaSessionBundle = {
  session: ort.InferenceSession
  runtime: LaMaRuntime
  fallbackUsed: boolean
}
type PreparedInputs = ReturnType<typeof prepareInputs>

export type LaMaProgress = {
  label: string
  progress?: number
  runtime?: LaMaRuntime
  fallbackUsed?: boolean
}

export type LaMaResult = {
  pixels: Uint8ClampedArray
  runtime: LaMaRuntime
  fallbackUsed: boolean
}

const MODEL_URL = 'https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx'
const MODEL_SIZE = 512
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.25.1/dist/'

let sessionPromise: Promise<LaMaSessionBundle> | null = null
let wasmSessionPromise: Promise<LaMaSessionBundle> | null = null
let modelBufferPromise: Promise<ArrayBuffer> | null = null

ort.env.wasm.wasmPaths = ORT_WASM_CDN
ort.env.logLevel = 'error'

export async function inpaintWithLaMa(
  source: ImageData,
  holeMask: Uint8Array,
  onProgress: (progress: LaMaProgress) => void,
): Promise<LaMaResult> {
  const prepared = prepareInputs(source, holeMask)
  let bundle = await getSession(onProgress)
  let tensor: ort.Tensor

  try {
    tensor = await runLaMaSession(bundle, prepared, onProgress)
  } catch (error) {
    if (bundle.runtime !== 'webgpu') {
      throw error
    }

    onProgress({
      label: 'LaMa WebGPU failed, retrying WASM',
      runtime: 'wasm',
      fallbackUsed: true,
    })
    const fallbackPromise = getWasmSession(onProgress)
    sessionPromise = fallbackPromise
    bundle = await fallbackPromise
    tensor = await runLaMaSession(bundle, prepared, onProgress)
  }

  const lamaCanvas = tensorToCanvas(tensor)
  const cropped = document.createElement('canvas')
  const croppedContext = cropped.getContext('2d', { willReadFrequently: true })

  cropped.width = source.width
  cropped.height = source.height

  if (!croppedContext) {
    throw new Error('Canvas 2D is unavailable.')
  }

  croppedContext.drawImage(
    lamaCanvas,
    prepared.box.x,
    prepared.box.y,
    prepared.box.width,
    prepared.box.height,
    0,
    0,
    source.width,
    source.height,
  )

  const generated = croppedContext.getImageData(0, 0, source.width, source.height)
  const blendMask = blurMask(holeMask, source.width, source.height, 5, 2)
  const pixels = new Uint8ClampedArray(source.data)

  for (let index = 0; index < blendMask.length; index += 1) {
    const alpha = blendMask[index]

    if (alpha <= 0) {
      continue
    }

    const pixel = index * 4
    pixels[pixel] = Math.round(pixels[pixel] * (1 - alpha) + generated.data[pixel] * alpha)
    pixels[pixel + 1] = Math.round(pixels[pixel + 1] * (1 - alpha) + generated.data[pixel + 1] * alpha)
    pixels[pixel + 2] = Math.round(pixels[pixel + 2] * (1 - alpha) + generated.data[pixel + 2] * alpha)
    pixels[pixel + 3] = 255
  }

  return {
    pixels,
    runtime: bundle.runtime,
    fallbackUsed: bundle.fallbackUsed,
  }
}

async function runLaMaSession(
  bundle: LaMaSessionBundle,
  prepared: PreparedInputs,
  onProgress: (progress: LaMaProgress) => void,
): Promise<ort.Tensor> {
  onProgress({
    label: `Running LaMa (${bundle.runtime.toUpperCase()})`,
    runtime: bundle.runtime,
    fallbackUsed: bundle.fallbackUsed,
  })

  const output = await bundle.session.run({
    image: new ort.Tensor('float32', prepared.image, [1, 3, MODEL_SIZE, MODEL_SIZE]),
    mask: new ort.Tensor('float32', prepared.mask, [1, 1, MODEL_SIZE, MODEL_SIZE]),
  })

  return output[bundle.session.outputNames[0]]
}

async function getSession(onProgress: (progress: LaMaProgress) => void): Promise<LaMaSessionBundle> {
  if (sessionPromise) {
    return sessionPromise
  }

  sessionPromise = createSession(onProgress)
  return sessionPromise
}

async function createSession(onProgress: (progress: LaMaProgress) => void): Promise<LaMaSessionBundle> {
  const model = await getModelBuffer(onProgress)

  try {
    const session = await ort.InferenceSession.create(model, {
      executionProviders: ['webgpu'],
      graphOptimizationLevel: 'all',
    })

    return {
      session,
      runtime: 'webgpu',
      fallbackUsed: false,
    }
  } catch {
    return getWasmSession(onProgress)
  }
}

async function getWasmSession(onProgress: (progress: LaMaProgress) => void): Promise<LaMaSessionBundle> {
  if (wasmSessionPromise) {
    return wasmSessionPromise
  }

  wasmSessionPromise = createWasmSession(onProgress)
  return wasmSessionPromise
}

async function createWasmSession(onProgress: (progress: LaMaProgress) => void): Promise<LaMaSessionBundle> {
  const model = await getModelBuffer(onProgress)
  onProgress({ label: 'Loading LaMa WASM fallback', runtime: 'wasm', fallbackUsed: true })

  const session = await ort.InferenceSession.create(model, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })

  return {
    session,
    runtime: 'wasm',
    fallbackUsed: true,
  }
}

async function getModelBuffer(onProgress: (progress: LaMaProgress) => void): Promise<ArrayBuffer> {
  if (modelBufferPromise) {
    return modelBufferPromise
  }

  modelBufferPromise = downloadModel(onProgress)
  return modelBufferPromise
}

async function downloadModel(onProgress: (progress: LaMaProgress) => void): Promise<ArrayBuffer> {
  onProgress({ label: 'Downloading LaMa inpainting model' })

  const response = await fetch(MODEL_URL)

  if (!response.ok) {
    throw new Error(`Could not download LaMa model: ${response.status}`)
  }

  if (!response.body) {
    return response.arrayBuffer()
  }

  const contentLength = Number(response.headers.get('content-length') || 0)
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let received = 0

  while (true) {
    const { done, value } = await reader.read()

    if (done) {
      break
    }

    chunks.push(value)
    received += value.byteLength

    if (contentLength > 0) {
      onProgress({
        label: 'Downloading LaMa inpainting model',
        progress: (received / contentLength) * 100,
      })
    }
  }

  const output = new Uint8Array(received)
  let offset = 0

  for (const chunk of chunks) {
    output.set(chunk, offset)
    offset += chunk.byteLength
  }

  return output.buffer
}

function prepareInputs(source: ImageData, mask: Uint8Array) {
  const sourceCanvas = document.createElement('canvas')
  const maskCanvas = document.createElement('canvas')
  const sourceContext = sourceCanvas.getContext('2d')
  const maskContext = maskCanvas.getContext('2d')
  const box = fitBox(source.width, source.height, MODEL_SIZE)

  sourceCanvas.width = MODEL_SIZE
  sourceCanvas.height = MODEL_SIZE
  maskCanvas.width = MODEL_SIZE
  maskCanvas.height = MODEL_SIZE

  if (!sourceContext || !maskContext) {
    throw new Error('Canvas 2D is unavailable.')
  }

  const originalCanvas = document.createElement('canvas')
  const originalContext = originalCanvas.getContext('2d')
  const originalMaskCanvas = document.createElement('canvas')
  const originalMaskContext = originalMaskCanvas.getContext('2d')

  originalCanvas.width = source.width
  originalCanvas.height = source.height
  originalMaskCanvas.width = source.width
  originalMaskCanvas.height = source.height

  if (!originalContext || !originalMaskContext) {
    throw new Error('Canvas 2D is unavailable.')
  }

  originalContext.putImageData(source, 0, 0)
  originalMaskContext.putImageData(maskToImageData(mask, source.width, source.height), 0, 0)
  sourceContext.drawImage(originalCanvas, 0, 0, source.width, source.height, box.x, box.y, box.width, box.height)
  maskContext.drawImage(originalMaskCanvas, 0, 0, source.width, source.height, box.x, box.y, box.width, box.height)

  return {
    image: canvasToBgrFloat(sourceCanvas),
    mask: maskCanvasToFloat(maskCanvas),
    box,
  }
}

function canvasToBgrFloat(canvas: HTMLCanvasElement): Float32Array {
  const context = canvas.getContext('2d', { willReadFrequently: true })

  if (!context) {
    throw new Error('Canvas 2D is unavailable.')
  }

  const data = context.getImageData(0, 0, canvas.width, canvas.height).data
  const stride = canvas.width * canvas.height
  const output = new Float32Array(stride * 3)

  for (let index = 0; index < stride; index += 1) {
    const pixel = index * 4
    output[index] = data[pixel + 2] / 255
    output[index + stride] = data[pixel + 1] / 255
    output[index + stride * 2] = data[pixel] / 255
  }

  return output
}

function maskCanvasToFloat(canvas: HTMLCanvasElement): Float32Array {
  const context = canvas.getContext('2d', { willReadFrequently: true })

  if (!context) {
    throw new Error('Canvas 2D is unavailable.')
  }

  const data = context.getImageData(0, 0, canvas.width, canvas.height).data
  const output = new Float32Array(canvas.width * canvas.height)

  for (let index = 0; index < output.length; index += 1) {
    output[index] = data[index * 4] > 8 ? 1 : 0
  }

  return output
}

function tensorToCanvas(tensor: ort.Tensor): HTMLCanvasElement {
  const [, channels, height, width] = tensor.dims
  const data = tensor.data as Float32Array | Uint8Array
  const stride = width * height
  const pixels = new Uint8ClampedArray(stride * 4)

  if (channels !== 3) {
    throw new Error('Unexpected LaMa output shape.')
  }

  for (let index = 0; index < stride; index += 1) {
    const pixel = index * 4
    pixels[pixel] = clampByte(data[index + stride * 2])
    pixels[pixel + 1] = clampByte(data[index + stride])
    pixels[pixel + 2] = clampByte(data[index])
    pixels[pixel + 3] = 255
  }

  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')

  canvas.width = width
  canvas.height = height

  if (!context) {
    throw new Error('Canvas 2D is unavailable.')
  }

  context.putImageData(new ImageData(pixels, width, height), 0, 0)
  return canvas
}

function fitBox(width: number, height: number, size: number) {
  const scale = size / Math.max(width, height)
  const boxWidth = Math.round(width * scale)
  const boxHeight = Math.round(height * scale)

  return {
    x: Math.floor((size - boxWidth) / 2),
    y: Math.floor((size - boxHeight) / 2),
    width: boxWidth,
    height: boxHeight,
  }
}

function maskToImageData(mask: Uint8Array, width: number, height: number): ImageData {
  const pixels = new Uint8ClampedArray(width * height * 4)

  for (let index = 0; index < mask.length; index += 1) {
    const pixel = index * 4
    const value = mask[index] ? 255 : 0
    pixels[pixel] = value
    pixels[pixel + 1] = value
    pixels[pixel + 2] = value
    pixels[pixel + 3] = 255
  }

  return new ImageData(pixels, width, height)
}

function blurMask(mask: Uint8Array, width: number, height: number, radius: number, iterations: number): Float32Array {
  let current = new Float32Array(mask.length)

  for (let index = 0; index < mask.length; index += 1) {
    current[index] = mask[index]
  }

  for (let pass = 0; pass < iterations; pass += 1) {
    const next = new Float32Array(current.length)

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        let sum = 0
        let count = 0

        for (let offsetY = -radius; offsetY <= radius; offsetY += 1) {
          const nextY = y + offsetY

          if (nextY < 0 || nextY >= height) {
            continue
          }

          for (let offsetX = -radius; offsetX <= radius; offsetX += 1) {
            const nextX = x + offsetX

            if (nextX < 0 || nextX >= width) {
              continue
            }

            sum += current[nextY * width + nextX]
            count += 1
          }
        }

        next[y * width + x] = sum / count
      }
    }

    current = next
  }

  return current
}

function clampByte(value: number): number {
  return Math.max(0, Math.min(255, Math.round(value)))
}
