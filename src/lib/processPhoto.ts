import type { DepthEstimationPipeline, ProgressInfo } from '@huggingface/transformers'

export type GeneratedLayer = {
  id: string
  name: string
  url: string
  opacity: number
}

export type GeneratedPhoto = {
  width: number
  height: number
  sourceUrl: string
  depth: {
    width: number
    height: number
    data: Float32Array
  }
  layers: GeneratedLayer[]
  diagnostics: GenerationDiagnostics
}

export type ProcessProgress = {
  stage: 'loading-model' | 'estimating-depth' | 'rendering-layers'
  label: string
  file?: string
  progress?: number
  loaded?: number
  total?: number
  runtime?: RuntimeBackend
  fallbackUsed?: boolean
}

export type ResourceDownloadProgress = {
  label: string
  file?: string
  progress?: number
  loaded?: number
  total?: number
  runtime?: RuntimeBackend
  fallbackUsed?: boolean
}

type DepthEstimator = DepthEstimationPipeline

type DepthOutput = Awaited<ReturnType<DepthEstimator['_call']>>

export type RuntimeBackend = 'webgpu' | 'wasm'

export type GenerationDiagnostics = {
  modelId: string
  runtime: RuntimeBackend
  fallbackUsed: boolean
  depth: string
  rendering: string
}

export type PhotoResourceFile = {
  file: string
  size?: number
  cached: boolean
}

export type PhotoResourceStatus = {
  modelId: string
  runtime: RuntimeBackend
  label: string
  files: PhotoResourceFile[]
  totalFiles: number
  cachedFiles: number
  totalBytes: number
  cachedBytes: number
  allCached: boolean
}

type DepthEstimatorBundle = {
  estimator: DepthEstimator
  runtime: RuntimeBackend
  fallbackUsed: boolean
}

const MODEL_ID = 'onnx-community/depth-anything-v2-large'
const DEPTH_TASK = 'depth-estimation'
const MAX_PROCESS_SIDE = 1024
const RESOURCE_OPTIONS: Record<RuntimeBackend, { label: string; device: RuntimeBackend; dtype: 'fp16' | 'q8' }> = {
  webgpu: {
    label: 'WebGPU fp16',
    device: 'webgpu',
    dtype: 'fp16',
  },
  wasm: {
    label: 'WASM q8',
    device: 'wasm',
    dtype: 'q8',
  },
}

let estimatorPromise: Promise<DepthEstimatorBundle> | null = null
let transformersPromise: Promise<typeof import('@huggingface/transformers')> | null = null

export async function processPhoto(
  file: File,
  onProgress: (progress: ProcessProgress) => void,
): Promise<GeneratedPhoto> {
  onProgress({ stage: 'loading-model', label: 'Loading Depth Anything V2 Large' })

  const [estimatorBundle, sourceCanvas] = await Promise.all([
    getDepthEstimator((progress, runtime) => {
      if (progress.status === 'progress') {
        return
      }

      onProgress({
        stage: 'loading-model',
        label: getProgressLabel(progress),
        file: getProgressFile(progress),
        progress: getProgressPercent(progress),
        loaded: getProgressLoaded(progress),
        total: getProgressTotal(progress),
        runtime,
        fallbackUsed: runtime === 'wasm',
      })
    }),
    imageFileToCanvas(file),
  ])

  onProgress({
    stage: 'estimating-depth',
    label: `Estimating depth (${estimatorBundle.runtime.toUpperCase()})`,
    runtime: estimatorBundle.runtime,
    fallbackUsed: estimatorBundle.fallbackUsed,
  })
  const output = (await estimatorBundle.estimator(sourceCanvas)) as DepthOutput
  const depthImage = Array.isArray(output) ? output[0].depth : output.depth
  const width = sourceCanvas.width
  const height = sourceCanvas.height
  const depth = prepareDepth(depthImage.data, depthImage.width, depthImage.height, width, height)

  onProgress({
    stage: 'rendering-layers',
    label: 'Preparing depth mesh',
    runtime: estimatorBundle.runtime,
    fallbackUsed: estimatorBundle.fallbackUsed,
  })
  const sourceUrl = await canvasToObjectUrl(sourceCanvas)

  return {
    width,
    height,
    sourceUrl,
    depth: {
      width,
      height,
      data: depth,
    },
    layers: [
      {
        id: 'mesh-source',
        name: 'Depth Mesh',
        url: sourceUrl,
        opacity: 1,
      },
    ],
    diagnostics: {
      modelId: MODEL_ID,
      runtime: estimatorBundle.runtime,
      fallbackUsed: estimatorBundle.fallbackUsed,
      depth: 'Transformers.js depth-estimation pipeline',
      rendering: 'Single source texture displaced by dense Three.js depth mesh',
    },
  }
}

export function getPreferredResourceRuntime(): RuntimeBackend {
  if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
    return 'webgpu'
  }

  return 'wasm'
}

export async function getPhotoResourceStatus(
  runtime: RuntimeBackend = getPreferredResourceRuntime(),
): Promise<PhotoResourceStatus> {
  const transformers = await getTransformers()
  const options = RESOURCE_OPTIONS[runtime]
  const cacheStatus = await transformers.ModelRegistry.is_pipeline_cached_files(DEPTH_TASK, MODEL_ID, options)
  const metadata = await Promise.all(
    cacheStatus.files.map((file) => transformers.ModelRegistry.get_file_metadata(MODEL_ID, file.file)),
  )
  const files = cacheStatus.files.map<PhotoResourceFile>((file, index) => ({
    file: file.file,
    size: metadata[index]?.size,
    cached: file.cached,
  }))
  const totalBytes = files.reduce((total, file) => total + (file.size ?? 0), 0)
  const cachedBytes = files.reduce((total, file) => total + (file.cached ? file.size ?? 0 : 0), 0)

  return {
    modelId: MODEL_ID,
    runtime,
    label: options.label,
    files,
    totalFiles: files.length,
    cachedFiles: files.filter((file) => file.cached).length,
    totalBytes,
    cachedBytes,
    allCached: cacheStatus.allCached,
  }
}

export async function preloadPhotoResources(
  onProgress: (progress: ResourceDownloadProgress) => void,
): Promise<RuntimeBackend> {
  onProgress({
    label: `Loading Depth Anything V2 Large (${getPreferredResourceRuntime().toUpperCase()})`,
    runtime: getPreferredResourceRuntime(),
    fallbackUsed: false,
  })

  const bundle = await getDepthEstimator((progress, runtime) => {
    if (progress.status === 'progress') {
      return
    }

    onProgress({
      label: getProgressLabel(progress),
      file: getProgressFile(progress),
      progress: getProgressPercent(progress),
      loaded: getProgressLoaded(progress),
      total: getProgressTotal(progress),
      runtime,
      fallbackUsed: runtime === 'wasm',
    })
  })

  return bundle.runtime
}

async function getDepthEstimator(
  onModelProgress: (progress: ProgressInfo, runtime: RuntimeBackend) => void,
): Promise<DepthEstimatorBundle> {
  if (estimatorPromise) {
    return estimatorPromise
  }

  estimatorPromise = createDepthEstimator(onModelProgress)
  return estimatorPromise
}

async function createDepthEstimator(
  onModelProgress: (progress: ProgressInfo, runtime: RuntimeBackend) => void,
): Promise<DepthEstimatorBundle> {
  const transformers = await getTransformers()

  try {
    const estimator = (await transformers.pipeline('depth-estimation', MODEL_ID, {
      device: 'webgpu',
      dtype: 'fp16',
      progress_callback: (progress) => onModelProgress(progress, 'webgpu'),
    })) as DepthEstimator

    return {
      estimator,
      runtime: 'webgpu',
      fallbackUsed: false,
    }
  } catch {
    const estimator = (await transformers.pipeline('depth-estimation', MODEL_ID, {
      device: 'wasm',
      dtype: 'q8',
      progress_callback: (progress) => onModelProgress(progress, 'wasm'),
    })) as DepthEstimator

    return {
      estimator,
      runtime: 'wasm',
      fallbackUsed: true,
    }
  }
}

async function getTransformers(): Promise<typeof import('@huggingface/transformers')> {
  if (!transformersPromise) {
    transformersPromise = import('@huggingface/transformers').then((transformers) => {
      transformers.env.allowLocalModels = false
      return transformers
    })
  }

  return transformersPromise
}

async function imageFileToCanvas(file: File): Promise<HTMLCanvasElement> {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  const scale = Math.min(1, MAX_PROCESS_SIDE / Math.max(bitmap.width, bitmap.height))
  const width = Math.max(1, Math.round(bitmap.width * scale))
  const height = Math.max(1, Math.round(bitmap.height * scale))
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d', { willReadFrequently: true })

  canvas.width = width
  canvas.height = height

  if (!context) {
    throw new Error('Canvas 2D is unavailable.')
  }

  context.drawImage(bitmap, 0, 0, width, height)
  bitmap.close()

  return canvas
}

function prepareDepth(
  source: ArrayLike<number>,
  width: number,
  height: number,
  targetWidth: number,
  targetHeight: number,
): Float32Array {
  const samples = new Float32Array(width * height)
  const stride = Math.max(1, Math.floor(source.length / Math.max(1, width * height)))

  for (let index = 0; index < samples.length; index += 1) {
    samples[index] = sanitizeNumber(source[index * stride])
  }

  const low = percentileNumber(samples, 0.02)
  const high = percentileNumber(samples, 0.98)
  const range = Math.max(0.0001, high - low)
  const normalized = new Float32Array(targetWidth * targetHeight)

  for (let y = 0; y < targetHeight; y += 1) {
    const sourceY = targetHeight > 1 ? (y / (targetHeight - 1)) * (height - 1) : 0
    const y0 = Math.floor(sourceY)
    const y1 = Math.min(height - 1, y0 + 1)
    const ty = sourceY - y0

    for (let x = 0; x < targetWidth; x += 1) {
      const sourceX = targetWidth > 1 ? (x / (targetWidth - 1)) * (width - 1) : 0
      const x0 = Math.floor(sourceX)
      const x1 = Math.min(width - 1, x0 + 1)
      const tx = sourceX - x0
      const top = lerpNumber(samples[y0 * width + x0], samples[y0 * width + x1], tx)
      const bottom = lerpNumber(samples[y1 * width + x0], samples[y1 * width + x1], tx)
      const value = lerpNumber(top, bottom, ty)

      normalized[y * targetWidth + x] = clampNumber((value - low) / range, 0, 1)
    }
  }

  return boxBlurFloat(normalized, targetWidth, targetHeight, 2, 2)
}

function percentileNumber(values: Float32Array, percentile: number): number {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY

  for (const value of values) {
    if (!Number.isFinite(value)) {
      continue
    }

    min = Math.min(min, value)
    max = Math.max(max, value)
  }

  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return 0
  }

  if (max <= min) {
    return min
  }

  const histogram = new Uint32Array(1024)

  for (const value of values) {
    if (!Number.isFinite(value)) {
      continue
    }

    const bin = clampNumber(Math.floor(((value - min) / (max - min)) * (histogram.length - 1)), 0, histogram.length - 1)
    histogram[bin] += 1
  }

  const target = Math.floor(values.length * percentile)
  let count = 0

  for (let value = 0; value < histogram.length; value += 1) {
    count += histogram[value]

    if (count >= target) {
      return min + (value / (histogram.length - 1)) * (max - min)
    }
  }

  return max
}

function getProgressFile(progress: ProgressInfo): string | undefined {
  return 'file' in progress ? progress.file : undefined
}

function getProgressLabel(progress: ProgressInfo): string {
  if (progress.status === 'download' || progress.status === 'progress_total') {
    return 'Downloading model resources'
  }

  if (progress.status === 'done') {
    return 'Caching model resources'
  }

  if (progress.status === 'ready') {
    return 'Preparing depth model'
  }

  return 'Loading Depth Anything V2 Large'
}

function getProgressPercent(progress: ProgressInfo): number | undefined {
  return 'progress' in progress ? progress.progress : undefined
}

function getProgressLoaded(progress: ProgressInfo): number | undefined {
  return 'loaded' in progress ? progress.loaded : undefined
}

function getProgressTotal(progress: ProgressInfo): number | undefined {
  return 'total' in progress ? progress.total : undefined
}

function boxBlurFloat(source: Float32Array, width: number, height: number, radius: number, iterations: number): Float32Array {
  let current: Float32Array<ArrayBufferLike> = source
  let horizontal = new Float32Array(source.length)
  let output: Float32Array<ArrayBufferLike> = new Float32Array(source.length)

  for (let pass = 0; pass < iterations; pass += 1) {
    for (let y = 0; y < height; y += 1) {
      const row = y * width
      let sum = 0
      let count = 0

      for (let x = -radius; x <= radius; x += 1) {
        if (x >= 0 && x < width) {
          sum += current[row + x]
          count += 1
        }
      }

      for (let x = 0; x < width; x += 1) {
        horizontal[row + x] = sum / count

        const removeX = x - radius
        const addX = x + radius + 1

        if (removeX >= 0) {
          sum -= current[row + removeX]
          count -= 1
        }

        if (addX < width) {
          sum += current[row + addX]
          count += 1
        }
      }
    }

    for (let x = 0; x < width; x += 1) {
      let sum = 0
      let count = 0

      for (let y = -radius; y <= radius; y += 1) {
        if (y >= 0 && y < height) {
          sum += horizontal[y * width + x]
          count += 1
        }
      }

      for (let y = 0; y < height; y += 1) {
        output[y * width + x] = sum / count

        const removeY = y - radius
        const addY = y + radius + 1

        if (removeY >= 0) {
          sum -= horizontal[removeY * width + x]
          count -= 1
        }

        if (addY < height) {
          sum += horizontal[addY * width + x]
          count += 1
        }
      }
    }

    const swap = current
    current = output
    output = swap
    horizontal = new Float32Array(source.length)
  }

  return current
}

async function canvasToObjectUrl(canvas: HTMLCanvasElement): Promise<string> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((result) => {
      if (result) {
        resolve(result)
      } else {
        reject(new Error('Could not encode source texture.'))
      }
    }, 'image/png')
  })

  return URL.createObjectURL(blob)
}

function lerpNumber(start: number, end: number, amount: number): number {
  return start + (end - start) * amount
}

function sanitizeNumber(value: number | undefined): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0
}

function clampNumber(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}
