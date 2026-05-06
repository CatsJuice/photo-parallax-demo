import type { DepthEstimationPipeline, ProgressInfo } from '@huggingface/transformers'
import { inpaintWithLaMa, type LaMaResult } from './lamaInpaint'

export type GeneratedLayer = {
  id: string
  name: string
  url: string
  depthMin: number
  depthMax: number
  depthFocus: number
  kind: 'background' | 'slice' | 'mesh'
  opacity: number
}

export type GeneratedPhoto = {
  width: number
  height: number
  sourceUrl: string
  backgroundUrl?: string
  depth: {
    width: number
    height: number
    data: Float32Array
  }
  layers: GeneratedLayer[]
  diagnostics: GenerationDiagnostics
}

export type ProcessProgress = {
  stage: 'loading-model' | 'estimating-depth' | 'building-masks' | 'inpainting' | 'rendering-layers'
  label: string
  progress?: number
  runtime?: RuntimeBackend
  fallbackUsed?: boolean
}

export type RenderMode = 'auto' | 'mesh'

export type ProcessOptions = {
  mode: RenderMode
}

type DepthEstimator = DepthEstimationPipeline

type DepthOutput = Awaited<ReturnType<DepthEstimator['_call']>>

export type RuntimeBackend = 'webgpu' | 'wasm'

export type GenerationDiagnostics = {
  modelId: string
  runtime: RuntimeBackend
  fallbackUsed: boolean
  depth: string
  layering: string
  inpainting: string
  mode: RenderMode
}

type DepthEstimatorBundle = {
  estimator: DepthEstimator
  runtime: RuntimeBackend
  fallbackUsed: boolean
}

const MODEL_ID = 'onnx-community/depth-anything-v2-large'
const MAX_PROCESS_SIDE = 1024
const LDI_LAYER_COUNT = 10

let estimatorPromise: Promise<DepthEstimatorBundle> | null = null
let transformersPromise: Promise<typeof import('@huggingface/transformers')> | null = null

export async function processPhoto(
  file: File,
  onProgress: (progress: ProcessProgress) => void,
  options: ProcessOptions = { mode: 'auto' },
): Promise<GeneratedPhoto> {
  const ldiMode = options.mode === 'auto'

  onProgress({ stage: 'loading-model', label: 'Loading Depth Anything V2 Large' })

  const [estimatorBundle, sourceCanvas] = await Promise.all([
    getDepthEstimator((progress, runtime) => {
      onProgress({
        stage: 'loading-model',
        label: getProgressFile(progress)
          ? `Loading ${getProgressFile(progress)}`
          : `Loading Depth Anything V2 Large (${runtime.toUpperCase()})`,
        progress: getProgressPercent(progress),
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

  onProgress({
    stage: 'building-masks',
    label: 'Building depth layers',
    runtime: estimatorBundle.runtime,
    fallbackUsed: estimatorBundle.fallbackUsed,
  })
  const image = sourceCanvas.getContext('2d')?.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height)

  if (!image) {
    throw new Error('Could not read uploaded image pixels.')
  }

  const width = sourceCanvas.width
  const height = sourceCanvas.height
  const depth = prepareDepth(depthImage.data, depthImage.width, depthImage.height, width, height)
  const ldiHole = ldiMode ? buildDepthOcclusionMask(depth, width, height) : null

  onProgress({
    stage: 'inpainting',
    label: ldiMode ? (ldiHole ? 'Filling depth-edge occlusions' : 'Preparing LDI fallback') : 'Preparing depth mesh',
    runtime: estimatorBundle.runtime,
    fallbackUsed: estimatorBundle.fallbackUsed,
  })
  let lamaResult: LaMaResult | null = null

  if (ldiHole) {
    try {
      lamaResult = await inpaintWithLaMa(image, ldiHole, (lamaProgress) => {
        onProgress({
          stage: 'inpainting',
          label: lamaProgress.label,
          progress: lamaProgress.progress,
          runtime: lamaProgress.runtime,
          fallbackUsed: lamaProgress.fallbackUsed,
        })
      })
    } catch {
      lamaResult = null
    }
  }

  onProgress({
    stage: 'rendering-layers',
    label: ldiMode ? 'Rendering LDI fallback' : 'Rendering depth mesh',
    runtime: estimatorBundle.runtime,
    fallbackUsed: estimatorBundle.fallbackUsed,
  })
  const sourceUrl = await canvasToObjectUrl(sourceCanvas)
  let backgroundUrl: string | undefined
  let layers: GeneratedLayer[]

  if (ldiMode) {
    const backgroundPixels = ldiHole
      ? (lamaResult?.pixels ?? inpaintPixels(image.data, ldiHole, width, height))
      : new Uint8ClampedArray(image.data)

    applySolidAlpha(backgroundPixels)
    backgroundUrl = await pixelsToObjectUrl(backgroundPixels, width, height)
    layers = await buildLdiLayers(image.data, backgroundUrl, depth, width, height)
  } else {
    layers = [
      {
        id: 'mesh-source',
        name: 'Depth Mesh',
        url: sourceUrl,
        depthMin: 0,
        depthMax: 1,
        depthFocus: 0.68,
        kind: 'mesh',
        opacity: 1,
      },
    ]
  }

  return {
    width,
    height,
    sourceUrl,
    backgroundUrl,
    depth: {
      width,
      height,
      data: depth,
    },
    diagnostics: {
      modelId: MODEL_ID,
      runtime: estimatorBundle.runtime,
      fallbackUsed: estimatorBundle.fallbackUsed,
      depth: 'Transformers.js depth-estimation pipeline',
      layering: ldiMode
        ? `LDI stack with ${LDI_LAYER_COUNT} depth slices over an inpainted background`
        : 'Single source texture displaced by dense Three.js depth mesh',
      inpainting: ldiMode
        ? ldiHole
          ? lamaResult
            ? 'Depth-edge occlusion band + LaMa ONNX inpainting'
            : 'Depth-edge occlusion band + Canvas diffusion fallback'
          : 'LDI fallback without a large occlusion band'
        : 'Depth mesh render using source texture; no background inpainting',
      mode: options.mode,
    },
    layers,
  }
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

function getProgressPercent(progress: ProgressInfo): number | undefined {
  return 'progress' in progress ? progress.progress : undefined
}

function percentileFloat(values: Float32Array, percentile: number): number {
  const histogram = new Uint32Array(256)

  for (const value of values) {
    histogram[clampNumber(Math.round(value * 255), 0, 255)] += 1
  }

  const target = Math.floor(values.length * percentile)
  let count = 0

  for (let value = 0; value < histogram.length; value += 1) {
    count += histogram[value]

    if (count >= target) {
      return value / 255
    }
  }

  return 1
}

function buildDepthOcclusionMask(depth: Float32Array, width: number, height: number): Uint8Array | null {
  const gradients = new Float32Array(Math.max(1, (width - 1) * (height - 1)))
  let cursor = 0

  for (let y = 0; y < height - 1; y += 1) {
    for (let x = 0; x < width - 1; x += 1) {
      const index = y * width + x
      const dx = Math.abs(depth[index] - depth[index + 1])
      const dy = Math.abs(depth[index] - depth[index + width])
      gradients[cursor] = Math.max(dx, dy)
      cursor += 1
    }
  }

  const threshold = Math.max(0.075, percentileFloat(gradients, 0.9))
  const seeds = new Uint8Array(depth.length)

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x
      const current = depth[index]

      if (x + 1 < width) {
        const right = depth[index + 1]

        if (Math.abs(current - right) >= threshold) {
          seeds[current < right ? index : index + 1] = 1
        }
      }

      if (y + 1 < height) {
        const bottom = depth[index + width]

        if (Math.abs(current - bottom) >= threshold) {
          seeds[current < bottom ? index : index + width] = 1
        }
      }
    }
  }

  const maxSide = Math.max(width, height)
  const primary = dilateMask(seeds, width, height, clampNumber(Math.round(maxSide * 0.028), 12, 36))
  const coverage = maskCoverage(primary)

  if (coverage > 0.28) {
    const reduced = dilateMask(seeds, width, height, clampNumber(Math.round(maxSide * 0.016), 8, 22))
    return maskCoverage(reduced) > 0.002 ? reduced : null
  }

  return coverage > 0.002 ? primary : null
}

function maskCoverage(mask: Uint8Array): number {
  let count = 0

  for (const value of mask) {
    count += value
  }

  return count / mask.length
}

async function buildLdiLayers(
  sourcePixels: Uint8ClampedArray,
  backgroundUrl: string,
  depth: Float32Array,
  width: number,
  height: number,
): Promise<GeneratedLayer[]> {
  const cutPoints = buildDepthCutPoints(depth, LDI_LAYER_COUNT)
  const layers: GeneratedLayer[] = [
    {
      id: 'ldi-background',
      name: 'Background',
      url: backgroundUrl,
      depthMin: 0,
      depthMax: cutPoints[1],
      depthFocus: 0.04,
      kind: 'background',
      opacity: 1,
    },
  ]
  const layerPromises: Array<Promise<GeneratedLayer>> = []

  for (let index = 1; index < cutPoints.length - 1; index += 1) {
    const depthMin = cutPoints[index]
    const depthMax = cutPoints[index + 1]
    const depthFocus = (depthMin + depthMax) * 0.5
    const alpha = buildDepthBandAlpha(depth, depthMin, depthMax, index, cutPoints.length - 2)
    const layerPixels = createLayerTexture(sourcePixels, alpha)

    layerPromises.push(
      pixelsToObjectUrl(layerPixels, width, height).then((url) => ({
        id: `ldi-slice-${index}`,
        name: `Depth Slice ${index}`,
        url,
        depthMin,
        depthMax,
        depthFocus,
        kind: 'slice' as const,
        opacity: 1,
      })),
    )
  }

  layers.push(...(await Promise.all(layerPromises)))
  return layers
}

function buildDepthCutPoints(depth: Float32Array, layerCount: number): number[] {
  const cutPoints = [0]

  for (let index = 1; index < layerCount; index += 1) {
    cutPoints.push(percentileFloat(depth, index / layerCount))
  }

  cutPoints.push(1)

  for (let index = 1; index < cutPoints.length; index += 1) {
    cutPoints[index] = Math.max(cutPoints[index], cutPoints[index - 1] + 0.012)
  }

  cutPoints[cutPoints.length - 1] = 1

  for (let index = cutPoints.length - 2; index >= 0; index -= 1) {
    cutPoints[index] = Math.min(cutPoints[index], cutPoints[index + 1] - 0.012)
  }

  cutPoints[0] = 0
  return cutPoints
}

function buildDepthBandAlpha(
  depth: Float32Array,
  depthMin: number,
  depthMax: number,
  index: number,
  lastIndex: number,
): Float32Array {
  const alpha = new Float32Array(depth.length)

  for (let cursor = 0; cursor < depth.length; cursor += 1) {
    const value = depth[cursor]
    const lower = index === 1 ? value >= depthMin : value > depthMin
    const upper = index === lastIndex ? value <= depthMax : value <= depthMax

    alpha[cursor] = lower && upper ? 1 : 0
  }

  return alpha
}

function createLayerTexture(sourcePixels: Uint8ClampedArray, alpha: Float32Array): Uint8ClampedArray {
  const output = new Uint8ClampedArray(sourcePixels)

  for (let index = 0; index < alpha.length; index += 1) {
    output[index * 4 + 3] = Math.round(alpha[index] * 255)
  }

  return output
}

function dilateMask(mask: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  const horizontal = new Uint8Array(mask.length)
  const output = new Uint8Array(mask.length)

  for (let y = 0; y < height; y += 1) {
    let count = 0
    const row = y * width

    for (let x = 0; x <= Math.min(width - 1, radius); x += 1) {
      count += mask[row + x]
    }

    for (let x = 0; x < width; x += 1) {
      horizontal[row + x] = count > 0 ? 1 : 0

      const removeX = x - radius
      const addX = x + radius + 1

      if (removeX >= 0) {
        count -= mask[row + removeX]
      }

      if (addX < width) {
        count += mask[row + addX]
      }
    }
  }

  for (let x = 0; x < width; x += 1) {
    let count = 0

    for (let y = 0; y <= Math.min(height - 1, radius); y += 1) {
      count += horizontal[y * width + x]
    }

    for (let y = 0; y < height; y += 1) {
      output[y * width + x] = count > 0 ? 1 : 0

      const removeY = y - radius
      const addY = y + radius + 1

      if (removeY >= 0) {
        count -= horizontal[removeY * width + x]
      }

      if (addY < height) {
        count += horizontal[addY * width + x]
      }
    }
  }

  return output
}

function inpaintPixels(
  source: Uint8ClampedArray,
  holeMask: Uint8Array,
  width: number,
  height: number,
): Uint8ClampedArray {
  const output = new Uint8ClampedArray(source)
  const filled = new Uint8Array(holeMask.length)
  let unresolvedCount = 0

  for (let index = 0; index < holeMask.length; index += 1) {
    if (holeMask[index]) {
      unresolvedCount += 1
      const pixel = index * 4
      output[pixel] = 0
      output[pixel + 1] = 0
      output[pixel + 2] = 0
      output[pixel + 3] = 255
    } else {
      filled[index] = 1
    }
  }

  let unresolved = new Uint32Array(unresolvedCount)
  let next = new Uint32Array(unresolvedCount)
  let cursor = 0

  for (let index = 0; index < holeMask.length; index += 1) {
    if (holeMask[index]) {
      unresolved[cursor] = index
      cursor += 1
    }
  }

  let safety = width + height

  while (unresolvedCount > 0 && safety > 0) {
    let nextCount = 0
    let changed = 0

    for (let item = 0; item < unresolvedCount; item += 1) {
      const index = unresolved[item]
      const x = index % width
      const y = Math.floor(index / width)
      const color = averageFilledNeighbors(output, filled, width, height, x, y)

      if (color) {
        const pixel = index * 4
        output[pixel] = color.r
        output[pixel + 1] = color.g
        output[pixel + 2] = color.b
        output[pixel + 3] = 255
        filled[index] = 1
        changed += 1
      } else {
        next[nextCount] = index
        nextCount += 1
      }
    }

    if (changed === 0) {
      break
    }

    const swap = unresolved
    unresolved = next
    next = swap
    unresolvedCount = nextCount
    safety -= 1
  }

  return softenFilledArea(output, holeMask, width, height, 2)
}

function averageFilledNeighbors(
  pixels: Uint8ClampedArray,
  filled: Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number,
): { r: number; g: number; b: number } | null {
  let r = 0
  let g = 0
  let b = 0
  let count = 0

  for (let offsetY = -1; offsetY <= 1; offsetY += 1) {
    const nextY = y + offsetY

    if (nextY < 0 || nextY >= height) {
      continue
    }

    for (let offsetX = -1; offsetX <= 1; offsetX += 1) {
      if (offsetX === 0 && offsetY === 0) {
        continue
      }

      const nextX = x + offsetX

      if (nextX < 0 || nextX >= width) {
        continue
      }

      const index = nextY * width + nextX

      if (!filled[index]) {
        continue
      }

      const pixel = index * 4
      r += pixels[pixel]
      g += pixels[pixel + 1]
      b += pixels[pixel + 2]
      count += 1
    }
  }

  if (count === 0) {
    return null
  }

  return {
    r: Math.round(r / count),
    g: Math.round(g / count),
    b: Math.round(b / count),
  }
}

function softenFilledArea(
  source: Uint8ClampedArray,
  mask: Uint8Array,
  width: number,
  height: number,
  iterations: number,
): Uint8ClampedArray {
  let current: Uint8ClampedArray<ArrayBufferLike> = source
  let next: Uint8ClampedArray<ArrayBufferLike> = new Uint8ClampedArray(source.length)

  for (let pass = 0; pass < iterations; pass += 1) {
    next.set(current)

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const index = y * width + x

        if (!mask[index]) {
          continue
        }

        let r = 0
        let g = 0
        let b = 0
        let count = 0

        for (let offsetY = -1; offsetY <= 1; offsetY += 1) {
          const nextY = y + offsetY

          if (nextY < 0 || nextY >= height) {
            continue
          }

          for (let offsetX = -1; offsetX <= 1; offsetX += 1) {
            const nextX = x + offsetX

            if (nextX < 0 || nextX >= width) {
              continue
            }

            const pixel = (nextY * width + nextX) * 4
            r += current[pixel]
            g += current[pixel + 1]
            b += current[pixel + 2]
            count += 1
          }
        }

        const pixel = index * 4
        next[pixel] = Math.round(r / count)
        next[pixel + 1] = Math.round(g / count)
        next[pixel + 2] = Math.round(b / count)
      }
    }

    const swap = current
    current = next
    next = swap
  }

  return current
}

function applySolidAlpha(pixels: Uint8ClampedArray) {
  for (let index = 3; index < pixels.length; index += 4) {
    pixels[index] = 255
  }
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

async function pixelsToObjectUrl(pixels: Uint8ClampedArray, width: number, height: number): Promise<string> {
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')

  canvas.width = width
  canvas.height = height

  if (!context) {
    throw new Error('Canvas 2D is unavailable.')
  }

  const imagePixels = new Uint8ClampedArray(pixels.length)
  imagePixels.set(pixels)
  context.putImageData(new ImageData(imagePixels, width, height), 0, 0)

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((result) => {
      if (result) {
        resolve(result)
      } else {
        reject(new Error('Could not encode generated layer.'))
      }
    }, 'image/png')
  })

  return URL.createObjectURL(blob)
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
