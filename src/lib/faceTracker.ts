import type { FaceDetector } from '@mediapipe/tasks-vision'

export type FaceMotion = {
  x: number
  y: number
  confidence: number
}

const WASM_ROOT = '/mediapipe/wasm'
const MODEL_PATH = '/mediapipe/models/blaze_face_short_range.tflite'
const FACE_MOTION_GAIN_X = 2.8
const FACE_MOTION_GAIN_Y = 2.35

let detectorPromise: Promise<FaceDetector> | null = null

export async function getFaceDetector(): Promise<FaceDetector> {
  if (!detectorPromise) {
    detectorPromise = createFaceDetector()
  }

  return detectorPromise
}

export function detectFaceMotion(detector: FaceDetector, video: HTMLVideoElement): FaceMotion | null {
  const width = video.videoWidth
  const height = video.videoHeight

  if (width <= 0 || height <= 0 || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    return null
  }

  const result = detector.detectForVideo(video, performance.now())
  const face = result.detections.reduce<(typeof result.detections)[number] | null>((best, detection) => {
    if (!detection.boundingBox) {
      return best
    }

    if (!best?.boundingBox) {
      return detection
    }

    const bestArea = best.boundingBox.width * best.boundingBox.height
    const detectionArea = detection.boundingBox.width * detection.boundingBox.height

    return detectionArea > bestArea ? detection : best
  }, null)

  if (!face?.boundingBox) {
    return null
  }

  const box = face.boundingBox
  const centerX = clampNumber((box.originX + box.width * 0.5) / width, 0, 1)
  const centerY = clampNumber((box.originY + box.height * 0.5) / height, 0, 1)
  const category = face.categories.length > 0 ? face.categories[0] : undefined

  return {
    x: clampNumber((0.5 - centerX) * FACE_MOTION_GAIN_X, -1, 1),
    y: clampNumber((centerY - 0.5) * FACE_MOTION_GAIN_Y, -1, 1),
    confidence: category?.score ?? 0,
  }
}

async function createFaceDetector(): Promise<FaceDetector> {
  const { FaceDetector, FilesetResolver } = await import('@mediapipe/tasks-vision')
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT)

  return FaceDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: MODEL_PATH,
      delegate: 'CPU',
    },
    runningMode: 'VIDEO',
    minDetectionConfidence: 0.55,
    minSuppressionThreshold: 0.3,
  })
}

function clampNumber(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}
