import type { BoundingBox, Detection, FaceDetector } from '@mediapipe/tasks-vision'

export type FaceMotion = {
  x: number
  y: number
  confidence: number
  source: string
  keypoints: FaceKeypoint[]
  box: {
    x: number
    y: number
    width: number
    height: number
  }
  videoWidth: number
  videoHeight: number
}

export type FaceKeypoint = {
  x: number
  y: number
  label?: string
}

type NormalizedBox = FaceMotion['box']
type RegionOfInterest = {
  left: number
  top: number
  right: number
  bottom: number
  label: string
}
type FaceCandidate = FaceMotion & {
  candidateScore: number
}

const WASM_ROOT = `${import.meta.env.BASE_URL}mediapipe/wasm`
const MODEL_PATH = `${import.meta.env.BASE_URL}mediapipe/models/blaze_face_short_range.tflite`
const FACE_MOTION_GAIN_X = 2.8
const FACE_MOTION_GAIN_Y = 2.35
const FACE_DETECTION_MAX_EDGE = 360
const RECENT_FACE_MS = 900

let detectorPromise: Promise<FaceDetector> | null = null
let cropCanvas: HTMLCanvasElement | null = null
let cropContext: CanvasRenderingContext2D | null = null
let lastAcceptedFace: FaceMotion | null = null
let lastAcceptedAt = 0
let searchRoiCursor = 0
let trackMissCount = 0

export async function getFaceDetector(): Promise<FaceDetector> {
  if (!detectorPromise) {
    detectorPromise = createFaceDetector()
  }

  return detectorPromise
}

export function resetFaceTracker(): void {
  lastAcceptedFace = null
  lastAcceptedAt = 0
  searchRoiCursor = 0
  trackMissCount = 0
}

export function detectFaceMotion(detector: FaceDetector, video: HTMLVideoElement): FaceMotion | null {
  const width = video.videoWidth
  const height = video.videoHeight

  if (width <= 0 || height <= 0 || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    return null
  }

  const now = performance.now()
  const candidates = collectFaceCandidates(detector, video, width, height, now)
  const faceMotion = selectFaceCandidate(candidates, now)

  if (!faceMotion) {
    if (lastAcceptedFace && now - lastAcceptedAt < 220) {
      return {
        ...lastAcceptedFace,
        confidence: lastAcceptedFace.confidence * 0.92,
      }
    }

    lastAcceptedFace = null
    lastAcceptedAt = 0
    return null
  }

  const smoothedFace = smoothFaceMotion(faceMotion, now)

  lastAcceptedFace = smoothedFace
  lastAcceptedAt = now

  return smoothedFace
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
    minDetectionConfidence: 0.38,
    minSuppressionThreshold: 0.3,
  })
}

function clampNumber(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

function collectFaceCandidates(
  detector: FaceDetector,
  video: HTMLVideoElement,
  videoWidth: number,
  videoHeight: number,
  timestamp: number,
): FaceCandidate[] {
  const roi = pickDetectionRoi(buildDetectionRois(timestamp), timestamp)

  if (!roi) {
    return []
  }

  const candidate = detectFaceCandidateInRoi(detector, video, roi, videoWidth, videoHeight, timestamp)

  if (candidate) {
    trackMissCount = 0
    return [candidate]
  }

  if (lastAcceptedFace && timestamp - lastAcceptedAt < RECENT_FACE_MS) {
    trackMissCount += 1
  }

  return []
}

function buildDetectionRois(timestamp: number): RegionOfInterest[] {
  const hasRecentFace = Boolean(lastAcceptedFace && timestamp - lastAcceptedAt < RECENT_FACE_MS)
  const rois: RegionOfInterest[] = []

  if (hasRecentFace && lastAcceptedFace) {
    rois.push(expandBoxToRoi(lastAcceptedFace.box, 2.45, 'track'))
  }

  rois.push({ left: 0.08, top: 0, right: 0.92, bottom: 0.78, label: 'center' })

  if (hasRecentFace) {
    rois.push({ left: 0, top: 0, right: 1, bottom: 0.82, label: 'upper' })
  } else {
    rois.push({ left: 0, top: 0, right: 0.68, bottom: 0.82, label: 'left' })
    rois.push({ left: 0.32, top: 0, right: 1, bottom: 0.82, label: 'right' })
  }

  return dedupeRois(rois)
}

function expandBoxToRoi(box: NormalizedBox, scale: number, label: string): RegionOfInterest {
  const centerX = box.x + box.width * 0.5
  const centerY = box.y + box.height * 0.5
  const width = clampNumber(Math.max(box.width * scale, 0.34), 0.34, 0.96)
  const height = clampNumber(Math.max(box.height * scale, 0.42), 0.42, 0.96)
  const left = clampNumber(centerX - width * 0.5, 0, 1 - width)
  const top = clampNumber(centerY - height * 0.5, 0, 1 - height)

  return {
    left,
    top,
    right: left + width,
    bottom: top + height,
    label,
  }
}

function dedupeRois(rois: RegionOfInterest[]): RegionOfInterest[] {
  const result: RegionOfInterest[] = []

  for (const roi of rois) {
    if (!result.some((current) => getRoiDistance(current, roi) < 0.02)) {
      result.push(roi)
    }
  }

  return result
}

function pickDetectionRoi(rois: RegionOfInterest[], timestamp: number): RegionOfInterest | null {
  if (rois.length === 0) {
    return null
  }

  const hasRecentFace = Boolean(lastAcceptedFace && timestamp - lastAcceptedAt < RECENT_FACE_MS)

  if (hasRecentFace && trackMissCount < 2) {
    return rois[0]
  }

  const recoveryRois = hasRecentFace ? rois.slice(1) : rois
  const searchRois = recoveryRois.length > 0 ? recoveryRois : rois
  const roi = searchRois[searchRoiCursor % searchRois.length]
  searchRoiCursor += 1

  return roi
}

function getRoiDistance(first: RegionOfInterest, second: RegionOfInterest): number {
  return Math.abs(first.left - second.left)
    + Math.abs(first.top - second.top)
    + Math.abs(first.right - second.right)
    + Math.abs(first.bottom - second.bottom)
}

function detectFaceCandidateInRoi(
  detector: FaceDetector,
  video: HTMLVideoElement,
  roi: RegionOfInterest,
  videoWidth: number,
  videoHeight: number,
  timestamp: number,
): FaceCandidate | null {
  const sourceX = Math.round(roi.left * videoWidth)
  const sourceY = Math.round(roi.top * videoHeight)
  const sourceWidth = Math.max(1, Math.round((roi.right - roi.left) * videoWidth))
  const sourceHeight = Math.max(1, Math.round((roi.bottom - roi.top) * videoHeight))
  const detectionScale = Math.min(1, FACE_DETECTION_MAX_EDGE / Math.max(sourceWidth, sourceHeight))
  const detectionWidth = Math.max(1, Math.round(sourceWidth * detectionScale))
  const detectionHeight = Math.max(1, Math.round(sourceHeight * detectionScale))
  const context = getCropContext(detectionWidth, detectionHeight)

  if (!context || !cropCanvas) {
    return null
  }

  context.drawImage(video, sourceX, sourceY, sourceWidth, sourceHeight, 0, 0, detectionWidth, detectionHeight)

  const result = detector.detectForVideo(cropCanvas, timestamp)
  const detection = result.detections.reduce<Detection | null>((best, next) => {
    if (!next.boundingBox) {
      return best
    }

    if (!best) {
      return next
    }

    return compareDetections(next, best) > 0 ? next : best
  }, null)

  if (!detection?.boundingBox) {
    return null
  }

  const cropBox = normalizeBoundingBox(detection.boundingBox, detectionWidth, detectionHeight)
  const box = mapBoxFromRoi(cropBox, roi)

  if (!isPlausibleFaceBox(box)) {
    return null
  }

  const keypoints = normalizeFaceKeypoints(detection.keypoints).map((keypoint) => mapPointFromRoi(keypoint, roi))
  const centerX = box.x + box.width * 0.5
  const centerY = box.y + box.height * 0.5
  const confidence = getDetectionScore(detection)
  const faceMotion: FaceMotion = {
    x: clampNumber((0.5 - centerX) * FACE_MOTION_GAIN_X, -1, 1),
    y: clampNumber((centerY - 0.5) * FACE_MOTION_GAIN_Y, -1, 1),
    confidence,
    source: `mediapipe:${roi.label}`,
    keypoints,
    box,
    videoWidth,
    videoHeight,
  }

  return {
    ...faceMotion,
    candidateScore: scoreFaceCandidate(faceMotion),
  }
}

function getCropContext(width: number, height: number): CanvasRenderingContext2D | null {
  if (typeof document === 'undefined') {
    return null
  }

  if (!cropCanvas) {
    cropCanvas = document.createElement('canvas')
    cropContext = cropCanvas.getContext('2d')
  }

  if (cropCanvas.width !== width) {
    cropCanvas.width = width
  }

  if (cropCanvas.height !== height) {
    cropCanvas.height = height
  }

  return cropContext
}

function mapBoxFromRoi(box: NormalizedBox, roi: RegionOfInterest): NormalizedBox {
  const roiWidth = roi.right - roi.left
  const roiHeight = roi.bottom - roi.top

  return {
    x: clampNumber(roi.left + box.x * roiWidth, 0, 1),
    y: clampNumber(roi.top + box.y * roiHeight, 0, 1),
    width: clampNumber(box.width * roiWidth, 0, 1),
    height: clampNumber(box.height * roiHeight, 0, 1),
  }
}

function mapPointFromRoi(keypoint: FaceKeypoint, roi: RegionOfInterest): FaceKeypoint {
  return {
    x: clampNumber(roi.left + keypoint.x * (roi.right - roi.left), 0, 1),
    y: clampNumber(roi.top + keypoint.y * (roi.bottom - roi.top), 0, 1),
    label: keypoint.label,
  }
}

function isPlausibleFaceBox(box: NormalizedBox): boolean {
  const aspectRatio = box.width / Math.max(box.height, 0.001)
  const area = box.width * box.height

  return box.width >= 0.08
    && box.height >= 0.1
    && box.width <= 0.72
    && box.height <= 0.82
    && area >= 0.014
    && aspectRatio >= 0.48
    && aspectRatio <= 1.65
}

function selectFaceCandidate(candidates: FaceCandidate[], timestamp: number): FaceMotion | null {
  const threshold = lastAcceptedFace && timestamp - lastAcceptedAt < RECENT_FACE_MS ? 0.18 : 0.46
  const best = candidates.reduce<FaceCandidate | null>((currentBest, candidate) => {
    if (!currentBest || candidate.candidateScore > currentBest.candidateScore) {
      return candidate
    }

    return currentBest
  }, null)

  if (!best || best.candidateScore < threshold) {
    return null
  }

  return best
}

function scoreFaceCandidate(candidate: FaceMotion): number {
  const centerX = candidate.box.x + candidate.box.width * 0.5
  const centerY = candidate.box.y + candidate.box.height * 0.5
  let score = candidate.confidence

  if (lastAcceptedFace && performance.now() - lastAcceptedAt < RECENT_FACE_MS) {
    const lastCenterX = lastAcceptedFace.box.x + lastAcceptedFace.box.width * 0.5
    const lastCenterY = lastAcceptedFace.box.y + lastAcceptedFace.box.height * 0.5
    const distance = Math.hypot(centerX - lastCenterX, centerY - lastCenterY)
    const overlap = getBoxIou(candidate.box, lastAcceptedFace.box)
    const areaRatio = (candidate.box.width * candidate.box.height) / Math.max(lastAcceptedFace.box.width * lastAcceptedFace.box.height, 0.001)

    score += overlap * 1.25
    score -= Math.max(0, distance - 0.18) * 2.8
    score -= Math.abs(Math.log(areaRatio)) * 0.12

    if (distance > 0.34 && overlap < 0.04) {
      score -= 1.4
    }
  } else {
    score -= Math.abs(centerX - 0.5) * 0.9
    score -= Math.max(0, centerY - 0.58) * 2.2

    if (candidate.box.y > 0.46) {
      score -= 0.55
    }

    if (candidate.box.y + candidate.box.height > 0.94) {
      score -= 0.35
    }
  }

  if (candidate.source.endsWith(':track')) {
    score += 0.18
  }

  return score
}

function smoothFaceMotion(candidate: FaceMotion, timestamp: number): FaceMotion {
  if (!lastAcceptedFace || timestamp - lastAcceptedAt >= RECENT_FACE_MS) {
    return candidate
  }

  const amount = getFaceSmoothingAmount(lastAcceptedFace.box, candidate.box)
  const box = interpolateBox(lastAcceptedFace.box, candidate.box, amount)
  const centerX = box.x + box.width * 0.5
  const centerY = box.y + box.height * 0.5

  return {
    ...candidate,
    x: clampNumber((0.5 - centerX) * FACE_MOTION_GAIN_X, -1, 1),
    y: clampNumber((centerY - 0.5) * FACE_MOTION_GAIN_Y, -1, 1),
    confidence: candidate.confidence * amount + lastAcceptedFace.confidence * (1 - amount),
    box,
  }
}

function interpolateBox(current: NormalizedBox, target: NormalizedBox, amount: number): NormalizedBox {
  return {
    x: current.x + (target.x - current.x) * amount,
    y: current.y + (target.y - current.y) * amount,
    width: current.width + (target.width - current.width) * amount,
    height: current.height + (target.height - current.height) * amount,
  }
}

function getFaceSmoothingAmount(current: NormalizedBox, target: NormalizedBox): number {
  const currentCenterX = current.x + current.width * 0.5
  const currentCenterY = current.y + current.height * 0.5
  const targetCenterX = target.x + target.width * 0.5
  const targetCenterY = target.y + target.height * 0.5
  const distance = Math.hypot(targetCenterX - currentCenterX, targetCenterY - currentCenterY)

  return clampNumber(0.5 + distance * 1.35, 0.5, 0.74)
}

function normalizeFaceKeypoints(keypoints: Detection['keypoints']): FaceKeypoint[] {
  return keypoints
    .filter((keypoint) => isFiniteNormalizedPoint(keypoint.x, keypoint.y))
    .map((keypoint) => ({
      x: keypoint.x,
      y: keypoint.y,
      label: keypoint.label,
    }))
}

function normalizeBoundingBox(box: BoundingBox, width: number, height: number): NormalizedBox {
  const boxX = clampNumber(box.originX / width, 0, 1)
  const boxY = clampNumber(box.originY / height, 0, 1)
  const boxRight = clampNumber((box.originX + box.width) / width, 0, 1)
  const boxBottom = clampNumber((box.originY + box.height) / height, 0, 1)

  return {
    x: boxX,
    y: boxY,
    width: Math.max(0, boxRight - boxX),
    height: Math.max(0, boxBottom - boxY),
  }
}

function isFiniteNormalizedPoint(x: number, y: number): boolean {
  return Number.isFinite(x) && Number.isFinite(y) && x >= 0 && x <= 1 && y >= 0 && y <= 1
}

function compareDetections(next: Detection, current: Detection): number {
  const scoreDifference = getDetectionScore(next) - getDetectionScore(current)

  if (Math.abs(scoreDifference) > 0.01) {
    return scoreDifference
  }

  return getBoxArea(next.boundingBox) - getBoxArea(current.boundingBox)
}

function getDetectionScore(detection: Detection): number {
  return detection.categories.reduce((best, category) => Math.max(best, category.score), 0)
}

function getBoxArea(box: BoundingBox | undefined): number {
  return box ? box.width * box.height : 0
}

function getBoxIou(first: NormalizedBox, second: NormalizedBox): number {
  const left = Math.max(first.x, second.x)
  const top = Math.max(first.y, second.y)
  const right = Math.min(first.x + first.width, second.x + second.width)
  const bottom = Math.min(first.y + first.height, second.y + second.height)
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top)
  const union = first.width * first.height + second.width * second.height - intersection

  return union > 0 ? intersection / union : 0
}
