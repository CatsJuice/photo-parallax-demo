import { type CSSProperties, type ChangeEvent, type DragEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { DepthMeshViewer } from './DepthMeshViewer'
import { detectFaceMotion, getFaceDetector, resetFaceTracker } from './lib/faceTracker'
import {
  type GeneratedPhoto,
  type PhotoResourceStatus,
  type ProcessProgress,
  type ResourceDownloadProgress,
  type RuntimeBackend,
  getPhotoResourceStatus,
  getPreferredResourceRuntime,
  preloadPhotoResources,
  processPhoto,
} from './lib/processPhoto'
import './App.css'

type MotionVector = {
  x: number
  y: number
}

type DebugFace = {
  box: {
    x: number
    y: number
    width: number
    height: number
  }
  keypoints: Array<{
    x: number
    y: number
    label?: string
  }>
  source: string
  confidence: number
  videoWidth: number
  videoHeight: number
}

type ViewControlMode = 'manual' | 'camera'

type CameraStatus = 'idle' | 'requesting' | 'loading-detector' | 'searching' | 'tracking' | 'blocked' | 'unsupported' | 'error'

type CameraDeviceChoice = {
  id: string
  label: string
}

type TemplateImage = {
  id: string
  label: string
  src: string
  fileName: string
}

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max)
const CAMERA_TRACK_INTERVAL_MS = 84
const CAMERA_SEARCH_INTERVAL_MS = 150
const DEBUG_FACE_INTERVAL_MS = 120
const CONTROL_MODE_LABELS: Record<ViewControlMode, string> = {
  manual: 'Manual',
  camera: 'Camera',
}
const REPO_URL = 'https://github.com/CatsJuice/photo-parallax-demo'
const TEMPLATE_IMAGES: TemplateImage[] = [
  {
    id: 'royal-cat',
    label: 'Royal cat',
    src: `${import.meta.env.BASE_URL}templates/royal-cat.jpg`,
    fileName: 'royal-cat.jpg',
  },
  {
    id: 'royal-rabbit',
    label: 'Royal rabbit',
    src: `${import.meta.env.BASE_URL}templates/royal-rabbit.jpg`,
    fileName: 'royal-rabbit.jpg',
  },
  {
    id: 'royal-dog',
    label: 'Royal dog',
    src: `${import.meta.env.BASE_URL}templates/royal-dog.jpg`,
    fileName: 'royal-dog.jpg',
  },
]

function App() {
  const [photo, setPhoto] = useState<GeneratedPhoto | null>(null)
  const [imageName, setImageName] = useState('')
  const [motion, setMotion] = useState<MotionVector>({ x: 0, y: 0 })
  const [progress, setProgress] = useState<ProcessProgress | null>(null)
  const [error, setError] = useState('')
  const [dragActive, setDragActive] = useState(false)
  const [resourceRuntime, setResourceRuntime] = useState<RuntimeBackend>(() => getPreferredResourceRuntime())
  const [resourceStatus, setResourceStatus] = useState<PhotoResourceStatus | null>(null)
  const [resourceChecking, setResourceChecking] = useState(false)
  const [resourceProgress, setResourceProgress] = useState<ResourceDownloadProgress | null>(null)
  const [resourceError, setResourceError] = useState('')
  const [downloadElapsedMs, setDownloadElapsedMs] = useState(0)
  const [parallaxStrength, setParallaxStrength] = useState(1.55)
  const [viewControlMode, setViewControlMode] = useState<ViewControlMode>('manual')
  const [cameraDevices, setCameraDevices] = useState<CameraDeviceChoice[]>([])
  const [selectedCameraId, setSelectedCameraId] = useState('')
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('idle')
  const [cameraError, setCameraError] = useState('')
  const [debugFace, setDebugFace] = useState<DebugFace | null>(null)
  const urlsRef = useRef<string[]>([])
  const jobRef = useRef(0)
  const cameraVideoRef = useRef<HTMLVideoElement | null>(null)
  const cameraStreamRef = useRef<MediaStream | null>(null)
  const cameraFrameRef = useRef<number | null>(null)
  const cameraMotionRef = useRef<MotionVector>({ x: 0, y: 0 })
  const cameraStatusRef = useRef<CameraStatus>('idle')

  const hasCameraSupport = useMemo(() => {
    if (typeof navigator === 'undefined') {
      return false
    }

    return Boolean(navigator.mediaDevices?.getUserMedia)
  }, [])
  const browserSupportNotice = useMemo(() => getBrowserSupportNotice(), [])
  const debugEnabled = useMemo(() => isDebugEnabled(), [])
  const canProcessPhoto = !browserSupportNotice

  const revokeGeneratedUrls = useCallback(() => {
    for (const url of urlsRef.current) {
      URL.revokeObjectURL(url)
    }

    urlsRef.current = []
  }, [])

  const refreshResourceStatus = useCallback(async (runtime: RuntimeBackend = resourceRuntime) => {
    if (!canProcessPhoto) {
      return
    }

    setResourceChecking(true)

    try {
      const nextStatus = await getPhotoResourceStatus(runtime)
      setResourceStatus(nextStatus)
      setResourceError('')
    } catch {
      setResourceError('Could not read resource cache status.')
    } finally {
      setResourceChecking(false)
    }
  }, [canProcessPhoto, resourceRuntime])

  const refreshCameraDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) {
      setCameraDevices([])
      return
    }

    const devices = await navigator.mediaDevices.enumerateDevices()
    const videoDevices = devices
      .filter((device) => device.kind === 'videoinput')
      .map((device, index) => ({
        id: device.deviceId,
        label: device.label || `Camera ${index + 1}`,
      }))

    setCameraDevices(videoDevices)
    setSelectedCameraId((current) => {
      if (!current || !videoDevices.some((device) => device.id === current)) {
        return videoDevices[0]?.id ?? ''
      }

      return current
    })
  }, [])

  const stopCamera = useCallback(() => {
    if (cameraFrameRef.current !== null) {
      window.cancelAnimationFrame(cameraFrameRef.current)
      cameraFrameRef.current = null
    }

    if (cameraStreamRef.current) {
      for (const track of cameraStreamRef.current.getTracks()) {
        track.stop()
      }

      cameraStreamRef.current = null
    }

    if (cameraVideoRef.current) {
      cameraVideoRef.current.srcObject = null
    }

    resetFaceTracker()
  }, [])

  const setCameraStatusStable = useCallback((status: CameraStatus) => {
    if (cameraStatusRef.current === status) {
      return
    }

    cameraStatusRef.current = status
    setCameraStatus(status)
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshResourceStatus()
    }, 0)

    return () => {
      window.clearTimeout(timer)
    }
  }, [refreshResourceStatus])

  useEffect(() => {
    const downloading = Boolean(resourceProgress || (progress?.stage === 'loading-model' && !resourceStatus?.allCached))

    if (!downloading) {
      return
    }

    const timer = window.setInterval(() => {
      setDownloadElapsedMs((current) => current + 500)
    }, 500)

    return () => {
      window.clearInterval(timer)
    }
  }, [progress, resourceProgress, resourceStatus])

  useEffect(() => {
    if (!hasCameraSupport) {
      return
    }

    const refreshTimer = window.setTimeout(() => {
      void refreshCameraDevices()
    }, 0)

    const handleDeviceChange = () => {
      void refreshCameraDevices()
    }

    navigator.mediaDevices.addEventListener('devicechange', handleDeviceChange)

    return () => {
      window.clearTimeout(refreshTimer)
      navigator.mediaDevices.removeEventListener('devicechange', handleDeviceChange)
    }
  }, [hasCameraSupport, refreshCameraDevices])

  useEffect(() => {
    return () => {
      stopCamera()
      revokeGeneratedUrls()
    }
  }, [revokeGeneratedUrls, stopCamera])

  useEffect(() => {
    const shouldRunCamera = Boolean(photo && (viewControlMode === 'camera' || debugEnabled))

    if (!shouldRunCamera) {
      stopCamera()
      cameraMotionRef.current = { x: 0, y: 0 }

      return
    }

    if (!hasCameraSupport) {
      return
    }

    let cancelled = false

    const startCameraTracking = async () => {
      stopCamera()
      setCameraError('')
      setCameraStatusStable('requesting')

      try {
        const stream = await navigator.mediaDevices.getUserMedia(buildCameraConstraints(selectedCameraId))

        if (cancelled) {
          stopMediaStream(stream)
          return
        }

        const video = cameraVideoRef.current

        if (!video) {
          throw new Error('Camera video element is unavailable.')
        }

        cameraStreamRef.current = stream
        video.srcObject = stream
        await video.play()
        await refreshCameraDevices()

        const activeDeviceId = stream.getVideoTracks()[0]?.getSettings().deviceId

        if (activeDeviceId) {
          setSelectedCameraId((current) => current || activeDeviceId)
        }

        setCameraStatusStable('loading-detector')
        const detector = await getFaceDetector()

        if (cancelled) {
          return
        }

        cameraMotionRef.current = { x: 0, y: 0 }
        setCameraStatusStable('searching')
        let lastDetectionAt = 0
        let lastDebugFaceAt = 0

        const trackFace = (timestamp: number) => {
          if (cancelled) {
            return
          }

          const detectionInterval = cameraStatusRef.current === 'tracking'
            ? CAMERA_TRACK_INTERVAL_MS
            : CAMERA_SEARCH_INTERVAL_MS

          if (timestamp - lastDetectionAt >= detectionInterval) {
            lastDetectionAt = timestamp
            const faceMotion = detectFaceMotion(detector, video)

            if (faceMotion) {
              const nextMotion = { x: faceMotion.x, y: faceMotion.y }

              cameraMotionRef.current = nextMotion

              if (viewControlMode === 'camera') {
                setMotion(nextMotion)
              }
            }

            if (debugEnabled && timestamp - lastDebugFaceAt >= DEBUG_FACE_INTERVAL_MS) {
              lastDebugFaceAt = timestamp
              setDebugFace(faceMotion
                  ? {
                      box: faceMotion.box,
                      keypoints: faceMotion.keypoints,
                      source: faceMotion.source,
                      confidence: faceMotion.confidence,
                      videoWidth: faceMotion.videoWidth,
                      videoHeight: faceMotion.videoHeight,
                    }
                : null)
            }

            setCameraStatusStable(faceMotion ? 'tracking' : 'searching')
          }

          cameraFrameRef.current = window.requestAnimationFrame(trackFace)
        }

        cameraFrameRef.current = window.requestAnimationFrame(trackFace)
      } catch (caught) {
        if (cancelled) {
          return
        }

        stopCamera()
        setCameraError(caught instanceof Error ? caught.message : 'Camera tracking failed.')
        setCameraStatusStable(isCameraPermissionError(caught) ? 'blocked' : 'error')
      }
    }

    void startCameraTracking()

    return () => {
      cancelled = true
      stopCamera()
      setDebugFace(null)
    }
  }, [
    debugEnabled,
    hasCameraSupport,
    photo,
    refreshCameraDevices,
    selectedCameraId,
    setCameraStatusStable,
    stopCamera,
    viewControlMode,
  ])

  const setImageFile = async (file: File | null) => {
    if (!file || !file.type.startsWith('image/')) {
      return
    }

    if (browserSupportNotice) {
      setError(browserSupportNotice)
      return
    }

    const job = jobRef.current + 1
    jobRef.current = job
    revokeGeneratedUrls()
    setPhoto(null)
    setError('')
    setImageName(file.name)
    setMotion({ x: 0, y: 0 })
    setDownloadElapsedMs(0)
    setProgress({
      stage: 'loading-model',
      label: resourceStatus?.allCached ? 'Loading Depth Anything V2 Large' : 'Downloading model resources',
      loaded: resourceStatus?.cachedBytes,
      total: resourceStatus?.totalBytes,
    })

    try {
      const generatedPhoto = await processPhoto(file, (nextProgress) => {
        if (jobRef.current === job) {
          setProgress(nextProgress)
        }
      })

      if (jobRef.current !== job) {
        URL.revokeObjectURL(generatedPhoto.sourceUrl)

        for (const layer of generatedPhoto.layers) {
          URL.revokeObjectURL(layer.url)
        }

        return
      }

      urlsRef.current = [generatedPhoto.sourceUrl, ...generatedPhoto.layers.map((layer) => layer.url)]
      setPhoto(generatedPhoto)
      setProgress(null)
      setDownloadElapsedMs(0)
    } catch (caught) {
      if (jobRef.current !== job) {
        return
      }

      setProgress(null)
      setDownloadElapsedMs(0)
      setError(getProcessingErrorMessage(caught))
      void refreshResourceStatus()
    }
  }

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    void setImageFile(event.target.files?.[0] ?? null)
    event.target.value = ''
  }

  const handleUploadDragEnter = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()

    if (canProcessPhoto && !progress && !resourceProgress) {
      setDragActive(true)
    }
  }

  const handleUploadDragOver = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()

    if (canProcessPhoto && !progress && !resourceProgress) {
      event.dataTransfer.dropEffect = 'copy'
      setDragActive(true)
    }
  }

  const handleUploadDragLeave = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()
    const nextTarget = event.relatedTarget

    if (!nextTarget || !event.currentTarget.contains(nextTarget as Node)) {
      setDragActive(false)
    }
  }

  const handleUploadDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()
    setDragActive(false)

    if (!canProcessPhoto || progress || resourceProgress) {
      return
    }

    const file = findImageFile(event.dataTransfer.files)

    if (!file) {
      setError('Please drop an image file.')
      return
    }

    void setImageFile(file)
  }

  const handleResourceDownload = async () => {
    if (!canProcessPhoto || progress || resourceProgress || resourceStatus?.allCached) {
      return
    }

    setResourceError('')
    setDownloadElapsedMs(0)
    setResourceProgress({
      label: 'Preparing depth model download',
      runtime: resourceRuntime,
      loaded: resourceStatus?.cachedBytes,
      total: resourceStatus?.totalBytes,
    })

    try {
      const runtime = await preloadPhotoResources((nextProgress) => {
        setResourceProgress(nextProgress)
      })

      setResourceRuntime(runtime)
      setResourceProgress(null)
      setDownloadElapsedMs(0)
      await refreshResourceStatus(runtime)
    } catch (caught) {
      setResourceProgress(null)
      setDownloadElapsedMs(0)
      setResourceError(getProcessingErrorMessage(caught))
    }
  }

  const handleTemplateClick = async (template: TemplateImage) => {
    setError('')

    try {
      const response = await fetch(template.src)

      if (!response.ok) {
        throw new Error(`Could not load ${template.fileName}.`)
      }

      const blob = await response.blob()
      const file = new File([blob], template.fileName, { type: blob.type || 'image/jpeg' })
      await setImageFile(file)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not load template image.')
    }
  }

  const handleViewControlModeChange = (mode: ViewControlMode) => {
    setViewControlMode(mode)
    setMotion({ x: 0, y: 0 })

    if (mode === 'camera') {
      if (!hasCameraSupport) {
        setCameraError('Camera API is unavailable in this browser.')
        setCameraStatusStable('unsupported')
      }
    } else {
      setCameraError('')
      setCameraStatusStable('idle')
    }
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLElement>) => {
    if (viewControlMode !== 'manual' || !photo) {
      return
    }

    const rect = event.currentTarget.getBoundingClientRect()
    const x = ((event.clientX - rect.left) / rect.width) * 2 - 1
    const y = ((event.clientY - rect.top) / rect.height) * 2 - 1

    setMotion({
      x: clamp(x, -1, 1),
      y: clamp(y, -1, 1),
    })
  }

  const sceneStyle = photo
    ? ({
        '--photo-ratio': `${photo.width} / ${photo.height}`,
        '--photo-ratio-number': photo.width / photo.height,
      } as CSSProperties)
    : undefined
  const debugCameraStyle = debugFace
    ? ({
        '--debug-camera-ratio': `${debugFace.videoWidth} / ${debugFace.videoHeight}`,
      } as CSSProperties)
    : undefined

  const diagnostics = photo?.diagnostics
  const cameraStatusText = buildCameraStatusText(cameraStatus, cameraError)
  const debugCameraStatus = hasCameraSupport ? cameraStatus : 'unsupported'
  const debugCameraStatusText = hasCameraSupport ? cameraStatusText : 'Camera unavailable'
  const debugCameraMetaText = !hasCameraSupport
    ? 'This browser does not expose getUserMedia.'
    : debugFace
      ? `${debugFace.videoWidth}x${debugFace.videoHeight} · ${debugFace.source} · x ${debugFace.box.x.toFixed(2)} · y ${debugFace.box.y.toFixed(2)} · kp ${debugFace.keypoints.length}`
      : 'Waiting for MediaPipe detection output'
  const noticeText = error || browserSupportNotice
  const activeDownloadProgress = resourceProgress ?? getUploadDownloadProgress(progress, resourceStatus)
  const uploadBusy = Boolean(progress || resourceProgress)
  const resourceButtonDisabled = !canProcessPhoto || uploadBusy || Boolean(resourceStatus?.allCached)
  const resourceSummaryText = buildResourceSummaryText(resourceStatus, resourceChecking, canProcessPhoto)
  const resourceDetailText = activeDownloadProgress
    ? buildResourceProgressText(activeDownloadProgress, downloadElapsedMs)
    : buildResourceDetailText(resourceStatus)
  const resourceButtonText = resourceStatus?.allCached ? 'Cached' : uploadBusy ? 'Downloading' : 'Download'
  const appClassName = [
    'app',
    photo ? 'appActive' : '',
    photo && debugEnabled ? 'appDebug' : '',
  ].filter(Boolean).join(' ')

  return (
    <main className={appClassName} onPointerMove={handlePointerMove}>
      {photo ? (
        <>
          <section className={debugEnabled ? 'stage stageDebug' : 'stage'} aria-label="Photo parallax preview">
            {debugEnabled ? (
              <>
                <div className="debugPreviewPane">
                  <div className="scene" style={sceneStyle}>
                    {photo.depth?.data ? <DepthMeshViewer photo={photo} motion={motion} strength={parallaxStrength} /> : null}
                  </div>
                </div>
                <div className="debugCameraPane">
                  <div className="debugPanelHeader">
                    <span>Camera debug</span>
                    <span className={`debugCameraStatus debugCameraStatus-${debugCameraStatus}`}>{debugCameraStatusText}</span>
                  </div>
                  <div className="debugCameraSurface" style={debugCameraStyle}>
                    <video ref={cameraVideoRef} className="cameraVideo cameraVideoDebug" muted playsInline />
                    {debugFace ? (
                      <span
                        className="debugFaceBox"
                        style={{
                          left: `${debugFace.box.x * 100}%`,
                          top: `${debugFace.box.y * 100}%`,
                          width: `${debugFace.box.width * 100}%`,
                          height: `${debugFace.box.height * 100}%`,
                        }}
                      >
                        <span>{Math.round(debugFace.confidence * 100)}%</span>
                      </span>
                    ) : (
                      <span className="debugCameraEmpty">No face box</span>
                    )}
                    {debugFace?.keypoints.map((keypoint, index) => (
                      <span
                        key={`${keypoint.label ?? 'point'}-${index}`}
                        className="debugFacePoint"
                        style={{
                          left: `${keypoint.x * 100}%`,
                          top: `${keypoint.y * 100}%`,
                        }}
                      />
                    ))}
                  </div>
                  <div className="debugCameraMeta">{debugCameraMetaText}</div>
                </div>
              </>
            ) : (
              <div className="scene" style={sceneStyle}>
                {photo.depth?.data ? <DepthMeshViewer photo={photo} motion={motion} strength={parallaxStrength} /> : null}
              </div>
            )}
          </section>

          {debugEnabled ? null : <video ref={cameraVideoRef} className="cameraVideo" muted playsInline />}

          <div className="toolbar">
            <label className={canProcessPhoto ? 'uploadButton' : 'uploadButton uploadButtonDisabled'} aria-disabled={!canProcessPhoto}>
              <input type="file" accept="image/*" disabled={!canProcessPhoto || uploadBusy} onChange={handleFileChange} />
              <span>{imageName || 'Upload image'}</span>
            </label>

            <div className="controlMode" aria-label="View control">
              {(['manual', 'camera'] satisfies ViewControlMode[]).map((mode) => (
                <button
                  key={mode}
                  className={mode === viewControlMode ? 'modeButton modeButtonActive' : 'modeButton'}
                  type="button"
                  onClick={() => handleViewControlModeChange(mode)}
                >
                  {CONTROL_MODE_LABELS[mode]}
                </button>
              ))}
            </div>

            {viewControlMode === 'camera' ? (
              <>
                <label className="cameraSelectControl">
                  <span>Camera</span>
                  <select
                    value={selectedCameraId}
                    disabled={cameraDevices.length === 0 || cameraStatus === 'requesting'}
                    onChange={(event) => setSelectedCameraId(event.currentTarget.value)}
                  >
                    {cameraDevices.length === 0 ? (
                      <option value="">Default camera</option>
                    ) : null}
                    {cameraDevices.map((device) => (
                      <option key={device.id} value={device.id}>
                        {device.label}
                      </option>
                    ))}
                  </select>
                </label>
                <span className={`cameraStatus cameraStatus-${cameraStatus}`}>{cameraStatusText}</span>
              </>
            ) : null}

            <label className="strengthControl">
              <span>Depth</span>
              <input
                type="range"
                min="0.15"
                max="4"
                step="0.01"
                value={parallaxStrength}
                onChange={(event) => setParallaxStrength(Number(event.currentTarget.value))}
              />
            </label>

          </div>

          {diagnostics ? (
            <div className="methodBadge">
              <span>{shortModelName(diagnostics.modelId)}</span>
              <span>{diagnostics.runtime.toUpperCase()}</span>
              <span>{diagnostics.fallbackUsed ? 'WASM fallback' : 'WebGPU path'}</span>
              <span>Three.js depth mesh</span>
            </div>
          ) : null}
        </>
      ) : (
        <section className="uploadOnly" aria-label="Upload image">
          <label
            className={[
              'uploadDropzone',
              dragActive ? 'uploadDropzoneActive' : '',
              canProcessPhoto && !uploadBusy ? '' : 'uploadDropzoneDisabled',
            ].filter(Boolean).join(' ')}
            aria-disabled={!canProcessPhoto || uploadBusy}
            onDragEnter={handleUploadDragEnter}
            onDragLeave={handleUploadDragLeave}
            onDragOver={handleUploadDragOver}
            onDrop={handleUploadDrop}
          >
            <input type="file" accept="image/*" disabled={!canProcessPhoto || uploadBusy} onChange={handleFileChange} />
            <span className="uploadDropzoneIcon" aria-hidden="true" />
            <span className="uploadDropzoneCopy">
              <span className="uploadDropzoneTitle">Upload image</span>
              <span className="uploadDropzoneHint">Drop a photo here or click to browse</span>
            </span>
          </label>

          {progress ? (
            activeDownloadProgress ? (
              <DownloadStatus progress={activeDownloadProgress} elapsedMs={downloadElapsedMs} />
            ) : (
              <div className="status" role="status">
                <span>{buildProgressText(progress)}</span>
                {typeof progress.progress === 'number' ? (
                  <span>{Math.round(progress.progress)}%</span>
                ) : null}
              </div>
            )
          ) : null}

          {noticeText ? <p className="error" role="alert">{noticeText}</p> : null}

          {!progress ? (
            <div className="demoGallery" aria-label="Demo images">
              <span className="demoGalleryTitle">Demo images</span>
              <div className="templateStrip">
                {TEMPLATE_IMAGES.map((template) => (
                  <button
                    key={template.id}
                    className="templateButton"
                    type="button"
                    disabled={!canProcessPhoto || uploadBusy}
                    onClick={() => void handleTemplateClick(template)}
                  >
                    <img src={template.src} alt="" />
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          <div className="resourceCaption" aria-live="polite">
            <div className="resourceCaptionMain">
              <span>{resourceSummaryText}</span>
              <button
                className="resourceDownloadButton"
                type="button"
                disabled={resourceButtonDisabled}
                onClick={() => void handleResourceDownload()}
              >
                {resourceButtonText}
              </button>
            </div>
            <div className="resourceCaptionDetail">{resourceDetailText}</div>
            {resourceError ? <div className="resourceCaptionError">{resourceError}</div> : null}
          </div>
        </section>
      )}

      <a
        className="repoLink"
        href={REPO_URL}
        target="_blank"
        rel="noreferrer"
        aria-label="View source on GitHub"
        title="View source on GitHub"
      >
        <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true">
          <path
            fill="currentColor"
            d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
          />
        </svg>
      </a>
    </main>
  )
}

function DownloadStatus({
  progress,
  elapsedMs,
}: {
  progress: ResourceDownloadProgress
  elapsedMs: number
}) {
  const progressValue = typeof progress.progress === 'number'
    ? Math.min(Math.max(progress.progress, 0), 100)
    : getByteProgress(progress)
  const loaded = progress.loaded ?? 0
  const total = progress.total ?? 0
  const hasKnownSize = total > 0

  return (
    <div className="downloadStatus" role="status">
      <div className="downloadStatusHeader">
        <span>Downloading</span>
        <span>{formatEta(progress, elapsedMs)}</span>
      </div>
      <div className="downloadProgressTrack" aria-label="Download progress">
        <span
          className={hasKnownSize ? 'downloadProgressFill' : 'downloadProgressFill downloadProgressFillIndeterminate'}
          style={hasKnownSize ? ({ '--download-progress': `${progressValue}%` } as CSSProperties) : undefined}
        />
      </div>
      <div className="downloadStatusMeta">
        <span>{hasKnownSize ? `${formatBytes(loaded)} / ${formatBytes(total)}` : 'Preparing download size'}</span>
        <span>{progress.file ? compactFileName(progress.file) : progress.runtime?.toUpperCase() ?? 'Model resources'}</span>
      </div>
    </div>
  )
}

function buildProgressText(progress: ProcessProgress): string {
  const runtime = progress.runtime ? ` · ${progress.runtime.toUpperCase()}` : ''
  const fallback = progress.fallbackUsed ? ' · WASM fallback' : ''
  return `${progress.label}${runtime}${fallback}`
}

function shortModelName(modelId: string): string {
  return modelId.replace('onnx-community/', '')
}

function findImageFile(files: FileList): File | null {
  for (const file of files) {
    if (file.type.startsWith('image/')) {
      return file
    }
  }

  return null
}

function getUploadDownloadProgress(
  progress: ProcessProgress | null,
  status: PhotoResourceStatus | null,
): ResourceDownloadProgress | null {
  if (!progress || progress.stage !== 'loading-model' || status?.allCached) {
    return null
  }

  return {
    label: progress.label || 'Downloading model resources',
    file: progress.file,
    progress: progress.progress,
    loaded: progress.loaded ?? status?.cachedBytes,
    total: progress.total ?? status?.totalBytes,
    runtime: progress.runtime ?? status?.runtime,
    fallbackUsed: progress.fallbackUsed,
  }
}

function buildResourceSummaryText(
  status: PhotoResourceStatus | null,
  checking: boolean,
  canProcessPhoto: boolean,
): string {
  if (!canProcessPhoto) {
    return 'Resources unavailable in this browser.'
  }

  if (!status) {
    return checking ? 'Checking depth model resources...' : 'Depth model resources not checked.'
  }

  const cacheText = status.allCached
    ? 'cached'
    : `${status.cachedFiles}/${status.totalFiles} cached`

  return `Resources: ${shortModelName(status.modelId)} · ${status.label} · ${status.totalFiles} files · ${formatBytes(status.totalBytes)} · ${cacheText}`
}

function buildResourceDetailText(status: PhotoResourceStatus | null): string {
  if (!status) {
    return 'Model files are stored in the browser cache after download.'
  }

  const fileNames = status.files.map((file) => compactFileName(file.file)).join(', ')

  return `Cache: ${formatBytes(status.cachedBytes)} / ${formatBytes(status.totalBytes)} · Files: ${fileNames}`
}

function buildResourceProgressText(progress: ResourceDownloadProgress, elapsedMs: number): string {
  const runtime = progress.runtime ? ` · ${progress.runtime.toUpperCase()}` : ''
  const fallback = progress.fallbackUsed ? ' · fallback' : ''
  const size = progress.total ? ` · ${formatBytes(progress.loaded ?? 0)} / ${formatBytes(progress.total)}` : ''
  const eta = ` · ${formatEta(progress, elapsedMs)}`

  return `${progress.label}${runtime}${fallback}${size}${eta}`
}

function compactFileName(file: string): string {
  return file.split('/').at(-1) ?? file
}

function getByteProgress(progress: ResourceDownloadProgress): number {
  if (!progress.total || progress.total <= 0) {
    return 0
  }

  return Math.min(Math.max(((progress.loaded ?? 0) / progress.total) * 100, 0), 100)
}

function formatEta(progress: ResourceDownloadProgress, elapsedMs: number): string {
  const loaded = progress.loaded ?? 0
  const total = progress.total ?? 0

  if (elapsedMs <= 0 || loaded <= 0 || total <= loaded) {
    return total > 0 && total <= loaded ? 'Done' : 'ETA calculating'
  }

  const elapsedSeconds = Math.max(0.25, elapsedMs / 1000)
  const bytesPerSecond = loaded / elapsedSeconds
  const remainingSeconds = bytesPerSecond > 0 ? (total - loaded) / bytesPerSecond : 0

  if (!Number.isFinite(remainingSeconds) || remainingSeconds <= 0) {
    return 'ETA calculating'
  }

  return `ETA ${formatDuration(remainingSeconds)}`
}

function formatDuration(seconds: number): string {
  if (seconds < 60) {
    return `${Math.max(1, Math.round(seconds))}s`
  }

  const minutes = Math.floor(seconds / 60)
  const remainingSeconds = Math.round(seconds % 60)

  if (minutes < 60) {
    return remainingSeconds > 0 ? `${minutes}m ${remainingSeconds}s` : `${minutes}m`
  }

  const hours = Math.floor(minutes / 60)
  const remainingMinutes = minutes % 60

  return remainingMinutes > 0 ? `${hours}h ${remainingMinutes}m` : `${hours}h`
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return 'size unknown'
  }

  const units = ['B', 'KB', 'MB', 'GB']
  let value = bytes
  let unitIndex = 0

  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }

  const digits = value >= 100 || unitIndex === 0 ? 0 : 1

  return `${value.toFixed(digits)} ${units[unitIndex]}`
}

function buildCameraConstraints(deviceId: string): MediaStreamConstraints {
  const video: MediaTrackConstraints = {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 15, max: 24 },
  }

  if (deviceId) {
    video.deviceId = { exact: deviceId }
  } else {
    video.facingMode = 'user'
  }

  return {
    audio: false,
    video,
  }
}

function stopMediaStream(stream: MediaStream) {
  for (const track of stream.getTracks()) {
    track.stop()
  }
}

function isCameraPermissionError(value: unknown): boolean {
  if (!(value instanceof DOMException)) {
    return false
  }

  return value.name === 'NotAllowedError' || value.name === 'SecurityError' || value.name === 'PermissionDeniedError'
}

function buildCameraStatusText(status: CameraStatus, error: string): string {
  switch (status) {
    case 'requesting':
      return 'Requesting camera'
    case 'loading-detector':
      return 'Loading face model'
    case 'searching':
      return 'Find face'
    case 'tracking':
      return 'Face tracking'
    case 'blocked':
      return 'Camera blocked'
    case 'unsupported':
      return 'No camera API'
    case 'error':
      return error || 'Camera error'
    case 'idle':
      return 'Camera off'
  }
}

function getBrowserSupportNotice(): string {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return 'Photo parallax is unavailable in this environment.'
  }

  if (typeof WebAssembly === 'undefined') {
    return 'Photo parallax is not supported because WebAssembly is unavailable.'
  }

  if (typeof window.createImageBitmap !== 'function') {
    return 'Photo parallax is not supported because this browser cannot decode images with createImageBitmap.'
  }

  if (typeof HTMLCanvasElement === 'undefined' || typeof HTMLCanvasElement.prototype.toBlob !== 'function') {
    return 'Photo parallax is not supported because Canvas image export is unavailable.'
  }

  const canvas = document.createElement('canvas')
  const hasWebGl = Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'))

  if (!hasWebGl) {
    return 'Photo parallax is not supported because WebGL is unavailable. Try a current Chrome, Edge, or Safari with hardware acceleration enabled.'
  }

  return ''
}

function isDebugEnabled(): boolean {
  if (typeof window === 'undefined') {
    return false
  }

  return new URLSearchParams(window.location.search).get('debug') === 'true'
}

function getProcessingErrorMessage(value: unknown): string {
  const message = value instanceof Error ? value.message : ''

  if (/unsupported|not supported|webgpu|wasm|webassembly|webgl|backend|device/i.test(message)) {
    return 'Photo parallax is not supported on this browser or device. Try a current Chrome, Edge, or Safari with hardware acceleration enabled.'
  }

  return message || 'Processing failed.'
}

export default App
