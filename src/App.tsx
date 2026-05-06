import { type CSSProperties, type ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { DepthMeshViewer } from './DepthMeshViewer'
import { detectFaceMotion, getFaceDetector } from './lib/faceTracker'
import { type GeneratedPhoto, type ProcessProgress, type RenderMode, processPhoto } from './lib/processPhoto'
import './App.css'

type MotionVector = {
  x: number
  y: number
}

type PermissionRequester = {
  requestPermission?: () => Promise<PermissionState>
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
const CONTROL_MODE_LABELS: Record<ViewControlMode, string> = {
  manual: 'Manual',
  camera: 'Camera',
}
const MODE_LABELS: Record<RenderMode, string> = {
  auto: 'LDI fallback',
  mesh: 'Mesh',
}
const RENDER_MODES: RenderMode[] = ['mesh', 'auto']
const TEMPLATE_IMAGES: TemplateImage[] = [
  {
    id: 'royal-cat',
    label: 'Royal cat',
    src: '/templates/royal-cat.jpg',
    fileName: 'royal-cat.jpg',
  },
  {
    id: 'royal-rabbit',
    label: 'Royal rabbit',
    src: '/templates/royal-rabbit.jpg',
    fileName: 'royal-rabbit.jpg',
  },
  {
    id: 'royal-dog',
    label: 'Royal dog',
    src: '/templates/royal-dog.jpg',
    fileName: 'royal-dog.jpg',
  },
]

function App() {
  const [photo, setPhoto] = useState<GeneratedPhoto | null>(null)
  const [imageName, setImageName] = useState('')
  const [motion, setMotion] = useState<MotionVector>({ x: 0, y: 0 })
  const [progress, setProgress] = useState<ProcessProgress | null>(null)
  const [error, setError] = useState('')
  const [gyroEnabled, setGyroEnabled] = useState(false)
  const [gyroDenied, setGyroDenied] = useState(false)
  const [parallaxStrength, setParallaxStrength] = useState(1.55)
  const [renderMode, setRenderMode] = useState<RenderMode>('mesh')
  const [viewControlMode, setViewControlMode] = useState<ViewControlMode>('manual')
  const [cameraDevices, setCameraDevices] = useState<CameraDeviceChoice[]>([])
  const [selectedCameraId, setSelectedCameraId] = useState('')
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('idle')
  const [cameraError, setCameraError] = useState('')
  const urlsRef = useRef<string[]>([])
  const jobRef = useRef(0)
  const sourceFileRef = useRef<File | null>(null)
  const cameraVideoRef = useRef<HTMLVideoElement | null>(null)
  const cameraStreamRef = useRef<MediaStream | null>(null)
  const cameraFrameRef = useRef<number | null>(null)
  const cameraMotionRef = useRef<MotionVector>({ x: 0, y: 0 })
  const cameraStatusRef = useRef<CameraStatus>('idle')

  const canAskForGyro = useMemo(() => {
    if (typeof window === 'undefined') {
      return false
    }

    return 'DeviceOrientationEvent' in window
  }, [])

  const hasCameraSupport = useMemo(() => {
    if (typeof navigator === 'undefined') {
      return false
    }

    return Boolean(navigator.mediaDevices?.getUserMedia)
  }, [])

  const revokeGeneratedUrls = useCallback(() => {
    for (const url of urlsRef.current) {
      URL.revokeObjectURL(url)
    }

    urlsRef.current = []
  }, [])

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
  }, [])

  const setCameraStatusStable = useCallback((status: CameraStatus) => {
    if (cameraStatusRef.current === status) {
      return
    }

    cameraStatusRef.current = status
    setCameraStatus(status)
  }, [])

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
    if (!gyroEnabled || viewControlMode !== 'manual') {
      return
    }

    const handleOrientation = (event: DeviceOrientationEvent) => {
      const gamma = event.gamma ?? 0
      const beta = event.beta ?? 0

      setMotion({
        x: clamp(gamma / 24, -1, 1),
        y: clamp(beta / 32, -1, 1),
      })
    }

    window.addEventListener('deviceorientation', handleOrientation, true)

    return () => {
      window.removeEventListener('deviceorientation', handleOrientation, true)
    }
  }, [gyroEnabled, viewControlMode])

  useEffect(() => {
    return () => {
      stopCamera()
      revokeGeneratedUrls()
    }
  }, [revokeGeneratedUrls, stopCamera])

  useEffect(() => {
    if (viewControlMode !== 'camera' || !photo) {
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

        const trackFace = () => {
          if (cancelled) {
            return
          }

          const faceMotion = detectFaceMotion(detector, video)
          const target = faceMotion ? { x: faceMotion.x, y: faceMotion.y } : { x: 0, y: 0 }
          const amount = faceMotion ? 0.24 : 0.08
          const nextMotion = interpolateMotion(cameraMotionRef.current, target, amount)

          cameraMotionRef.current = nextMotion
          setMotion(nextMotion)
          setCameraStatusStable(faceMotion ? 'tracking' : 'searching')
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
    }
  }, [
    hasCameraSupport,
    photo,
    refreshCameraDevices,
    selectedCameraId,
    setCameraStatusStable,
    stopCamera,
    viewControlMode,
  ])

  const setImageFile = async (file: File | null, mode: RenderMode = renderMode) => {
    if (!file || !file.type.startsWith('image/')) {
      return
    }

    sourceFileRef.current = file
    const job = jobRef.current + 1
    jobRef.current = job
    revokeGeneratedUrls()
    setPhoto(null)
    setError('')
    setImageName(file.name)
    setMotion({ x: 0, y: 0 })
    setProgress({ stage: 'loading-model', label: 'Loading Depth Anything V2 Large' })

    try {
      const generatedPhoto = await processPhoto(
        file,
        (nextProgress) => {
          if (jobRef.current === job) {
            setProgress(nextProgress)
          }
        },
        { mode },
      )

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
    } catch (caught) {
      if (jobRef.current !== job) {
        return
      }

      setProgress(null)
      setError(caught instanceof Error ? caught.message : 'Processing failed.')
    }
  }

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    void setImageFile(event.target.files?.[0] ?? null, renderMode)
    event.target.value = ''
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
      await setImageFile(file, renderMode)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not load template image.')
    }
  }

  const handleModeChange = (mode: RenderMode) => {
    setRenderMode(mode)

    if (photo?.diagnostics.mode === mode) {
      return
    }

    if (sourceFileRef.current) {
      void setImageFile(sourceFileRef.current, mode)
    }
  }

  const handleViewControlModeChange = (mode: ViewControlMode) => {
    setViewControlMode(mode)
    setMotion({ x: 0, y: 0 })

    if (mode === 'camera') {
      setGyroEnabled(false)
      setGyroDenied(false)

      if (!hasCameraSupport) {
        setCameraError('Camera API is unavailable in this browser.')
        setCameraStatusStable('unsupported')
      }
    } else {
      setCameraError('')
      setCameraStatusStable('idle')
    }
  }

  const requestGyro = async () => {
    try {
      const orientationEvent = window.DeviceOrientationEvent as unknown as PermissionRequester | undefined
      const motionEvent = window.DeviceMotionEvent as unknown as PermissionRequester | undefined

      if (typeof orientationEvent?.requestPermission === 'function') {
        const result = await orientationEvent.requestPermission()

        if (result !== 'granted') {
          setGyroDenied(true)
          return
        }
      }

      if (typeof motionEvent?.requestPermission === 'function') {
        await motionEvent.requestPermission()
      }

      setGyroDenied(false)
      setGyroEnabled(true)
    } catch {
      setGyroDenied(true)
    }
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLElement>) => {
    if (viewControlMode !== 'manual' || gyroEnabled || !photo) {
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

  const resetPointerMotion = () => {
    if (viewControlMode === 'manual' && !gyroEnabled) {
      setMotion({ x: 0, y: 0 })
    }
  }

  const sceneStyle = photo
    ? ({
        '--photo-ratio': `${photo.width} / ${photo.height}`,
        '--photo-ratio-number': photo.width / photo.height,
      } as CSSProperties)
    : undefined

  const diagnostics = photo?.diagnostics
  const statusText = progress ? buildProgressText(progress) : null
  const cameraStatusText = buildCameraStatusText(cameraStatus, cameraError)

  return (
    <main className={photo ? 'app appActive' : 'app'} onPointerMove={handlePointerMove} onPointerLeave={resetPointerMotion}>
      {photo ? (
        <>
          <section className="stage" aria-label="Photo parallax preview">
            <div className="scene" style={sceneStyle}>
              {photo.depth?.data ? <DepthMeshViewer photo={photo} motion={motion} strength={parallaxStrength} /> : null}
            </div>
          </section>

          <video ref={cameraVideoRef} className="cameraVideo" muted playsInline />

          <div className="toolbar">
            <label className="uploadButton">
              <input type="file" accept="image/*" onChange={handleFileChange} />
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
            ) : canAskForGyro ? (
              <button className="gyroButton" type="button" onClick={requestGyro}>
                {gyroEnabled ? 'Gyro on' : gyroDenied ? 'Gyro blocked' : 'Gyro'}
              </button>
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

            <div className="modeControl" aria-label="Render mode">
              {RENDER_MODES.map((mode) => (
                <button
                  key={mode}
                  className={mode === (photo?.diagnostics.mode ?? renderMode) ? 'modeButton modeButtonActive' : 'modeButton'}
                  type="button"
                  onClick={() => handleModeChange(mode)}
                >
                  {MODE_LABELS[mode]}
                </button>
              ))}
            </div>
          </div>

          {diagnostics ? (
            <div className="methodBadge">
              <span>{shortModelName(diagnostics.modelId)}</span>
              <span>{MODE_LABELS[diagnostics.mode]}</span>
              <span>{diagnostics.runtime.toUpperCase()}</span>
              <span>{diagnostics.fallbackUsed ? 'WebGPU fallback' : 'WebGPU path'}</span>
              <span>Three.js depth mesh</span>
              <span>{diagnostics.inpainting}</span>
            </div>
          ) : null}
        </>
      ) : (
        <section className="uploadOnly" aria-label="Upload image">
          <label className="uploadDropzone">
            <input type="file" accept="image/*" onChange={handleFileChange} />
            <span>Upload image</span>
          </label>

          {progress ? (
            <div className="status" role="status">
              <span>{statusText}</span>
              {typeof progress.progress === 'number' ? (
                <span>{Math.round(progress.progress)}%</span>
              ) : null}
            </div>
          ) : null}

          {error ? <p className="error">{error}</p> : null}

          {!progress ? (
            <div className="templateStrip" aria-label="Template images">
              {TEMPLATE_IMAGES.map((template) => (
                <button
                  key={template.id}
                  className="templateButton"
                  type="button"
                  aria-label={template.label}
                  onClick={() => void handleTemplateClick(template)}
                >
                  <img src={template.src} alt="" />
                </button>
              ))}
            </div>
          ) : null}
        </section>
      )}
    </main>
  )
}

function buildProgressText(progress: ProcessProgress): string {
  const runtime = progress.runtime ? ` · ${progress.runtime.toUpperCase()}` : ''
  const fallback = progress.fallbackUsed ? ' · WebGPU fallback' : ''
  return `${progress.label}${runtime}${fallback}`
}

function shortModelName(modelId: string): string {
  return modelId.replace('onnx-community/', '')
}

function buildCameraConstraints(deviceId: string): MediaStreamConstraints {
  const video: MediaTrackConstraints = {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 24, max: 30 },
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

function interpolateMotion(current: MotionVector, target: MotionVector, amount: number): MotionVector {
  return {
    x: current.x + (target.x - current.x) * amount,
    y: current.y + (target.y - current.y) * amount,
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

export default App
