import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import type { GeneratedLayer, GeneratedPhoto } from './lib/processPhoto'

type MotionVector = {
  x: number
  y: number
}

type DepthMeshViewerProps = {
  photo: GeneratedPhoto
  motion: MotionVector
  strength: number
}

type MeshSpec = {
  layer: GeneratedLayer
  textureUrl: string
  geometry: THREE.BufferGeometry
}

const GRID_COLUMNS = 224
const MAX_DEPTH = 0.54
const CAMERA_Z = 2.04

export function DepthMeshViewer({ photo, motion, strength }: DepthMeshViewerProps) {
  const hostRef = useRef<HTMLDivElement | null>(null)
  const motionRef = useRef(motion)
  const renderedMotionRef = useRef(motion)
  const strengthRef = useRef(strength)
  const frameRef = useRef<number | null>(null)
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null)

  const meshSpecs = useMemo<MeshSpec[]>(() => {
    return photo.layers.map((layer) => ({
      layer,
      textureUrl: layer.url,
      geometry: createLayerGeometry(photo, strength),
    }))
  }, [photo, strength])

  useEffect(() => {
    motionRef.current = motion
  }, [motion])

  useEffect(() => {
    strengthRef.current = strength
  }, [strength])

  useEffect(() => {
    const host = hostRef.current

    if (!host) {
      return
    }

    const renderer = new THREE.WebGLRenderer({
      alpha: false,
      antialias: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    })
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20)
    const textureLoader = new THREE.TextureLoader()
    const textures: THREE.Texture[] = []
    const materials: THREE.MeshBasicMaterial[] = []
    const meshes: THREE.Mesh[] = []
    const overscan = 1.06

    renderer.setClearColor(0x050607, 1)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.NoToneMapping
    rendererRef.current = renderer
    host.appendChild(renderer.domElement)

    for (let index = 0; index < meshSpecs.length; index += 1) {
      const spec = meshSpecs[index]
      const texture = textureLoader.load(spec.textureUrl)
      texture.colorSpace = THREE.SRGBColorSpace
      texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy())
      texture.minFilter = THREE.LinearMipmapLinearFilter
      texture.magFilter = THREE.LinearFilter
      const material = new THREE.MeshBasicMaterial({
        map: texture,
        side: THREE.FrontSide,
        transparent: false,
        alphaTest: 0,
        opacity: spec.layer.opacity,
        depthTest: true,
        depthWrite: true,
      })
      const mesh = new THREE.Mesh(spec.geometry, material)

      mesh.renderOrder = index
      textures.push(texture)
      materials.push(material)
      meshes.push(mesh)
      scene.add(mesh)
    }

    const resize = () => {
      const width = Math.max(1, host.clientWidth)
      const height = Math.max(1, host.clientHeight)

      renderer.setSize(width, height, false)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
    }

    const resizeObserver = new ResizeObserver(resize)
    resizeObserver.observe(host)
    resize()

    const render = () => {
      const currentMotion = interpolateMotion(
        renderedMotionRef.current,
        motionRef.current,
        getMotionInterpolationAmount(renderedMotionRef.current, motionRef.current),
      )
      const currentStrength = strengthRef.current
      const aspect = photo.width / photo.height
      const motionScale = 0.48 + currentStrength * 0.46

      renderedMotionRef.current = currentMotion
      camera.position.set(currentMotion.x * 0.34 * motionScale, currentMotion.y * -0.25 * motionScale, CAMERA_Z)
      camera.rotation.set(currentMotion.y * -0.052 * motionScale, currentMotion.x * 0.066 * motionScale, 0)
      camera.lookAt(currentMotion.x * -0.07 * motionScale, currentMotion.y * 0.06 * motionScale, 0)

      for (const mesh of meshes) {
        mesh.rotation.x = currentMotion.y * -0.024 * motionScale
        mesh.rotation.y = currentMotion.x * 0.038 * motionScale
        mesh.scale.set(aspect * overscan, overscan, 1)
      }

      renderer.render(scene, camera)
      frameRef.current = window.requestAnimationFrame(render)
    }

    frameRef.current = window.requestAnimationFrame(render)

    return () => {
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current)
      }

      resizeObserver.disconnect()
      renderer.dispose()
      for (const material of materials) {
        material.dispose()
      }
      for (const texture of textures) {
        texture.dispose()
      }
      for (const spec of meshSpecs) {
        spec.geometry.dispose()
      }
      host.removeChild(renderer.domElement)
      rendererRef.current = null
    }
  }, [meshSpecs, photo])

  return <div className="meshViewer" ref={hostRef} aria-hidden="true" />
}

function createLayerGeometry(photo: GeneratedPhoto, strength: number): THREE.BufferGeometry {
  const aspect = photo.width / photo.height
  const columns = GRID_COLUMNS
  const rows = Math.max(32, Math.round(columns / aspect))
  const vertexCount = (columns + 1) * (rows + 1)
  const positions = new Float32Array(vertexCount * 3)
  const uvs = new Float32Array(vertexCount * 2)
  const indices = new Uint32Array(columns * rows * 6)
  const safeStrength = Number.isFinite(strength) ? strength : 1
  let vertex = 0
  let uv = 0

  for (let y = 0; y <= rows; y += 1) {
    const v = y / rows

    for (let x = 0; x <= columns; x += 1) {
      const u = x / columns
      const edgeFade = calculateEdgeFade(u, v)
      const z = shapeDepth(sampleDepth(photo.depth.data, photo.depth.width, photo.depth.height, u, v)) * MAX_DEPTH * safeStrength * edgeFade

      positions[vertex] = u - 0.5
      positions[vertex + 1] = 0.5 - v
      positions[vertex + 2] = z
      uvs[uv] = u
      uvs[uv + 1] = 1 - v
      vertex += 3
      uv += 2
    }
  }

  let cursor = 0

  for (let y = 0; y < rows; y += 1) {
    for (let x = 0; x < columns; x += 1) {
      const topLeft = y * (columns + 1) + x
      const topRight = topLeft + 1
      const bottomLeft = topLeft + columns + 1
      const bottomRight = bottomLeft + 1

      indices[cursor] = topLeft
      indices[cursor + 1] = bottomLeft
      indices[cursor + 2] = topRight
      indices[cursor + 3] = topRight
      indices[cursor + 4] = bottomLeft
      indices[cursor + 5] = bottomRight
      cursor += 6
    }
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2))
  geometry.setIndex(new THREE.BufferAttribute(indices, 1))
  geometry.computeVertexNormals()

  return geometry
}

function calculateEdgeFade(u: number, v: number): number {
  const xFade = Math.min(smoothstep(0, 0.085, u), smoothstep(0, 0.085, 1 - u))
  const yFade = Math.min(smoothstep(0, 0.085, v), smoothstep(0, 0.085, 1 - v))

  return xFade * yFade
}

function sampleDepth(depth: Float32Array, width: number, height: number, u: number, v: number): number {
  if (width <= 0 || height <= 0 || depth.length === 0) {
    return 0
  }

  const x = Math.min(width - 1, Math.max(0, u * (width - 1)))
  const y = Math.min(height - 1, Math.max(0, v * (height - 1)))
  const x0 = Math.floor(x)
  const y0 = Math.floor(y)
  const x1 = Math.min(width - 1, x0 + 1)
  const y1 = Math.min(height - 1, y0 + 1)
  const tx = x - x0
  const ty = y - y0
  const top = lerp(safeDepth(depth[y0 * width + x0]), safeDepth(depth[y0 * width + x1]), tx)
  const bottom = lerp(safeDepth(depth[y1 * width + x0]), safeDepth(depth[y1 * width + x1]), tx)

  return lerp(top, bottom, ty)
}

function shapeDepth(depth: number): number {
  if (!Number.isFinite(depth)) {
    return 0
  }

  const foreground = smoothstep(0.08, 0.98, depth)
  const compressed = Math.pow(foreground, 1.08)

  return Math.min(Math.max(compressed, 0), 1)
}

function safeDepth(depth: number | undefined): number {
  return typeof depth === 'number' && Number.isFinite(depth) ? depth : 0
}

function smoothstep(edge0: number, edge1: number, value: number): number {
  const x = Math.min(Math.max((value - edge0) / (edge1 - edge0), 0), 1)

  return x * x * (3 - 2 * x)
}

function lerp(start: number, end: number, amount: number): number {
  return start + (end - start) * amount
}

function interpolateMotion(current: MotionVector, target: MotionVector, amount: number): MotionVector {
  return {
    x: lerp(current.x, target.x, amount),
    y: lerp(current.y, target.y, amount),
  }
}

function getMotionInterpolationAmount(current: MotionVector, target: MotionVector): number {
  const distance = Math.hypot(target.x - current.x, target.y - current.y)

  return Math.min(0.42, Math.max(0.22, 0.2 + distance * 0.38))
}
