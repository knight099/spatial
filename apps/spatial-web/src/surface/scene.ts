// Client-side mirror of the server scene. This file contains no decisions:
// it applies operations the server sent and nothing else.

export interface RectMM {
  x_mm: number
  y_mm: number
  w_mm: number
  h_mm: number
}

export type ElementKind = 'rect' | 'text' | 'image' | 'outline' | 'arrow' | 'ring' | 'group'

export interface SceneElement {
  id: string
  kind: ElementKind
  bounds: RectMM
  z: number
  content?: string | null
  style?: Record<string, string | number | boolean>
  interactive?: boolean
  parent?: string | null
}

export type SceneOp =
  | { op: 'add'; element: SceneElement }
  | { op: 'update'; element: SceneElement }
  | { op: 'remove'; id: string }

export interface SceneMirror {
  version: number
  elements: Record<string, SceneElement>
}

export function emptyMirror(): SceneMirror {
  return { version: 0, elements: {} }
}

export function applyOps(mirror: SceneMirror, ops: SceneOp[], version?: number): SceneMirror {
  const elements = { ...mirror.elements }
  for (const operation of ops) {
    if (operation.op === 'remove') {
      delete elements[operation.id]
    } else {
      elements[operation.element.id] = operation.element
    }
  }
  return { version: version ?? mirror.version, elements }
}

export function orderedElements(mirror: SceneMirror): SceneElement[] {
  // The mirror is keyed by id, so Object.values() is insertion order: an `add` op for a
  // low-z element arriving after the initial snapshot would otherwise render on top.
  // Ties break by id to match the server's canonical (z, id) ordering in
  // core/surface/scene.py, so the incremental and re-snapshot paths cannot diverge.
  return Object.values(mirror.elements).sort(
    (left, right) => left.z - right.z || left.id.localeCompare(right.id),
  )
}
