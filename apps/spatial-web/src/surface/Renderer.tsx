// Draws the mirror. One CSS matrix3d on the root performs the desk-millimetre to
// projector-pixel warp on the GPU; every element below is laid out at one pixel per
// desk millimetre and knows nothing about the projector.
//
// Server style keys are CSS property names in kebab-case ("background",
// "border-radius"): the wire speaks CSS, not React camelCase.
import type { CSSProperties, ReactElement } from 'react'

import { orderedElements } from './scene'
import type { SceneElement, SceneMirror } from './scene'

// CSS pixels per desk millimetre: the browser's layout scale, and the reciprocal of
// `mm_per_css_px` in core/surface/warp.py. The server builds the matrix3d with
// `mm_per_css_px = 1 / CSS_PX_PER_MM`, so these two must be changed together: the warp
// converts CSS pixels back to desk millimetres before applying the homography, and
// this constant is what put the element in CSS pixels in the first place.
const CSS_PX_PER_MM = 1

// Geometry is the server's decision, expressed through these properties. A server
// style must never be able to move an element.
const GEOMETRY_PROPERTIES = new Set(['position', 'left', 'top', 'width', 'height'])

const WARP_MATRIX_LENGTH = 16

interface Props {
  mirror: SceneMirror
  warp: number[] | null
}

interface StyleDiff {
  toRemove: string[]
  toSet: Record<string, string | number | boolean>
}

// Computes which style properties to remove and which to set, given the properties
// currently on the node and the element's authoritative style. Geometry properties are
// skipped in both directions: they are never removed from the node (React controls them)
// and never set from the element (the server must not be able to move an element).
//
// Note: CSS shorthands like "background" expand to longhands on the node (e.g.,
// "background-color", "background-image"), so a still-current shorthand may be removed
// and immediately re-set within one call. This is harmless and ensures stale longhands
// from a previous shorthand value are cleared.
export function computeStyleDiff(
  currentProperties: string[],
  elementStyle: Record<string, string | number | boolean> | undefined,
): StyleDiff {
  const newStyle = elementStyle ?? {}
  const toRemove: string[] = []
  const toSet: Record<string, string | number | boolean> = {}

  for (const property of currentProperties) {
    if (GEOMETRY_PROPERTIES.has(property)) continue
    if (!(property in newStyle)) {
      toRemove.push(property)
    }
  }

  for (const [property, value] of Object.entries(newStyle)) {
    if (GEOMETRY_PROPERTIES.has(property)) continue
    toSet[property] = value
  }

  return { toRemove, toSet }
}

// Returns the CSS transform value for the given warp matrix, or undefined if the warp
// is absent or malformed. A wrong-length matrix returns undefined rather than throwing:
// the desk renders unwarped and visibly askew, but a malformed server frame cannot
// crash the renderer.
export function warpTransform(warp: number[] | null): string | undefined {
  if (warp === null) return undefined
  if (warp.length !== WARP_MATRIX_LENGTH) return undefined
  return `matrix3d(${warp.join(', ')})`
}

function applyServerStyle(node: HTMLDivElement | null, element: SceneElement): void {
  if (node === null) return
  const currentProperties = Array.from({ length: node.style.length }, (_, i) => node.style[i])
  const { toRemove, toSet } = computeStyleDiff(currentProperties, element.style)
  for (const property of toRemove) {
    node.style.removeProperty(property)
  }
  for (const [property, value] of Object.entries(toSet)) {
    node.style.setProperty(property, String(value))
  }
}

function geometry(element: SceneElement): CSSProperties {
  return {
    position: 'absolute',
    left: `${element.bounds.x_mm * CSS_PX_PER_MM}px`,
    top: `${element.bounds.y_mm * CSS_PX_PER_MM}px`,
    width: `${element.bounds.w_mm * CSS_PX_PER_MM}px`,
    height: `${element.bounds.h_mm * CSS_PX_PER_MM}px`,
  }
}

// The dwell arc. `progress` is the server's number and the only thing that decides how
// much of the circle is drawn — the browser holds no timer and counts nothing.
function Ring({
  progress,
  complete,
  size,
}: {
  progress: number
  complete: boolean
  size: number
}): ReactElement {
  const radius = size / 2 - 2
  const circumference = 2 * Math.PI * radius
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
      <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="#2a2a2a" strokeWidth={3} />
      <circle
        data-role="progress"
        cx={size / 2}
        cy={size / 2}
        r={radius}
        fill="none"
        stroke={complete ? '#7fe07f' : '#4aa3ff'}
        strokeWidth={3}
        strokeLinecap="round"
        strokeDasharray={`${circumference * progress} ${circumference}`}
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
      />
    </svg>
  )
}

// The arc is drawn only for a ring the server gave a progress to. The fast loop's
// pointer is also `kind: "ring"` and carries no progress: drawing an empty arc inside it
// would put a zero-length dasharray on the node the ring test looks for.
function ringProgress(element: SceneElement): number | null {
  const value = element.style?.progress
  return typeof value === 'number' ? value : null
}

// Geometry for an `outline` or an `arrow`. `style.points` is an SVG points string in
// element-local desk millimetres, written by core/guidance/render.py: the browser parses
// it and draws it, and decides nothing about it. An absent or empty string draws nothing
// rather than an empty shape, the same way a pointer ring carries no progress.
export function elementPoints(element: SceneElement): string | null {
  const value = element.style?.points
  if (typeof value !== 'string') return null
  return value.trim() === '' ? null : value
}

// A polygon for an outline (closed: a part silhouette is a ring) and a polyline for an
// arrow (open: a leader line has two ends).
//
// Stroke and fill are deliberately absent here. The server already put `stroke`,
// `stroke-width`, `stroke-dasharray` and `fill` on the element's own style, and those are
// inherited CSS properties: they reach this shape from the wrapping div without the
// browser restating them. A second opinion here is exactly what would let the desk and
// the projector disagree about what a part's state looks like.
//
// `viewBox` in millimetres against a pixel width is what carries CSS_PX_PER_MM, so the
// points never need rescaling.
//
// Nothing here sets `overflow`, deliberately. A stroke straddles its path, so half of a
// boundary stroke falls outside the element's own box — and `_span_rect` pads a straight
// leader to a 1 mm box, where all of the stroke does. An `overflow: visible` looks like
// what protects that, but it changes nothing: Chromium paints and hit-tests this ink
// outside the box either way, which the renderer spec asserts 0.8 mm above a part's top
// edge. A line that cannot fail is worse than no line, so it is not here.
function Points({
  points,
  closed,
  widthMM,
  heightMM,
}: {
  points: string
  closed: boolean
  widthMM: number
  heightMM: number
}): ReactElement {
  // No `vector-effect`: a 0.4 mm leader line is 0.4 mm on the desk, so the stroke scales
  // with the warp like everything else the projector draws.
  const shared = { 'data-role': 'points', points }
  return (
    <svg
      width={widthMM * CSS_PX_PER_MM}
      height={heightMM * CSS_PX_PER_MM}
      viewBox={`0 0 ${widthMM} ${heightMM}`}
      style={{ display: 'block' }}
    >
      {closed ? <polygon {...shared} /> : <polyline {...shared} />}
    </svg>
  )
}

function elementChildren(element: SceneElement): ReactElement | string | null {
  if (element.kind === 'outline' || element.kind === 'arrow') {
    const points = elementPoints(element)
    if (points !== null) {
      return (
        <Points
          points={points}
          closed={element.kind === 'outline'}
          widthMM={element.bounds.w_mm}
          heightMM={element.bounds.h_mm}
        />
      )
    }
  }
  const progress = element.kind === 'ring' ? ringProgress(element) : null
  if (progress !== null) {
    return (
      <Ring
        progress={progress}
        complete={element.style?.complete === true}
        size={element.bounds.w_mm * CSS_PX_PER_MM}
      />
    )
  }
  return element.content ?? null
}

export function Renderer({ mirror, warp }: Props): ReactElement {
  const transform = warpTransform(warp)
  const ordered = orderedElements(mirror)
  return (
    <div id="surface-root" style={{ transform }}>
      {ordered.map((element) => (
        <div
          key={element.id}
          data-element-id={element.id}
          data-kind={element.kind}
          ref={(node) => {
            applyServerStyle(node, element)
          }}
          style={geometry(element)}
        >
          {elementChildren(element)}
        </div>
      ))}
    </div>
  )
}
