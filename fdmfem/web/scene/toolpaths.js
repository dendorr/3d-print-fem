// Decode the toolpath payload and describe the cross-section every road is drawn with.

// [u across (fraction of width), v up (fraction of height), normal across, normal up]
// The narrowed top and bottom leave the grooves between layers and between neighbouring roads.
const FULL = [[-.40, 0, -.5, -.87], [-.5, .5, -1, 0], [-.40, 1, -.5, .87],
  [.40, 1, .5, .87], [.5, .5, 1, 0], [.40, 0, .5, -.87]]
// Open tent used while the camera moves or when a road is only a pixel or two wide: a fifth of the
// triangles, still covering its full width from above and its full height from the side.
const LITE = [[-.5, 0, -1, 0], [0, 1, 0, 1], [.5, 0, 1, 0]]

// Instanced mesh of one road: corners [end 0|1, u, v], normals [across, up], triangle indices.
export function bead(lite) {
  const profile = lite ? LITE : FULL, k = profile.length
  const corners = [], normals = [], index = []
  for (const end of [0, 1]) for (const [u, v, a, b] of profile) {
    corners.push(end, u, v)
    normals.push(a, b)
  }
  for (let i = 0; i < (lite ? k-1 : k); i++) {
    const j = (i+1)%k
    index.push(i, i+k, j+k, i, j+k, j)
  }
  if (!lite) for (let i = 1; i < k-1; i++) index.push(0, i, i+1, k, k+i+1, k+i)
  return {corners: new Float32Array(corners), normals: new Float32Array(normals), index: new Uint16Array(index)}
}

function bytes(text) {
  const raw = atob(text), out = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i)
  return out
}

export function decode(payload) {
  const xy = new Float32Array(bytes(payload.xy).buffer)
  const width = bytes(payload.width), feature = bytes(payload.feature)
  const count = payload.count, layers = payload.layers
  if (xy.length !== 4*count || width.length !== count || feature.length !== count)
    throw Error("Inconsistent toolpath data.")
  const layer = new Uint16Array(count)
  layers.forEach((l, i) => layer.fill(i, l.start, l.start+l.count))
  // Same roads with the top layer first: seen from above, hidden fragments are rejected early.
  const reverse = {xy: new Float32Array(4*count), width: new Uint8Array(count),
    feature: new Uint8Array(count), layer: new Uint16Array(count)}
  for (const l of layers) {
    const at = count-l.start-l.count, end = l.start+l.count
    reverse.xy.set(xy.subarray(4*l.start, 4*end), 4*at)
    reverse.width.set(width.subarray(l.start, end), at)
    reverse.feature.set(feature.subarray(l.start, end), at)
    reverse.layer.set(layer.subarray(l.start, end), at)
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < 2*count; i++) for (let d = 0; d < 2; d++) {
    lo[d] = Math.min(lo[d], xy[2*i+d])
    hi[d] = Math.max(hi[d], xy[2*i+d])
  }
  for (const l of layers) {
    lo[2] = Math.min(lo[2], l.z-l.h)
    hi[2] = Math.max(hi[2], l.z)
  }
  const median = list => list.sort((a, b) => a-b)[list.length >> 1] || 0
  return {
    count, layers, features: payload.features,
    forward: {xy, width, feature, layer}, reverse,
    box: count ? [lo, hi] : null,
    height: median(layers.map(l => l.h)) || .2,
    width: median(Array.from(width.subarray(0, 5000)))/100 || .45,
  }
}
