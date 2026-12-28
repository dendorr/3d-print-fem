// Pure helpers (no DOM), so tests/test_viewer.py can run them in Node.
export const FACES = ["X-", "X+", "Y-", "Y+", "Z-", "Z+"]
const SIDES = ["Left", "Right", "Front", "Back", "Bottom", "Top"]
const WAYS = ["Left", "Right", "Front", "Back", "Down", "Up"]
export const G = 9.80665

const unit = v => { const n = Math.hypot(...v) || 1; return v.map(x => x/n) }
const dominant = n => [0, 1, 2].reduce((a, b) => Math.abs(n[b]) > Math.abs(n[a]) ? b : a)
export const faceOf = n => { const d = dominant(n); return FACES[2*d + (n[d] > 0 ? 1 : 0)] }
export const vec = face => { const v = [0, 0, 0]; v["XYZ".indexOf(face[0])] = face[1] === "+" ? 1 : -1; return v }
export const mul = (R, v) => R.map(row => row[0]*v[0] + row[1]*v[1] + row[2]*v[2])
export const tmul = (R, v) => [0, 1, 2].map(i => R[0][i]*v[0] + R[1][i]*v[1] + R[2][i]*v[2])
export const minus = text => String(text).replace(/-/g, "\u2212")

// Same rotation as geometry.rotation_to_z: used until the server has answered with its own.
export function rotationToZ(direction) {
  const b = unit(direction), v = [b[1], -b[0], 0], c = b[2], s2 = v[0]*v[0] + v[1]*v[1]
  if (Math.sqrt(s2) < 1e-12) return c > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
  const k = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], f = (1-c)/s2
  return k.map((row, i) => row.map((x, j) => (i === j ? 1 : 0) + x + f*(k[i][0]*k[0][j] + k[i][1]*k[1][j] + k[i][2]*k[2][j])))
}

// Names follow what is on screen: a CAD face or direction is named after where it points on the plate.
export const faceWord = (face, R) => SIDES[FACES.indexOf(faceOf(mul(R, vec(face))))]
export function dirWord(d, R) {
  const n = unit(mul(R, d))
  return Math.abs(n[dominant(n)]) > .999 ? WAYS[FACES.indexOf(faceOf(n))] : "Custom"
}

export function fmt(x, digits = 3) {
  if (x == null || !Number.isFinite(x)) return "\u2013"
  if (Math.abs(x) >= 1e6) return "> 1 000 000"
  return minus(Number(x.toPrecision(digits)).toLocaleString("en-US", {maximumFractionDigits: 6}).replace(/,/g, "\u202f"))
}

export function duration(seconds) {
  if (seconds == null) return "\u2013"
  if (seconds < 90) return Math.round(seconds) + " s"
  const m = Math.round(seconds/60)
  return m < 60 ? m + " min" : Math.floor(m/60) + " h " + String(m%60).padStart(2, "0") + " min"
}

export const newtons = (amount, unitName) => unitName === "kg" ? amount*G : amount

export function apiLoad(load) {
  if (load.type === "torque") return {type: "torque", face: load.face, moment_nm: load.amount, axis: unit(load.dir)}
  const size = newtons(load.amount, load.unit)
  const force_n = unit(load.dir).map(v => +(v*size).toFixed(6) + 0)
  return load.type === "hole" ? {type: "hole", hole: load.hole, force_n} : {type: "face", face: load.face, force_n}
}

export const apiCase = c => ({
  name: c.name, cycles: c.repeat ? c.cycles : null, R: c.repeat && c.reversed ? -1 : 0, loads: c.loads.map(apiLoad),
})

// The other way round, for a case that comes from the server.
export const uiCase = c => ({
  name: c.name, repeat: !!c.cycles, cycles: c.cycles || 10000, reversed: c.R < 0,
  loads: c.loads.map(({force_n, moment_nm, axis, ...load}) => force_n
    ? {...load, amount: +Math.hypot(...force_n).toFixed(1), unit: "N", dir: unit(force_n)}
    : {...load, amount: moment_nm, unit: "Nm", dir: axis}),
})

export const totalForce = c => c.loads.reduce((s, l) => s + (l.type === "torque" ? 0 : newtons(l.amount || 0, l.unit)), 0)

// Why the analysis cannot start yet, or null.
export function blocked({part, supports, cases, materialOk}) {
  if (!part) return "Open a part first."
  if (!materialOk) return "This filament needs a material data file."
  if (!supports.length) return "Add a support: click a face or a hole."
  if (!cases.some(c => c.loads.length)) return "Add a load: click a face or a hole."
  for (const c of cases) {
    if (!c.loads.length) return `\u201c${c.name}\u201d has no load.`
    if (c.loads.some(l => !(l.amount > 0))) return "Give every load an amount above zero."
    if (c.loads.some(l => !(Math.hypot(...l.dir) > 0))) return "Give every load a direction."
    if (c.repeat && !(c.cycles >= 1)) return "Give the number of repeats."
  }
  return null
}

// breaks: cannot carry the load. marginal: the cautious end of the two-mesh range is below the target.
export function verdict(safety, range, target) {
  if (safety < 1) return "breaks"
  return Math.min(safety, range?.[0] ?? safety) < target ? "marginal" : "holds"
}

// The outer face (CAD name) under a clicked point, or null for inner and slanted surfaces.
// `roads`: the hit came from a printed road, whose top and side normals say little at an edge, so
// the position alone may name the face.
export function faceAt(point, normal, min, max, roads = false) {
  const tolerance = Math.max(.7, .015*Math.max(max[0]-min[0], max[1]-min[1], max[2]-min[2]))
  const near = face => { const d = "XYZ".indexOf(face[0]); return Math.abs(point[d]-(face[1] === "+" ? max[d] : min[d])) <= tolerance }
  const face = faceOf(normal)
  if (Math.abs(unit(normal)[dominant(normal)]) > .9 && near(face)) return face
  return roads ? FACES.find(near) || null : null
}

// Triangles of the mesh lying on an outer face, and their area-weighted centre.
export function faceTriangles(triangles, face, min, max) {
  const d = "XYZ".indexOf(face[0]), plane = face[1] === "+" ? max[d] : min[d]
  const tolerance = Math.max(.02, .001*(max[d]-min[d]))
  const points = [], sum = [0, 0, 0]
  let total = 0
  for (let t = 0; t + 9 <= triangles.length; t += 9) {
    if ([0, 3, 6].some(v => Math.abs(triangles[t+v+d]-plane) > tolerance)) continue
    const p = [0, 1, 2].map(v => [0, 1, 2].map(k => triangles[t+3*v+k]))
    const a = p[1].map((x, k) => x-p[0][k]), b = p[2].map((x, k) => x-p[0][k])
    const area = Math.hypot(a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])/2
    for (let k = 0; k < 3; k++) sum[k] += area*(p[0][k]+p[1][k]+p[2][k])/3
    total += area
    points.push(...p.flat())
  }
  const center = total ? sum.map(v => v/total)
    : [0, 1, 2].map(k => k === d ? plane : (min[k]+max[k])/2)
  return {points, center}
}

export function rotatePoints(R, flat) {
  const out = new Float32Array(flat.length)
  for (let i = 0; i < flat.length; i += 3) out.set(mul(R, [flat[i], flat[i+1], flat[i+2]]), i)
  return out
}

export function decodeFloats(base64) {
  const raw = atob(base64), bytes = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
  return new Float32Array(bytes.buffer)
}

// Layer whose slab holds height z (layers: [{z: top, h}]).
export function layerAt(layers, z) {
  let i = layers.findIndex(l => z <= l.z + 1e-6)
  return i < 0 ? layers.length-1 : i
}

// The server's weakest_layer may count from 0 or 1; the bond values settle it.
export function weakestLayer(thermal) {
  const layers = thermal?.layers || []
  if (!layers.length) return null
  for (const i of [thermal.weakest_layer, thermal.weakest_layer-1])
    if (layers[i] && Math.abs(layers[i].bond - thermal.bond_min) < 2e-3) return i
  return layers.reduce((best, l, i) => i && l.bond < layers[best].bond ? i : best, Math.min(1, layers.length-1))
}

// Slicer settings that a setup can override, with plain names.
export const SETTINGS = {
  wall_loops: "Walls", sparse_infill_density: "Infill", sparse_infill_pattern: "Infill pattern",
  nozzle_temperature: "Nozzle temperature", fan_speed: "Fan, long layers", fan_max_speed: "Fan, short layers",
  layer_height: "Layer height", inner_wall_line_width: "Inner wall width",
}

export function showSetting(key, value) {
  if (value == null) return "\u2013"
  if (key === "sparse_infill_density") return Math.round(value*100) + " %"
  if (key === "nozzle_temperature") return value + " \u00b0C"
  if (key.startsWith("fan")) return value + " %"
  if (key === "layer_height" || key === "inner_wall_line_width") return value + " mm"
  return String(value)
}

export const changedSettings = (base, best) =>
  Object.keys(SETTINGS).filter(k => best[k] !== undefined && best[k] !== base[k])

export const describeOrientation = d => {
  const face = faceOf(d), flat = Math.abs(unit(d)[dominant(d)]) > .999
  return flat ? `CAD ${minus(face)} face up` : "tilted"
}
