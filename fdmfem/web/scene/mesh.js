// CPU geometry: the real triangle mesh (normals, crease edges, refinement) and voxel faces.
const CREASE = Math.cos(35*Math.PI/180)

const middle = (a, b) => {
  const m = a.map((v, i) => (v+b[i])/2)
  const n = Math.hypot(m[3], m[4], m[5]) || 1
  m[3] /= n; m[4] /= n; m[5] /= n
  return m
}
const long = (a, b, limit) => (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2 > limit*limit

// Split every edge longer than the limit at its midpoint. The choice depends on the edge alone, so
// two triangles sharing an edge always agree and no crack can open when the part deforms.
function refine(a, b, c, limit, out) {
  const ab = long(a, b, limit), bc = long(b, c, limit), ca = long(c, a, limit)
  const n = ab+bc+ca
  if (!n) { out.push(...a, ...b, ...c); return }
  if (n === 3) {
    const x = middle(a, b), y = middle(b, c), z = middle(c, a)
    refine(a, x, z, limit, out); refine(x, b, y, limit, out)
    refine(z, y, c, limit, out); refine(x, y, z, limit, out)
    return
  }
  if (n === 1) {
    if (bc) return refine(b, c, a, limit, out)
    if (ca) return refine(c, a, b, limit, out)
    const x = middle(a, b)
    refine(a, x, c, limit, out); refine(x, b, c, limit, out)
    return
  }
  // two long edges: rotate until they are ab and bc
  if (!ab) return refine(b, c, a, limit, out)
  if (!bc) return refine(c, a, b, limit, out)
  const x = middle(a, b), y = middle(b, c)
  refine(x, b, y, limit, out)
  refine(a, x, y, limit, out); refine(a, y, c, limit, out)
}

// triangles: Float32Array n*9 in the build frame. cell: FEM cell size in mm, 0 = no refinement.
export function prepare(triangles, cell = 0) {
  const n = Math.floor(triangles.length/9)
  const ids = new Int32Array(3*n), points = [], seen = new Map()
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let c = 0; c < 3*n; c++) {
    const p = [triangles[3*c], triangles[3*c+1], triangles[3*c+2]]
    const key = p.map(v => Math.round(v*1e4)).join()
    let id = seen.get(key)
    if (id === undefined) {
      seen.set(key, id = points.push(p)-1)
      for (let d = 0; d < 3; d++) { lo[d] = Math.min(lo[d], p[d]); hi[d] = Math.max(hi[d], p[d]) }
    }
    ids[c] = id
  }
  const faces = new Float64Array(3*n), angles = new Float32Array(3*n)
  const incident = points.map(() => []), edges = new Map()
  let area = 0
  for (let f = 0; f < n; f++) {
    const [a, b, c] = [0, 1, 2].map(i => points[ids[3*f+i]])
    const u = b.map((v, i) => v-a[i]), v = c.map((w, i) => w-a[i])
    const x = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    const length = Math.hypot(...x)
    if (!(length > 1e-12)) continue
    area += length/2
    for (let d = 0; d < 3; d++) faces[3*f+d] = x[d]/length
    for (let i = 0; i < 3; i++) {
      const p = points[ids[3*f+i]], q = points[ids[3*f+(i+1)%3]], r = points[ids[3*f+(i+2)%3]]
      const s = q.map((w, d) => w-p[d]), t = r.map((w, d) => w-p[d])
      const cos = (s[0]*t[0]+s[1]*t[1]+s[2]*t[2])/(Math.hypot(...s)*Math.hypot(...t))
      angles[3*f+i] = Math.acos(Math.min(1, Math.max(-1, cos)))
      incident[ids[3*f+i]].push(3*f+i)
      const a0 = ids[3*f+i], a1 = ids[3*f+(i+1)%3]
      const key = Math.min(a0, a1)*points.length + Math.max(a0, a1)
      const edge = edges.get(key)
      if (edge) edge.push(f)
      else edges.set(key, [a0, a1, f])
    }
  }
  const limit = cell ? Math.max(1.5*cell, Math.sqrt(area/30000)) : Infinity
  const out = []
  for (let f = 0; f < n; f++) {
    const nx = faces[3*f], ny = faces[3*f+1], nz = faces[3*f+2]
    if (!nx && !ny && !nz) continue
    const corners = [0, 1, 2].map(i => {
      let x = 0, y = 0, z = 0
      for (const other of incident[ids[3*f+i]]) {
        const g = Math.floor(other/3)
        if (faces[3*g]*nx + faces[3*g+1]*ny + faces[3*g+2]*nz < CREASE) continue
        const w = angles[other]
        x += w*faces[3*g]; y += w*faces[3*g+1]; z += w*faces[3*g+2]
      }
      const length = Math.hypot(x, y, z) || 1
      return [...points[ids[3*f+i]], x/length, y/length, z/length]
    })
    refine(...corners, limit, out)
  }
  const count = out.length/6
  const positions = new Float32Array(3*count), normals = new Float32Array(3*count)
  for (let v = 0; v < count; v++) for (let d = 0; d < 3; d++) {
    positions[3*v+d] = out[6*v+d]
    normals[3*v+d] = out[6*v+3+d]
  }
  const lines = []
  for (const [a, b, f, g, more] of edges.values()) {
    const sharp = g === undefined || more !== undefined ||
      faces[3*f]*faces[3*g]+faces[3*f+1]*faces[3*g+1]+faces[3*f+2]*faces[3*g+2] < CREASE
    if (!sharp) continue
    const p = points[a], q = points[b]
    const pieces = Math.max(1, Math.ceil(Math.hypot(...p.map((v, d) => v-q[d]))/limit))
    for (let i = 0; i < pieces; i++) for (const t of [i/pieces, (i+1)/pieces])
      lines.push(...p.map((v, d) => v+(q[d]-v)*t))
  }
  return {positions, normals, lines: new Float32Array(lines), box: n ? [lo, hi] : null, area}
}

// Exposed faces of the cells below the section, with vertices shared so the deformed shape stays closed.
export function voxelFaces(field, stop) {
  const {origin, spacing, bounds: [lo, hi]} = field
  const stride = [1, hi[0]-lo[0]+2, (hi[0]-lo[0]+2)*(hi[1]-lo[1]+2)]
  const nodes = new Map()
  const vertex = point => {
    const id = (point[0]-lo[0])*stride[0] + (point[1]-lo[1])*stride[1] + (point[2]-lo[2])*stride[2]
    let node = nodes.get(id)
    if (!node) {
      const u = [0, 0, 0]
      let n = 0
      for (let i = 0; i < 8; i++) {
        const c = field.at(point[0]-(i&1), point[1]-(i>>1&1), point[2]-(i>>2))
        if (!c) continue
        for (let d = 0; d < 3; d++) u[d] += c[4+d] || 0
        n++
      }
      node = {p: point.map((x, d) => origin[d]+x*spacing[d]), u: u.map(x => x/(n || 1))}
      nodes.set(id, node)
    }
    return node
  }
  const faces = []
  for (const cell of field.cells) {
    if (cell[2] >= stop) continue
    for (let f = 0; f < 6; f++) {
      const d = f >> 1, neighbour = cell.slice(0, 3)
      neighbour[d] += f%2 ? 1 : -1
      if (neighbour[2] < stop && field.at(...neighbour)) continue
      const corner = cell.slice(0, 3)
      corner[d] += f%2
      // Counter-clockwise seen from outside.
      const [s, t] = f%2 ? [(d+1)%3, (d+2)%3] : [(d+2)%3, (d+1)%3]
      const quad = [vertex(corner)]
      corner[s]++; quad.push(vertex(corner))
      corner[t]++; quad.push(vertex(corner))
      corner[s]--; quad.push(vertex(corner))
      faces.push({cell, f, quad})
    }
  }
  const positions = new Float32Array(18*faces.length), moves = new Float32Array(18*faces.length)
  const sides = new Uint8Array(6*faces.length)
  faces.forEach(({f, quad}, i) => {
    [0, 1, 2, 2, 3, 0].forEach((q, v) => {
      positions.set(quad[q].p, 18*i+3*v)
      moves.set(quad[q].u, 18*i+3*v)
      sides[6*i+v] = f
    })
  })
  return {faces, positions, moves, sides}
}
