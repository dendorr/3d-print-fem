// The voxel result on a dense grid: CPU lookups and the two data textures the shaders sample.
export const NONE = -1e30   // "no value here"
export const TEX = 2048     // texture row width, the smallest maximum WebGL2 guarantees

const COLUMN = {safety: 3, stress: 7, normal: 8, shear: 9, interlayer: 10, bond: 11}
const ALIASES = {interlayer: ["interlayer", "interlayer_safety", "interlayer_safety_factor"], bond: ["bond", "bond_factor"]}

export class Field {
  constructor({origin, spacing, cells, columns}) {
    this.origin = origin
    this.spacing = spacing
    this.cells = cells
    this.columns = {...COLUMN}
    // Appended columns are positional unless the server names them.
    if (columns) for (const [key, names] of Object.entries(ALIASES)) {
      const i = columns.findIndex(name => names.includes(name))
      this.columns[key] = i < 0 ? Infinity : i
    }
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    for (const c of cells) for (let d = 0; d < 3; d++) {
      lo[d] = Math.min(lo[d], c[d])
      hi[d] = Math.max(hi[d], c[d]+1)
    }
    this.bounds = [lo, hi]
    this.dims = lo.map((v, d) => hi[d]-v+2)    // one empty cell of padding on each side
    this.size = this.dims[0]*this.dims[1]*this.dims[2]
    this.lookup = new Int32Array(this.size)    // cell number + 1, 0 = empty
    cells.forEach((c, n) => { this.lookup[this.index(c[0], c[1], c[2])] = n+1 })
    this.corner = lo.map((v, d) => origin[d]+(v-1)*spacing[d])
  }

  index(i, j, k) {
    const [lo] = this.bounds
    return i-lo[0]+1 + this.dims[0]*(j-lo[1]+1 + this.dims[1]*(k-lo[2]+1))
  }

  at(i, j, k) {
    const [lo, hi] = this.bounds
    if (i < lo[0] || j < lo[1] || k < lo[2] || i >= hi[0] || j >= hi[1] || k >= hi[2]) return
    return this.cells[this.lookup[this.index(i, j, k)]-1]
  }

  box() {
    return this.bounds.map(b => b.map((v, d) => this.origin[d]+v*this.spacing[d]))
  }

  // Solid cell containing the point, else the closest centre within two cells.
  nearest(point) {
    const home = point.map((x, d) => Math.floor((x-this.origin[d])/this.spacing[d]))
    let best = this.at(...home), distance = Infinity
    if (best) return best
    for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) for (let k = -2; k <= 2; k++) {
      const c = this.at(home[0]+i, home[1]+j, home[2]+k)
      if (!c) continue
      const r = Math.hypot(...point.map((x, d) => x-this.origin[d]-(c[d]+.5)*this.spacing[d]))
      if (r < distance) { distance = r; best = c }
    }
    return best
  }

  value(cell, key) {
    const n = key === "displacement"
      ? (typeof cell[4] === "number" ? Math.hypot(cell[4], cell[5], cell[6]) : NaN)
      : cell[this.columns[key]]
    return typeof n === "number" && Number.isFinite(n) ? n : NaN
  }

  extremes(key) {
    let min = Infinity, max = -Infinity
    for (const c of this.cells) {
      const n = this.value(c, key)
      if (Number.isNaN(n)) continue
      min = Math.min(min, n)
      max = Math.max(max, n)
    }
    return [min, max]
  }

  // Calls fn(emptyIndex, cellNumber) for every empty grid point touching a solid cell.
  shell(fn) {
    const [nx, ny] = this.dims
    const around = []
    for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++)
      if (i || j || k) around.push(i+nx*(j+ny*k))
    this.cells.forEach((c, n) => {
      const home = this.index(c[0], c[1], c[2])
      for (const step of around) if (!this.lookup[home+step]) fn(home+step, n)
    })
  }

  // RGBA: displacement and occupancy (1 solid, 0.5 one-cell halo used only at the surface, 0 empty).
  displacementData() {
    const data = new Float32Array(Math.ceil(this.size/TEX)*TEX*4)
    const count = new Uint8Array(this.size)
    this.cells.forEach(c => {
      const p = 4*this.index(c[0], c[1], c[2])
      data[p] = c[4] || 0; data[p+1] = c[5] || 0; data[p+2] = c[6] || 0; data[p+3] = 1
    })
    this.shell((p, n) => {
      const c = this.cells[n]
      for (let d = 0; d < 3; d++) data[4*p+d] += c[4+d] || 0
      data[4*p+3] = .5
      count[p]++
    })
    for (let p = 0; p < this.size; p++) if (count[p]) for (let d = 0; d < 3; d++) data[4*p+d] /= count[p]
    return data
  }

  valueData(key) {
    const data = new Float32Array(Math.ceil(this.size/TEX)*TEX).fill(NONE)
    const sum = new Float64Array(this.size), count = new Uint8Array(this.size)
    const values = this.cells.map(c => this.value(c, key))
    this.cells.forEach((c, n) => {
      if (!Number.isNaN(values[n])) data[this.index(c[0], c[1], c[2])] = values[n]
    })
    this.shell((p, n) => {
      if (Number.isNaN(values[n])) return
      sum[p] += values[n]
      count[p]++
    })
    for (let p = 0; p < this.size; p++) if (count[p]) data[p] = sum[p]/count[p]
    return data
  }
}
