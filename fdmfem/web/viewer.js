// Orthographic WebGL2 viewer: real surface, voxel cells and printed roads, with a 2D overlay for marks.
import {FEATURE_COLORS, ROWS, color, hex, kind, sample, setMode} from "./scene/colors.js"
import {buffer, mesh, program, texture, vao} from "./scene/gl.js"
import {Field, NONE, TEX} from "./scene/field.js"
import {prepare, voxelFaces} from "./scene/mesh.js"
import {bead, decode} from "./scene/toolpaths.js"
import * as GLSL from "./scene/shaders.js"

export {color, FEATURE_COLORS}

const names = ["X-", "X+", "Y-", "Y+", "Z-", "Z+"]
const MODES = ["model", "safety", "interlayer", "bond", "displacement", "stress", "normal", "shear"]
const VIEWS = {iso: [.62, .52], front: [0, 0], right: [Math.PI/2, 0], top: [0, Math.PI/2]}
const PLAIN = [166, 189, 212].map(v => v/255)
const NO_CUT = 1e9
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
const add = (a, b, s = 1) => [a[0]+s*b[0], a[1]+s*b[1], a[2]+s*b[2]]
const sub = (a, b) => add(a, b, -1)
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(v => v/n) }
const faceName = n => {
  const d = [0, 1, 2].reduce((a, b) => Math.abs(n[b]) > Math.abs(n[a]) ? b : a)
  return names[2*d + (n[d] > 0 ? 1 : 0)]
}
const dpr = () => Math.min(window.devicePixelRatio || 1, 2)

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas
    this.modeKey = "model"
    this.safetyLimit = 3
    this.extent = [0, 1]
    this.colorKey = "feature"
    this.fraction = 1
    this.scale = 0
    this.holeList = []
    this.items = []
    this.tints = []
    this.versions = {field: 0, surface: 0, roads: 0}
    this.target = [0, 0, 0]
    this.zoom = 1
    this.fitted = [1, 1]
    ;[this.azimuth, this.elevation] = VIEWS.iso
    this.overlay = document.createElement("canvas")
    this.overlay.setAttribute("aria-hidden", "true")
    Object.assign(this.overlay.style, {position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none"})
    canvas.after(this.overlay)
    this.ctx = this.overlay.getContext("2d")
    this.gl = canvas.getContext("webgl2", {antialias: true, stencil: true, powerPreference: "high-performance"})
    if (this.gl) this.setup()
    else this.unsupported()
    this.listen()
    if (window.ResizeObserver) new ResizeObserver(() => this.draw()).observe(canvas)
    else window.addEventListener("resize", () => this.draw())
  }

  // ---- public API ---------------------------------------------------------------------------

  show(field) {
    this.versions.field++
    this.prepared = null
    if (!field) {
      this.field = this.triangles = this.roads = this.bounds = this.framed = this.marker = this.probe = null
      this.layerSel = this.hovered = null
      this.holeList = []
      this.items = []
      this.tints = []
      this.versions.surface++
      this.versions.roads++
      this.mode(this.modeKey)
      return
    }
    this.field = new Field(field)
    this.bounds = this.field.bounds
    this.mode(this.modeKey)
    this.autofit()
  }

  // A stale result is removed without losing the surface and the layers.
  dropField() {
    this.field = this.bounds = this.probe = null
    this.versions.field++
    this.prepared = null
    this.mode(this.modeKey)
  }

  theme(dark) { this.dark = dark; this.draw() }

  surface(triangles) {
    this.triangles = triangles?.length ? triangles : null
    this.prepared = null
    this.versions.surface++
    if (this.triangles) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
      for (let i = 0; i < triangles.length; i++) {
        lo[i%3] = Math.min(lo[i%3], triangles[i])
        hi[i%3] = Math.max(hi[i%3], triangles[i])
      }
      this.surfaceBox = [lo, hi]
    }
    this.autofit()
  }

  toolpaths(payload) {
    this.roads = payload?.count ? decode(payload) : null
    this.layerSel = null
    this.versions.roads++
    this.mode(this.modeKey)
    this.autofit()
  }

  display(name) {
    if (name !== undefined) {
      if (!["surface", "cells", "layers"].includes(name)) throw Error("Unknown display")
      this.wanted = name
      this.draw()
    }
    return this.shown
  }

  // What is actually drawn: the requested display if its data is loaded, else the best available.
  get shown() {
    const has = {surface: !!this.triangles, cells: !!this.field, layers: !!this.roads}
    return has[this.wanted] ? this.wanted : ["surface", "cells", "layers"].find(n => has[n]) || "cells"
  }

  colorBy(key) {
    if (!["field", "feature", "bond"].includes(key)) throw Error("Unknown colouring")
    this.colorKey = key
    this.draw()
  }

  // Layer slider of the "layers" display, 0-based. null hands it back to the section slider.
  layer(index, how = "upto") {
    this.layerSel = index == null ? null : {index, how}
    this.draw()
  }

  mode(key, safetyLimit = Infinity) {
    if (!MODES.includes(key)) throw Error("Unknown display field")
    this.modeKey = key
    if (Number.isFinite(safetyLimit)) this.safetyLimit = safetyLimit
    setMode(key)
    ;[this.extent, this.capped] = this.scaleOf(key)
    this.draw()
  }

  range(key) { return key === undefined || key === this.modeKey ? this.extent : this.scaleOf(key)[0] }

  cut(fraction) {
    this.fraction = clamp(fraction, 0, 1)
    this.layerSel = null
    this.draw()
  }

  deform(scale) { this.scale = scale; this.draw() }
  mesh(enabled) { this.grid = enabled; this.draw() }

  // Supports and loads drawn on the part, in build coordinates:
  // {kind: "fixed"|"table"|"force"|"torque", center, dir}
  conditions(items) {
    this.items = items || []
    this.draw()
  }

  // Translucent faces: [{points: flat xyz triangles, normal, color}]
  patches(list) {
    // the outline (edges used by one triangle only) stands in for a face turned away from the camera
    this.tints = (list || []).map(tint => {
      const edges = new Map()
      for (let t = 0; t + 9 <= tint.points.length; t += 9) for (const [i, j] of [[0, 3], [3, 6], [6, 0]]) {
        const a = [0, 1, 2].map(k => tint.points[t+i+k]), b = [0, 1, 2].map(k => tint.points[t+j+k])
        const key = [a, b].map(p => p.map(x => x.toFixed(3)).join()).sort().join()
        edges.set(key, edges.has(key) ? null : [a, b])
      }
      return {...tint, outline: [...edges.values()].filter(Boolean)}
    })
    this.draw()
  }

  // The picture on screen as a PNG data URL, for the printed report.
  snapshot() {
    cancelAnimationFrame(this.pending)
    this.pending = null
    this.render()
    const out = document.createElement("canvas")
    out.width = this.overlay.width
    out.height = this.overlay.height
    const ctx = out.getContext("2d")
    ctx.fillStyle = "#fff"
    ctx.fillRect(0, 0, out.width, out.height)
    ctx.drawImage(this.canvas, 0, 0, out.width, out.height)
    ctx.drawImage(this.overlay, 0, 0)
    return out.toDataURL("image/png")
  }

  holes(list) {
    this.holeList = list || []
    this.hovered = null
    this.draw()
  }

  focus(point, {zoom = 2.5} = {}) {
    this.marker = point ? [...point] : null
    if (!point) return this.draw()
    this.fly(add(point, this.moveAt(point), this.scale), Math.max(this.zoom, zoom))
  }

  fit() {
    cancelAnimationFrame(this.flight)
    const box = this.box()
    const size = sub(box[1], box[0])
    const {right, down} = this.basis()
    this.target = add(box[0], size, .5)
    this.zoom = 1
    this.fitted = [right, down].map(axis => Math.max(1e-3, dot(size, axis.map(Math.abs))))
    if (this.field || this.triangles || this.roads) this.framed = box
    this.draw()
  }

  view(name) {
    ;[this.azimuth, this.elevation] = VIEWS[name] || VIEWS.iso
    this.fit()
  }

  draw() {
    if (this.pending) return
    this.pending = requestAnimationFrame(() => { this.pending = null; this.render() })
  }

  // ---- state helpers --------------------------------------------------------------------------

  scaleOf(key) {
    const family = kind(key)
    let [min, max] = this.field ? this.field.extremes(key) : [Infinity, -Infinity]
    if (family === "safety") return [[0, this.safetyLimit], max > this.safetyLimit]
    if (family === "bond") {
      for (const l of this.roads?.layers || []) if (l.bond > max) max = l.bond
      return [[.4, 1.2], max > 1.2]
    }
    return [min <= max ? [min, max] : [0, 1], false]
  }

  box() {
    if (this.field?.cells.length) return this.field.box()
    return (this.triangles && this.surfaceBox) || this.roads?.box || [[-1, -1, -1], [1, 1, 1]]
  }

  // Refit only when the part changed, so re-solving keeps the user's view.
  autofit() {
    const box = this.box()
    const size = Math.max(...sub(box[1], box[0]))
    const moved = !this.framed || box.some((b, i) => b.some((v, d) => Math.abs(v-this.framed[i][d]) > .05*size))
    if (moved) this.fit()
    else this.draw()
  }

  moveAt(point) {
    const c = this.scale && this.field?.nearest(point)
    return c ? [c[4] || 0, c[5] || 0, c[6] || 0] : [0, 0, 0]
  }

  stop() {
    const [lo, hi] = this.field.bounds
    return lo[2] + Math.max(1, Math.ceil((hi[2]-lo[2])*this.fraction - 1e-9))
  }

  cutZ() {
    if (this.fraction >= 1) return NO_CUT
    if (this.field) return this.field.origin[2] + this.stop()*this.field.spacing[2]
    const [lo, hi] = this.box()
    return lo[2] + this.fraction*(hi[2]-lo[2])
  }

  layerShown() {
    const {layers} = this.roads
    if (this.layerSel) return {index: clamp(Math.round(this.layerSel.index), 0, layers.length-1), how: this.layerSel.how}
    const z = this.cutZ()
    let index = layers.length-1
    while (index > 0 && layers[index].z-layers[index].h/2 > z) index--
    return {index, how: "upto"}
  }

  // Height above which the part is not drawn right now.
  ceiling() {
    if (this.shown === "layers" && this.roads) return this.roads.layers[this.layerShown().index].z
    return this.field || this.triangles ? this.cutZ() : NO_CUT
  }

  visibleHoles() {
    const top = this.ceiling()+.01
    return this.holeList.filter(h => {
      const z = unit(h.axis)[2]
      return h.center[2] - Math.abs(z)*h.length/2 - h.radius*Math.sqrt(Math.max(0, 1-z*z)) < top
    })
  }

  surfaceData() {
    const cell = this.field ? Math.min(...this.field.spacing) : 0
    if (!this.prepared) {
      this.prepared = prepare(this.triangles, cell)
      this.versions.surface++
    }
    return this.prepared
  }

  // ---- camera ---------------------------------------------------------------------------------

  basis() {
    const ca = Math.cos(this.azimuth), sa = Math.sin(this.azimuth)
    const ce = Math.cos(this.elevation), se = Math.sin(this.elevation)
    return {right: [ca, sa, 0], down: [sa*se, -ca*se, -ce], normal: [sa*ce, -ca*ce, se]}
  }

  frame() {
    const width = this.canvas.clientWidth, height = this.canvas.clientHeight
    const px = Math.min(width/this.fitted[0], height/this.fitted[1])*.73*this.zoom
    const box = this.box()
    let reach = 0
    for (let i = 0; i < 8; i++) reach = Math.max(reach, Math.hypot(...sub([0, 1, 2].map(d => box[i>>d&1][d]), this.target)))
    const size = Math.max(...sub(box[1], box[0]))
    return {...this.basis(), width, height, px, cx: width/2, cy: height/2, depth: reach+size+40}
  }

  project(f, p) {
    const d = sub(p, this.target)
    return [f.cx+f.px*dot(f.right, d), f.cy+f.px*dot(f.down, d)]
  }

  ray(f, x, y) {
    const origin = add(add(add(this.target, f.right, (x-f.cx)/f.px), f.down, (y-f.cy)/f.px), f.normal, f.depth)
    return {origin, dir: f.normal.map(v => -v)}
  }

  matrix(f) {
    const x = 2*f.px/f.width, y = -2*f.px/f.height, z = -1/f.depth
    const rows = [[f.right, x], [f.down, y], [f.normal, z]]
    return new Float32Array([
      ...[0, 1, 2].flatMap(c => [...rows.map(([axis, s]) => axis[c]*s), 0]),
      ...rows.map(([axis, s]) => -dot(axis, this.target)*s), 1,
    ])
  }

  zoomAt(x, y, factor) {
    const f = this.frame()
    const zoom = clamp(this.zoom*factor, .1, 200)
    const s = (1-this.zoom/zoom)/f.px
    this.target = add(add(this.target, f.right, (x-f.cx)*s), f.down, (y-f.cy)*s)
    this.zoom = zoom
  }

  fly(target, zoom) {
    cancelAnimationFrame(this.flight)
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      Object.assign(this, {target, zoom})
      return this.draw()
    }
    const from = this.target, start = this.zoom, began = performance.now()
    const step = now => {
      const t = clamp((now-began)/550, 0, 1)
      const e = t < .5 ? 4*t*t*t : 1-(2-2*t)**3/2
      this.target = add(from, sub(target, from), e)
      this.zoom = start*(zoom/start)**e
      this.render()
      if (t < 1) this.flight = requestAnimationFrame(step)
    }
    this.flight = requestAnimationFrame(step)
  }

  // ---- GPU ------------------------------------------------------------------------------------

  unsupported() {
    const note = document.createElement("div")
    note.setAttribute("role", "alert")
    note.textContent = "The 3D view needs WebGL2. Turn on hardware acceleration or update the browser. Results and numbers still work."
    Object.assign(note.style, {position: "absolute", left: "10%", right: "10%", top: "42%", textAlign: "center", color: "var(--warn-ink)"})
    this.canvas.after(note)
  }

  setup() {
    const gl = this.gl
    this.cache = new Map()
    this.programs = {
      surface: program(gl, GLSL.SURFACE_VS, GLSL.SURFACE_FS),
      edge: program(gl, GLSL.SURFACE_VS, GLSL.EDGE_FS),
      cap: program(gl, GLSL.SURFACE_VS, GLSL.CAP_FS),
      cells: program(gl, GLSL.CELLS_VS, GLSL.CELLS_FS),
      road: program(gl, GLSL.ROAD_VS, GLSL.ROAD_FS),
      plate: program(gl, GLSL.PLATE_VS, GLSL.PLATE_FS),
    }
  }

  // One GPU resource per name, rebuilt when its key changes.
  cached(name, key, make) {
    let entry = this.cache.get(name)
    if (!entry || entry.key !== key) {
      entry?.value.free()
      this.cache.set(name, entry = {key, value: make()})
    }
    return entry.value
  }

  // Bond colouring of roads samples the bond column instead of the field on screen.
  valueKey() {
    return this.shown === "layers" && this.colorKey === "bond" ? "bond" : this.modeKey
  }

  use(p, f, pick) {
    const gl = this.gl, field = this.field, key = this.valueKey()
    const fits = field && Math.ceil(field.size/TEX) <= gl.getParameter(gl.MAX_TEXTURE_SIZE)
    const v = this.versions.field
    const disp = this.cached("disp", fits ? v : "none", () => fits
      ? texture(gl, field.displacementData(), TEX, Math.ceil(field.size/TEX), gl.RGBA32F, gl.RGBA)
      : texture(gl, new Float32Array(4), 1, 1, gl.RGBA32F, gl.RGBA))
    const values = this.cached("values", fits ? `${v}:${key}` : "none", () => fits
      ? texture(gl, field.valueData(key), TEX, Math.ceil(field.size/TEX), gl.R32F, gl.RED)
      : texture(gl, new Float32Array([NONE]), 1, 1, gl.R32F, gl.RED))
    const lut = this.cached("lut", 1, () => {
      const data = new Uint8Array(256*ROWS.length*4)
      ROWS.forEach((row, j) => { for (let i = 0; i < 256; i++) data.set([...sample(row, i/255), 255], 4*(256*j+i)) })
      return texture(gl, data, 256, ROWS.length, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE)
    })
    gl.useProgram(p.p)
    ;[disp, values, lut].forEach((t, unit) => {
      gl.activeTexture(gl.TEXTURE0+unit)
      gl.bindTexture(gl.TEXTURE_2D, t.t)
      gl.uniform1i(p.u(["uDisp", "uVal", "uLut"][unit]), unit)
    })
    gl.activeTexture(gl.TEXTURE0)
    const light = unit(add(add(f.normal.map(n => n*.72), f.right, -.34), f.down, -.60))
    const [min, max] = this.range(key)
    gl.uniformMatrix4fv(p.u("uMVP"), false, this.mvp)
    gl.uniform3fv(p.u("uView"), f.normal)
    gl.uniform3fv(p.u("uLight"), light)
    gl.uniform3iv(p.u("uDims"), fits ? field.dims : [0, 0, 0])
    gl.uniform3fv(p.u("uCorner"), fits ? field.corner : [0, 0, 0])
    gl.uniform3fv(p.u("uStep"), fits ? field.spacing : [1, 1, 1])
    gl.uniform1f(p.u("uScale"), this.scale)
    gl.uniform1f(p.u("uMin"), min)
    gl.uniform1f(p.u("uMax"), max)
    gl.uniform1i(p.u("uRamp"), ROWS.indexOf(kind(key)))
    gl.uniform1i(p.u("uPick"), pick)
  }

  render() {
    const {canvas, overlay, gl} = this
    const f = this.frame()
    if (!f.width || !f.height) return
    // Large prints are limited by rasterisation, so the model is drawn coarser while the camera moves.
    const coarse = this.moving && this.shown === "layers" && this.roads?.count > 120000
    const w = Math.round(f.width*dpr()*(coarse ? .6 : 1)), h = Math.round(f.height*dpr()*(coarse ? .6 : 1))
    for (const [c, k] of [[canvas, coarse ? .6 : 1], [overlay, 1]]) {
      const width = Math.round(f.width*dpr()*k), height = Math.round(f.height*dpr()*k)
      if (c.width !== width || c.height !== height) { c.width = width; c.height = height }
    }
    if (gl && !gl.isContextLost()) {
      gl.viewport(0, 0, w, h)
      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT)
      if (this.field || this.triangles || this.roads) this.scene(f, false)
    }
    if (gl) this.annotate(f)
  }

  scene(f, pick) {
    const gl = this.gl
    this.mvp = this.matrix(f)
    gl.enable(gl.DEPTH_TEST)
    gl.depthFunc(gl.LEQUAL)
    gl.disable(gl.CULL_FACE)
    gl.disable(gl.BLEND)
    if (!pick) this.drawPlate()
    const shown = this.shown
    if (shown === "surface" && this.triangles) this.drawSurface(f, pick)
    else if (shown === "layers" && this.roads) this.drawRoads(f, pick)
    else if (this.field) this.drawCells(f, pick)
    gl.bindVertexArray(null)
  }

  plateRect() {
    const [lo, hi] = this.box()
    const margin = 10*Math.max(1, Math.round(.022*Math.max(hi[0]-lo[0], hi[1]-lo[1])))
    const rect = [0, 1].map(d => [lo[d]-margin, lo[d]+10*Math.ceil((hi[d]-lo[d]+margin)/10)])
    return {x: rect[0], y: rect[1], z: lo[2]-.03, anchor: [lo[0], lo[1]]}
  }

  drawPlate() {
    const gl = this.gl, {x, y, z, anchor} = this.plateRect()
    const quad = this.cached("plate", `${x}:${y}:${z}`, () => mesh(gl, [[0, new Float32Array(
      [x[0], y[0], z, x[1], y[0], z, x[1], y[1], z, x[0], y[0], z, x[1], y[1], z, x[0], y[1], z]), 3]]))
    const p = this.programs.plate
    gl.useProgram(p.p)
    gl.uniformMatrix4fv(p.u("uMVP"), false, this.mvp)
    gl.uniform2fv(p.u("uAnchor"), anchor)
    gl.uniform1i(p.u("uDark"), this.dark ? 1 : 0)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.depthMask(false)
    gl.bindVertexArray(quad.vao)
    gl.drawArrays(gl.TRIANGLES, 0, 6)
    gl.depthMask(true)
    gl.disable(gl.BLEND)
  }

  drawSurface(f, pick) {
    const gl = this.gl, data = this.surfaceData(), v = this.versions.surface
    const body = this.cached("surface", v, () => mesh(gl, [[0, data.positions, 3], [1, data.normals, 3]]))
    const count = data.positions.length/3
    const cut = this.cutZ(), capped = cut < NO_CUT
    const useValue = this.modeKey !== "model" && this.field ? 1 : 0
    const paint = (p, id) => {
      this.use(p, f, id)
      gl.uniform1f(p.u("uCutZ"), cut)
      gl.uniform1i(p.u("uUseValue"), useValue)
      gl.uniform1i(p.u("uGrid"), this.grid ? 1 : 0)
      gl.uniform3fv(p.u("uPlain"), PLAIN)
      gl.uniform1f(p.u("uDpr"), dpr())
    }
    gl.bindVertexArray(body.vao)
    if (capped) {
      // Parity of the clipped surface behind each pixel tells whether the section plane is inside the part.
      paint(this.programs.edge, 0)
      gl.enable(gl.STENCIL_TEST)
      gl.stencilFunc(gl.ALWAYS, 0, 1)
      gl.stencilOp(gl.INVERT, gl.INVERT, gl.INVERT)
      gl.colorMask(false, false, false, false)
      gl.depthMask(false)
      gl.disable(gl.DEPTH_TEST)
      gl.drawArrays(gl.TRIANGLES, 0, count)
      gl.colorMask(true, true, true, true)
      gl.depthMask(true)
      gl.enable(gl.DEPTH_TEST)
      gl.disable(gl.STENCIL_TEST)
    }
    paint(this.programs.surface, pick ? 1 : 0)
    gl.drawArrays(gl.TRIANGLES, 0, count)
    if (capped) {
      const steps = this.scale ? 96 : 1, [lo, hi] = this.box()
      const grid = this.cached("cap", `${cut}:${steps}:${lo}:${hi}`, () => {
        const positions = [], pad = Math.max(...sub(hi, lo))*.03
        const at = (i, d) => lo[d]-pad + (hi[d]-lo[d]+2*pad)*i/steps
        for (let i = 0; i < steps; i++) for (let j = 0; j < steps; j++)
          for (const [a, b] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) positions.push(at(i+a, 0), at(j+b, 1), cut)
        const up = positions.map((_, i) => i%3 === 2 ? 1 : 0)
        return mesh(gl, [[0, new Float32Array(positions), 3], [1, new Float32Array(up), 3]])
      })
      paint(this.programs.cap, pick ? 2 : 0)
      gl.enable(gl.STENCIL_TEST)
      gl.stencilFunc(gl.NOTEQUAL, 0, 1)
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP)
      gl.bindVertexArray(grid.vao)
      gl.drawArrays(gl.TRIANGLES, 0, 6*steps*steps)
      gl.disable(gl.STENCIL_TEST)
    }
    if (!pick && data.lines.length) {
      const lines = this.cached("edges", v, () => mesh(gl, [[0, data.lines, 3], [1, new Float32Array(data.lines.length), 3]]))
      paint(this.programs.edge, 0)
      const nearer = this.mvp.slice()
      nearer[14] -= .5/f.depth
      gl.uniformMatrix4fv(this.programs.edge.u("uMVP"), false, nearer)
      gl.enable(gl.BLEND)
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
      gl.bindVertexArray(lines.vao)
      gl.drawArrays(gl.LINES, 0, data.lines.length/3)
      gl.disable(gl.BLEND)
    }
  }

  drawCells(f, pick) {
    const gl = this.gl, stop = this.stop(), key = `${this.versions.field}:${stop}`
    const voxels = this.cached("voxels", key, () => {
      const v = voxelFaces(this.field, stop)
      const body = mesh(gl, [[0, v.positions, 3], [1, v.moves, 3], [2, v.sides, 1, gl.UNSIGNED_BYTE],
        [3, new Float32Array(6*v.faces.length), 1]])
      return {faces: v.faces, body, free: () => body.free()}
    })
    this.faces = voxels.faces
    this.cached("cellValues", `${key}:${this.modeKey}`, () => {
      const values = new Float32Array(6*voxels.faces.length)
      voxels.faces.forEach(({cell}, i) => {
        const n = this.field.value(cell, this.modeKey)
        values.fill(Number.isNaN(n) ? NONE : n, 6*i, 6*i+6)
      })
      gl.bindBuffer(gl.ARRAY_BUFFER, voxels.body.buffers[3])
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, values)
      return {free() {}}
    })
    const p = this.programs.cells
    this.use(p, f, pick ? 3 : 0)
    gl.uniform1i(p.u("uUseValue"), this.modeKey === "model" ? 0 : 1)
    gl.uniform1i(p.u("uGrid"), this.grid ? 1 : 0)
    gl.uniform3fv(p.u("uPlain"), PLAIN)
    // Deformed cells can fold over, so back faces are only culled on the undeformed shape.
    if (!this.scale) gl.enable(gl.CULL_FACE)
    gl.bindVertexArray(voxels.body.vao)
    gl.drawArrays(gl.TRIANGLES, 0, 6*voxels.faces.length)
  }

  drawRoads(f, pick) {
    const gl = this.gl, roads = this.roads, v = this.versions.roads
    const lite = !pick && ((this.moving && roads.count > 60000) || roads.width*f.px*dpr() < 5)
    const reverse = this.elevation >= 0, side = reverse ? "top" : "bottom"
    const data = this.cached(`roads-${side}`, v, () => {
      const source = reverse ? roads.reverse : roads.forward
      const b = Object.fromEntries(Object.entries(source).map(([k, a]) => [k, buffer(gl, a)]))
      return {...b, free: () => Object.values(b).forEach(x => gl.deleteBuffer(x))}
    })
    const shape = this.cached(`bead-${lite}`, 1, () => {
      const g = bead(lite)
      const corners = buffer(gl, g.corners), normals = buffer(gl, g.normals)
      const index = buffer(gl, g.index, gl.ELEMENT_ARRAY_BUFFER)
      return {corners, normals, index, count: g.index.length, free() {}}
    })
    const array = this.cached(`road-vao-${side}-${lite}`, v, () => {
      const object = vao(gl, [[0, shape.corners, 3], [1, shape.normals, 2], [2, data.xy, 4, gl.FLOAT, 1],
        [3, data.width, 1, gl.UNSIGNED_BYTE, 1], [4, data.feature, 1, gl.UNSIGNED_BYTE, 1],
        [5, data.layer, 1, gl.UNSIGNED_SHORT, 1]], shape.index)
      return {object, free: () => gl.deleteVertexArray(object)}
    })
    const table = this.cached("layers", v, () => {
      const rows = Math.ceil(roads.layers.length/1024), values = new Float32Array(4096*rows)
      roads.layers.forEach((l, i) => values.set([l.z, l.h, l.bond ?? -1], 4*i))
      return texture(gl, values, 1024, rows, gl.RGBA32F, gl.RGBA)
    })
    const p = this.programs.road
    this.use(p, f, pick ? 4 : 0)
    gl.activeTexture(gl.TEXTURE3)
    gl.bindTexture(gl.TEXTURE_2D, table.t)
    gl.uniform1i(p.u("uLayers"), 3)
    gl.activeTexture(gl.TEXTURE0)
    const palette = new Float32Array(24)
    roads.features.slice(0, 8).forEach((name, i) => palette.set(hex(color(name, "feature")).map(c => c/255), 3*i))
    const pitch = roads.height*f.px*dpr()   // pixels per layer
    const detail = clamp((pitch-2.6)/2.4, 0, 1)
    gl.uniform3fv(p.u("uPalette"), palette)
    gl.uniform3fv(p.u("uPaper"), this.dark ? [.11, .13, .17] : [.91, .93, .95])
    gl.uniform1i(p.u("uColourBy"), ["feature", "field", "bond"].indexOf(this.colorKey))
    gl.uniform1i(p.u("uSupport"), roads.features.indexOf("support"))
    gl.uniform1i(p.u("uLayerBond"), roads.layers.some(l => l.bond != null) ? 1 : 0)
    gl.uniform1f(p.u("uDetail"), detail)
    gl.uniform1f(p.u("uBand"), (.07 + .15*(1-detail))*clamp(pitch-.8, 0, 1))
    gl.enable(gl.CULL_FACE)
    gl.bindVertexArray(array.object)
    const draw = (from, count, ghost) => {
      if (!count) return
      // WebGL has no base instance: a layer range is selected by moving the instance pointers.
      for (const [location, b, size, type, stride] of [[2, data.xy, 4, gl.FLOAT, 16], [3, data.width, 1, gl.UNSIGNED_BYTE, 1],
        [4, data.feature, 1, gl.UNSIGNED_BYTE, 1], [5, data.layer, 1, gl.UNSIGNED_SHORT, 2]]) {
        gl.bindBuffer(gl.ARRAY_BUFFER, b)
        gl.vertexAttribPointer(location, size, type, false, 0, from*stride)
      }
      gl.uniform1i(p.u("uBase"), from)
      gl.uniform1i(p.u("uGhost"), ghost)
      gl.drawElementsInstanced(gl.TRIANGLES, shape.count, gl.UNSIGNED_SHORT, 0, count)
    }
    const {index, how} = this.layerShown()
    const {start, count} = roads.layers[index], total = roads.count, top = total-start-count
    if (how === "single") {
      draw(reverse ? top : start, count, 0)
      draw(reverse ? top+count : 0, start, 1)
    } else draw(reverse ? top : 0, start+count, 0)
  }

  // ---- picking --------------------------------------------------------------------------------

  // Client coordinates to {cell, face, point}; point is in undeformed build coordinates.
  pick(clientX, clientY) {
    const gl = this.gl
    if (!gl || gl.isContextLost() || !(this.field || this.triangles || this.roads)) return null
    const box = this.canvas.getBoundingClientRect()
    const x = clientX-box.left, y = clientY-box.top
    const w = this.canvas.width, h = this.canvas.height
    const i = Math.floor(x*w/box.width), j = h-1-Math.floor(y*h/box.height)
    if (i < 0 || j < 0 || i >= w || j >= h) return null
    const f = this.frame()
    const target = this.cached("pick", `${w}x${h}`, () => {
      const frame = gl.createFramebuffer(), colour = gl.createRenderbuffer(), depth = gl.createRenderbuffer()
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame)
      for (const [b, format, at] of [[colour, gl.RGBA8, gl.COLOR_ATTACHMENT0], [depth, gl.DEPTH24_STENCIL8, gl.DEPTH_STENCIL_ATTACHMENT]]) {
        gl.bindRenderbuffer(gl.RENDERBUFFER, b)
        gl.renderbufferStorage(gl.RENDERBUFFER, format, w, h)
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, b)
      }
      return {frame, free() { gl.deleteFramebuffer(frame); gl.deleteRenderbuffer(colour); gl.deleteRenderbuffer(depth) }}
    })
    const out = new Uint8Array(4)
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.frame)
    gl.viewport(0, 0, w, h)
    gl.enable(gl.SCISSOR_TEST)
    gl.scissor(i, j, 1, 1)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT)
    this.scene(f, true)
    gl.readPixels(i, j, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out)
    gl.disable(gl.SCISSOR_TEST)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    return this.decodePick(f, x, y, out[3], out[0] | out[1] << 8 | out[2] << 16)
  }

  decodePick(f, x, y, type, id) {
    const {origin, dir} = this.ray(f, x, y)
    let point, normal, layer
    if (type === 3) {
      const {cell, f: side} = this.faces[id]
      const n = [0, 0, 0]
      n[side >> 1] = side % 2 ? 1 : -1
      return {cell, face: names[side], normal: n,
        point: this.field.spacing.map((s, d) => this.field.origin[d]+(cell[d]+.5+n[d]/2)*s)}
    } else if (type === 1) {
      const rest = [0, 1, 2].map(v => [...this.prepared.positions.subarray(9*id+3*v, 9*id+3*v+3)])
      const [a, b, c] = rest.map(p => add(p, this.moveAt(p), this.scale))
      const e1 = sub(b, a), e2 = sub(c, a), s = sub(origin, a)
      const cross = (p, q) => [p[1]*q[2]-p[2]*q[1], p[2]*q[0]-p[0]*q[2], p[0]*q[1]-p[1]*q[0]]
      const h = cross(dir, e2), q = cross(s, e1), det = dot(e1, h) || 1e-12
      const u = clamp(dot(s, h)/det, 0, 1), v = clamp(dot(dir, q)/det, 0, 1)
      point = rest[0].map((p, d) => p*(1-u-v) + rest[1][d]*u + rest[2][d]*v)
      normal = unit(cross(sub(rest[1], rest[0]), sub(rest[2], rest[0])))
      if (dot(normal, f.normal) < 0) normal = normal.map(n => -n)
    } else if (type === 2) {
      const hit = add(origin, dir, (this.cutZ()-origin[2])/(dir[2] || -1e-9))
      point = sub(hit, this.moveAt(hit).map(u => u*this.scale))
      normal = [0, 0, 1]
    } else if (type === 4) {
      const data = this.elevation >= 0 ? this.roads.reverse : this.roads.forward
      const [x0, y0, x1, y1] = data.xy.subarray(4*id, 4*id+4)
      layer = data.layer[id]
      const l = this.roads.layers[layer], half = data.width[id]/200
      const along = [x1-x0, y1-y0], length = along[0]**2+along[1]**2 || 1
      // The ray enters the bead through its top or through the side facing the camera: keep the first.
      const span = Math.sqrt(length), axis = [along[0]/span, along[1]/span, 0]
      let side = [-axis[1], axis[0], 0]
      if (dot(side, dir) > 0) side = side.map(v => -v)
      const offset = p => (p[0]-x0)*side[0] + (p[1]-y0)*side[1]
      const top = add(origin, dir, (l.z-origin[2])/(dir[2] || -1e-9))
      const flat = dir[2] < 0 && Math.abs(offset(top)) <= half*1.02
      point = flat ? top : add(origin, dir, (half-offset(origin))/(dot(side, dir) || -1e-9))
      normal = flat ? [0, 0, 1] : side
    } else return null
    const step = this.field ? Math.min(...this.field.spacing) : 0
    return {cell: this.field?.nearest(add(point, normal, -.5*step)), face: faceName(normal), point, normal, layer}
  }

  // Hole under the cursor (canvas CSS pixels): an opening facing the camera, or the bore seen side-on.
  holeAt(x, y) {
    const f = this.frame(), {origin, dir} = this.ray(f, x, y)
    let best = null, nearest = Infinity
    for (const hole of this.visibleHoles()) {
      const axis = unit(hole.axis), facing = dot(axis, f.normal)
      let t = Infinity
      if (Math.abs(facing) > .15) {
        const end = add(hole.center, axis, Math.sign(facing)*hole.length/2)
        const at = dot(sub(end, origin), axis)/dot(dir, axis)
        if (Math.hypot(...sub(add(origin, dir, at), end)) <= hole.radius*1.15 + 4/f.px) t = at
      } else {
        const rel = sub(hole.center, origin), along = dot(rel, dir)
        const across = sub(rel, dir.map(v => v*along))
        const onAxis = clamp(-dot(across, axis)/(1-facing*facing), -hole.length/2, hole.length/2)
        const p = add(rel, axis, onAxis)
        if (Math.hypot(...sub(p, dir.map(v => v*dot(p, dir)))) <= hole.radius + 4/f.px) t = dot(p, dir)
      }
      if (t < nearest) { nearest = t; best = hole }
    }
    return best
  }

  // ---- overlay --------------------------------------------------------------------------------

  annotate(f) {
    const ctx = this.ctx
    ctx.setTransform(dpr(), 0, 0, dpr(), 0, 0)
    ctx.clearRect(0, 0, f.width, f.height)
    const content = this.field || this.triangles || this.roads
    const at = p => this.project(f, add(p, this.moveAt(p), this.scale))
    if (content && this.elevation > .08 && 10*f.px > 34) {
      const {x, y, z} = this.plateRect()
      ctx.font = "600 11px system-ui"
      ctx.textAlign = "center"
      ctx.textBaseline = "middle"
      ctx.fillStyle = this.dark ? "#a9b6c8" : "#4d6780"
      ctx.fillText("10 mm", ...this.project(f, [this.box()[0][0]+5, y[0]+Math.min(5, (this.box()[0][1]-y[0])/2), z]))
    }
    this.drawTints(f, at)
    for (const hole of this.visibleHoles()) this.drawHole(f, hole, at)
    this.markers(f, at)
    if (this.probe && this.field) {
      const {origin, spacing} = this.field
      const [x, y] = at(spacing.map((s, d) => origin[d]+(this.probe[d]+.5)*s))
      for (const [style, width] of [["#162e44", 4], ["white", 2]]) {
        ctx.beginPath()
        ctx.arc(x, y, 5, 0, Math.PI*2)
        ctx.strokeStyle = style
        ctx.lineWidth = width
        ctx.stroke()
      }
    }
    if (this.marker) {
      const [x, y] = at(this.marker)
      for (const [style, width] of [["white", 5], ["#c4122f", 2]]) {
        ctx.strokeStyle = style
        ctx.lineWidth = width
        ctx.beginPath()
        ctx.arc(x, y, 9, 0, Math.PI*2)
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          ctx.moveTo(x+6*dx, y+6*dy)
          ctx.lineTo(x+17*dx, y+17*dy)
        }
        ctx.stroke()
      }
      ctx.fillStyle = "#c4122f"
      ctx.beginPath()
      ctx.arc(x, y, 2, 0, Math.PI*2)
      ctx.fill()
    }
    this.axes(f)
  }

  drawHole(f, hole, at) {
    const ctx = this.ctx, axis = unit(hole.axis), facing = dot(axis, f.normal)
    const u = unit(Math.abs(axis[2]) < .9 ? [-axis[1], axis[0], 0] : [0, -axis[2], axis[1]])
    const v = [axis[1]*u[2]-axis[2]*u[1], axis[2]*u[0]-axis[0]*u[2], axis[0]*u[1]-axis[1]*u[0]]
    const hover = hole === this.hovered
    const ink = hole.role === "fixed" ? "#1f5fbf" : hole.role === "load" ? "#d9480f" : "#4a5261"
    const ring = (end, radius) => {
      const centre = add(hole.center, axis, end*hole.length/2)
      ctx.beginPath()
      for (let i = 0; i <= 48; i++) {
        const a = i*Math.PI/24
        ctx.lineTo(...at(add(add(centre, u, radius*Math.cos(a)), v, radius*Math.sin(a))))
      }
    }
    for (const end of Math.abs(facing) > .15 ? [Math.sign(facing)] : [-1, 1]) {
      ring(end, hole.radius)
      if (hover) {
        ctx.fillStyle = ink + "40"
        ctx.fill()
      }
      for (const [style, width] of [["#ffffffd0", hover ? 6 : 4], [ink, hover ? 3 : 1.5]]) {
        ctx.strokeStyle = style
        ctx.lineWidth = width
        ctx.stroke()
      }
      if (hover && hole.seat_radius > hole.radius) {
        ring(end, hole.seat_radius)
        ctx.setLineDash([4, 3])
        ctx.lineWidth = 1.5
        ctx.stroke()
        ctx.setLineDash([])
      }
    }
    if (hole.label) {
      const end = Math.abs(facing) > .15 ? Math.sign(facing) : 1
      const [x, y] = at(add(add(hole.center, axis, end*hole.length/2), v, -hole.radius))
      ctx.save()
      ctx.font = "700 11px system-ui"
      ctx.textAlign = "center"
      ctx.textBaseline = "middle"
      ctx.fillStyle = "#fff"
      ctx.strokeStyle = ink
      ctx.lineWidth = 1.5
      ctx.beginPath()
      ctx.arc(x, y, 8, 0, 2*Math.PI)
      ctx.fill()
      ctx.stroke()
      ctx.fillStyle = "#14171c"
      ctx.fillText(hole.label, x, y+.5)
      ctx.restore()
    }
  }

  drawTints(f, at) {
    const ctx = this.ctx, top = this.ceiling()
    const under = p => at([p[0], p[1], Math.min(p[2], top)])
    for (const tint of this.tints) {
      ctx.beginPath()
      const facing = dot(tint.normal, f.normal) > .02
      // No fill where it would repaint a data colour, or for a face turned away: the outline says enough.
      if (!facing || tint.fill === false) {
        for (const [a, b] of tint.outline) {
          if (Math.min(a[2], b[2]) > top) continue
          ctx.moveTo(...under(a))
          ctx.lineTo(...under(b))
        }
        ctx.strokeStyle = tint.color
        ctx.lineWidth = facing ? 2.5 : 1.5
        ctx.setLineDash(facing ? [] : [5, 4])
        ctx.stroke()
        ctx.setLineDash([])
        continue
      }
      for (let t = 0; t + 9 <= tint.points.length; t += 9) {
        const P = [0, 3, 6].map(i => [tint.points[t+i], tint.points[t+i+1], tint.points[t+i+2]])
        if (P.every(p => p[2] > top + 1e-6)) continue
        const [a, b, c] = P.map(under)
        // one winding for all, so the nonzero fill has no seams and no holes
        const clockwise = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) < 0
        ctx.moveTo(...a)
        ctx.lineTo(...(clockwise ? c : b))
        ctx.lineTo(...(clockwise ? b : c))
        ctx.closePath()
      }
      ctx.fillStyle = tint.color + "4d"
      ctx.fill()
    }
  }

  markers(f, at) {
    const ctx = this.ctx
    for (const {kind: type, center, dir} of this.items) {
      ctx.save()
      ctx.translate(...at(center))
      const ink = type === "force" || type === "torque" ? "#d9480f" : "#1f5fbf"
      ctx.strokeStyle = "#fff"
      ctx.lineWidth = 3
      ctx.fillStyle = ink
      ctx.beginPath()
      if (type === "fixed" || type === "table") {
        ctx.moveTo(0, -4)
        ctx.lineTo(-8, 8)
        ctx.lineTo(8, 8)
        ctx.closePath()
        ctx.stroke()
        ctx.fill()
        ctx.strokeStyle = ink
        ctx.lineWidth = 2
        ctx.setLineDash(type === "table" ? [3, 2] : [])
        ctx.beginPath()
        ctx.moveTo(-11, 12)
        ctx.lineTo(11, 12)
        ctx.stroke()
      } else if (type === "force") {
        const size = Math.hypot(...dir) || 1
        const dx = dot(dir, f.right), dy = dot(dir, f.down), length = Math.hypot(dx, dy)/size
        if (length > .08) {
          ctx.rotate(Math.atan2(dy, dx))
          const start = -20-32*length
          for (const [x, y] of [[0, 0], [-14, -7], [-14, -2.5], [start, -2.5], [start, 2.5], [-14, 2.5], [-14, 7]]) ctx.lineTo(x, y)
          ctx.closePath()
          ctx.stroke()
          ctx.fill()
        } else {
          // seen end on: a dot when it points at the viewer, a cross when it points away
          ctx.arc(0, 0, 7, 0, 2*Math.PI)
          ctx.stroke()
          ctx.fill()
          ctx.beginPath()
          if (dot(f.normal, dir) > 0) {
            ctx.fillStyle = "#fff"
            ctx.arc(0, 0, 2.5, 0, 2*Math.PI)
            ctx.fill()
          } else {
            ctx.lineWidth = 1.5
            for (const s of [-1, 1]) { ctx.moveTo(-3, -3*s); ctx.lineTo(3, 3*s) }
            ctx.stroke()
          }
        }
      } else {
        // twist: an open ring around the axis, turning by the right-hand rule
        const turn = dot(dir, f.normal) >= 0 ? -1 : 1
        for (const [style, width] of [["#fff", 5], [ink, 2.5]]) {
          ctx.strokeStyle = style
          ctx.lineWidth = width
          ctx.beginPath()
          ctx.arc(0, 0, 14, 0, turn*1.6*Math.PI, turn < 0)
          ctx.stroke()
        }
        const end = turn*1.6*Math.PI
        ctx.translate(14*Math.cos(end), 14*Math.sin(end))
        ctx.rotate(end + turn*Math.PI/2)
        ctx.beginPath()
        ctx.moveTo(8, 0)
        ctx.lineTo(-2, -5)
        ctx.lineTo(-2, 5)
        ctx.closePath()
        ctx.fill()
      }
      ctx.restore()
    }
  }

  axes(f) {
    const ctx = this.ctx
    ctx.save()
    ctx.translate(50, f.height-52)
    ctx.font = "600 11px system-ui"
    ctx.textAlign = "center"
    ctx.textBaseline = "middle"
    ctx.lineWidth = 2
    for (const k of [0, 1, 2].sort((a, b) => f.normal[a]-f.normal[b])) {
      ctx.strokeStyle = ctx.fillStyle = ["#c34546", "#158350", "#2467be"][k]
      ctx.beginPath()
      ctx.moveTo(0, 0)
      ctx.lineTo(28*f.right[k], 28*f.down[k])
      ctx.stroke()
      ctx.fillText("XYZ"[k], 39*f.right[k], 39*f.down[k])
    }
    ctx.restore()
  }

  // ---- input ----------------------------------------------------------------------------------

  // Reduced road geometry while the camera is moving, full again shortly after.
  busy() {
    cancelAnimationFrame(this.flight)
    this.moving = true
    clearTimeout(this.settle)
    this.settle = setTimeout(() => { this.moving = false; this.draw() }, 180)
  }

  local(e) {
    const box = this.canvas.getBoundingClientRect()
    return [e.clientX-box.left, e.clientY-box.top]
  }

  listen() {
    const c = this.canvas
    c.style.touchAction = "none"
    let drag
    c.addEventListener("webglcontextlost", e => e.preventDefault())
    c.addEventListener("webglcontextrestored", () => { this.setup(); this.draw() })
    c.addEventListener("keydown", e => {
      if (e.altKey || e.ctrlKey || e.metaKey) return
      const step = Math.PI/18
      switch (e.key) {
        case "ArrowUp": this.elevation = Math.min(Math.PI/2, this.elevation+step); break
        case "ArrowDown": this.elevation = Math.max(-Math.PI/2, this.elevation-step); break
        case "ArrowLeft": this.azimuth -= step; break
        case "ArrowRight": this.azimuth += step; break
        case "+": case "=": this.zoom = Math.min(200, this.zoom*1.2); break
        case "-": this.zoom = Math.max(.1, this.zoom/1.2); break
        case "Home": this.fit(); break
        default: return
      }
      e.preventDefault()
      cancelAnimationFrame(this.flight)
      this.draw()
    })
    c.addEventListener("contextmenu", e => e.preventDefault())
    c.addEventListener("dblclick", () => this.fit())
    c.addEventListener("pointerdown", e => {
      if (drag) return
      c.setPointerCapture(e.pointerId)
      cancelAnimationFrame(this.flight)
      drag = {x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey, id: e.pointerId}
      this.onHover?.(null)
    })
    c.addEventListener("pointermove", e => {
      if (!drag) {
        const hole = this.holeList.length ? this.holeAt(...this.local(e)) : null
        if (hole !== (this.hovered || null)) {
          this.hovered = hole
          c.style.cursor = hole ? "pointer" : ""
          this.draw()
        }
        if (this.onHover) this.onHover(this.pick(e.clientX, e.clientY)?.cell || null)
        return
      }
      if (drag.id !== e.pointerId) return
      const dx = e.clientX-drag.x, dy = e.clientY-drag.y
      if (!drag.moved && Math.hypot(dx, dy) < 3) return
      drag.moved = true
      drag.x = e.clientX
      drag.y = e.clientY
      this.busy()
      if (drag.pan) {
        const f = this.frame()
        this.target = add(add(this.target, f.right, -dx/f.px), f.down, -dy/f.px)
      } else {
        this.azimuth -= dx*.009
        this.elevation = clamp(this.elevation+dy*.009, -Math.PI/2, Math.PI/2)
      }
      this.draw()
    })
    c.addEventListener("pointerleave", () => {
      this.onHover?.(null)
      if (this.hovered) { this.hovered = null; this.draw() }
    })
    c.addEventListener("lostpointercapture", e => {
      if (drag?.id === e.pointerId) drag = null
    })
    c.addEventListener("pointerup", e => {
      if (drag?.id !== e.pointerId) return
      const click = !drag.pan && !drag.moved
      drag = null
      if (!click) return
      const hole = this.holeAt(...this.local(e))
      if (hole && this.onHole) return this.onHole(hole, e)
      const hit = this.pick(e.clientX, e.clientY)
      if (hit) this.onPick?.(hit, e)
    })
    c.addEventListener("wheel", e => {
      e.preventDefault()
      this.busy()
      this.zoomAt(...this.local(e), Math.exp(-e.deltaY*(e.deltaMode ? .05 : .0014)))
      this.draw()
    }, {passive: false})
  }
}
