// Orthographic voxel viewer. Color, depth and hit testing use the same samples.
const ramp = [[31, 78, 203], [14, 194, 237], [33, 187, 113], [255, 213, 47], [222, 52, 48]]
const names = ["X-", "X+", "Y-", "Y+", "Z-", "Z+"]
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

function rgb(t) {
  const x = clamp(t, 0, 1) * (ramp.length - 1)
  const i = Math.min(Math.floor(x), ramp.length - 2)
  return ramp[i].map((v, k) => Math.round(v + (ramp[i+1][k] - v)*(x-i)))
}

export function color(t) {
  return `rgb(${rgb(t).join(",")})`
}

const values = {
  model: () => 0,
  safety: c => c[3],
  displacement: c => Math.hypot(c[4], c[5], c[6]),
  stress: c => c[7],
  normal: c => c[8],
  shear: c => c[9],
}

// A-C is the hidden diagonal of each quad. Only stroke AB and BC.
function triangle(buffer, a, b, c, faceId, fill, edge) {
  const {width: w, height: h, data, depth, ids} = buffer
  const dx = a[0]-b[0], dy = a[1]-b[1], ex = c[0]-b[0], ey = c[1]-b[1]
  const det = dx*ey - dy*ex
  if (Math.abs(det) < 1e-8) return
  const x0 = Math.max(0, Math.ceil(Math.min(a[0], b[0], c[0]) - .5))
  const x1 = Math.min(w-1, Math.floor(Math.max(a[0], b[0], c[0]) - .5))
  const y0 = Math.max(0, Math.ceil(Math.min(a[1], b[1], c[1]) - .5))
  const y1 = Math.min(h-1, Math.floor(Math.max(a[1], b[1], c[1]) - .5))
  const eu = edge * Math.hypot(ex, ey) / Math.abs(det)
  const ev = edge * Math.hypot(dx, dy) / Math.abs(det)
  for (let y = y0; y <= y1; y++) {
    const by = y + .5 - b[1]
    let u = ((x0+.5-b[0])*ey - by*ex)/det
    let v = (by*dx - (x0+.5-b[0])*dy)/det
    for (let x = x0; x <= x1; x++, u += ey/det, v -= dy/det) {
      if (u < -1e-8 || v < -1e-8 || u+v > 1+1e-8) continue
      const z = b[2] + u*(a[2]-b[2]) + v*(c[2]-b[2])
      const p = x+y*w
      if (z <= depth[p]) continue
      depth[p] = z
      ids[p] = faceId
      const k = edge && (u < eu || v < ev) ? .55 : 1
      data[4*p] = fill[0]*k
      data[4*p+1] = fill[1]*k
      data[4*p+2] = fill[2]*k
      data[4*p+3] = 255
    }
  }
}

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas
    this.ctx = canvas.getContext("2d")
    this.layer = document.createElement("canvas")
    this.modeKey = "model"
    this.fraction = 1
    this.scale = 0
    this.cells = []
    this.view("iso")
    this.listen()
    if (window.ResizeObserver) {
      this.resize = new ResizeObserver(() => this.draw())
      this.resize.observe(canvas)
    } else window.addEventListener("resize", () => this.draw())
  }

  show(field) {
    this.field = field
    this.cells = field?.cells || []
    this.faces = []
    this.bounds = [Array(3).fill(Infinity), Array(3).fill(-Infinity)]
    for (const cell of this.cells) {
      for (let d=0; d<3; d++) {
        this.bounds[0][d] = Math.min(this.bounds[0][d], cell[d])
        this.bounds[1][d] = Math.max(this.bounds[1][d], cell[d]+1)
      }
    }
    this.mode(this.modeKey)
    this.surface()
    this.fit()
  }

  mode(key, safetyLimit = Infinity) {
    if (!Object.hasOwn(values, key)) throw new Error("Unknown display field")
    this.modeKey = key
    let min = Infinity, max = -Infinity
    for (const cell of this.cells) {
      const n = values[key](cell)
      if (!Number.isFinite(n)) continue
      min = Math.min(min, n)
      max = Math.max(max, n)
    }
    // Retain contrast near the target even when some cells are nearly unloaded.
    const cap = Math.max(safetyLimit, min*2)
    this.capped = key === "safety" && max > cap
    if (this.capped) max = cap
    this.extent = min <= max ? [min, max] : [0, 1]
    this.draw()
  }

  range() { return this.extent || [0, 1] }
  cut(fraction) {
    this.fraction = clamp(fraction, 0, 1)
    this.surface()
    this.draw()
  }
  deform(scale) { this.scale = scale; this.draw() }
  mesh(enabled) { this.edges = enabled; this.draw() }
  conditions(fixed, loaded, force) {
    this.fixed = fixed
    this.loaded = loaded
    this.force = force
    this.draw()
  }
  fit() {
    this.pan = [0, 0]
    this.zoom = 1
    this.draw()
  }
  view(name) {
    const angles = {iso: [.62, .52], front: [0, 0], right: [Math.PI/2, 0], top: [0, Math.PI/2]}
    ;[this.azimuth, this.elevation] = angles[name] || angles.iso
    this.fit()
  }

  surface() {
    if (!this.cells.length) return
    const {origin, spacing} = this.field
    const [lo, hi] = this.bounds
    const stop = lo[2] + Math.max(1, Math.ceil((hi[2]-lo[2])*this.fraction - 1e-9))
    const stride = [1, hi[0]-lo[0]+2, (hi[0]-lo[0]+2)*(hi[1]-lo[1]+2)]
    const offsets = [0, 1].flatMap(a => [0, 1].flatMap(b =>
      [0, 1].map(c => a + b*stride[1] + c*stride[2])))
    const occupied = new Map(this.cells.map(c => [dot(c, stride), c]))
    const nodes = new Map()
    const vertex = point => {
      const id = dot(point, stride)
      if (!nodes.has(id)) {
        const u = [0, 0, 0]
        let n = 0
        // Adjacent cells share a displaced vertex, including across section planes.
        for (const offset of offsets) {
          const cell = occupied.get(id - offset)
          if (!cell) continue
          for (let k=0; k<3; k++) u[k] += cell[4+k] || 0
          n++
        }
        nodes.set(id, {
          p: point.map((x, k) => origin[k] + x*spacing[k]),
          u: u.map(x => x/n),
        })
      }
      return nodes.get(id)
    }
    this.faces = []
    for (const cell of this.cells) {
      if (cell[2] >= stop) continue
      const idx = dot(cell, stride)
      for (let f=0; f<6; f++) {
        const d = f >> 1
        const adjacent = occupied.get(idx + (f%2 ? 1 : -1)*stride[d])
        if (adjacent && adjacent[2] < stop) continue
        const corner = cell.slice(0, 3)
        corner[d] += f%2
        const verts = [vertex(corner)]
        corner[(d+1)%3]++
        verts.push(vertex(corner))
        corner[(d+2)%3]++
        verts.push(vertex(corner))
        corner[(d+1)%3]--
        verts.push(vertex(corner))
        this.faces.push({cell, f, verts})
      }
    }
    this.nodes = Array.from(nodes.values())
  }

  draw() {
    if (this.pending) return
    this.pending = requestAnimationFrame(() => { this.pending = null; this.render() })
  }

  render() {
    const {canvas, ctx} = this
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    const ratio = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.round(width*ratio), h = Math.round(height*ratio)
    if (canvas.width !== w || canvas.height !== h || this.layer.width !== w || this.layer.height !== h) {
      canvas.width = this.layer.width = w
      canvas.height = this.layer.height = h
      this.buffer = null
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.clearRect(0, 0, width, height)
    const ca = Math.cos(this.azimuth), sa = Math.sin(this.azimuth)
    const ce = Math.cos(this.elevation), se = Math.sin(this.elevation)
    const right = [ca, sa, 0], down = [sa*se, -ca*se, -ce], normal = [sa*ce, -ca*ce, se]
    const cx = width/2 + this.pan[0], cy = height/2 + this.pan[1]
    const {origin, spacing} = this.field || {}
    const [lo, hi] = this.bounds || []
    const size = this.cells.length ? spacing.map((s, d) => (hi[d]-lo[d])*s) : [1, 1, 1]
    const center = this.cells.length ? spacing.map((s,d) => origin[d]+(lo[d]+hi[d])*s/2) : [0,0,0]
    const fitScale = Math.min(width/dot(size, right.map(Math.abs)), height/dot(size, down.map(Math.abs)))
    const px = fitScale*.73*this.zoom
    const project = p => [cx+px*dot(right,p), cy+px*dot(down,p), dot(normal,p)]
    if (Math.abs(se) > .08) {
      const step = 10 ** Math.floor(Math.log10(42/px))
      const pitch = [1, 2, 5, 10].find(n => step*n*px >= 40)*step
      const span = 18*pitch
      ctx.strokeStyle = "rgba(95,124,151,.12)"
      ctx.lineWidth = .8
      ctx.beginPath()
      for (let i=-18; i<=18; i++) {
        for (const d of [0, 1]) {
          const p = [-span, -span, -size[2]/2]
          p[d] = i*pitch
          ctx.moveTo(...project(p))
          p[1-d] = span
          ctx.lineTo(...project(p))
        }
      }
      ctx.stroke()
    }
    if (this.cells.length) {
      const layer = this.layer.getContext("2d")
      if (!this.buffer) {
        const image = layer.createImageData(w,h)
        this.buffer = {image, data: image.data, width:w, height:h,
                       depth:new Float32Array(w*h), ids:new Int32Array(w*h)}
      }
      const buf = this.buffer
      buf.data.fill(0)
      buf.depth.fill(-Infinity)
      buf.ids.fill(-1)
      for (const node of this.nodes) {
        const p = project(node.p.map((x, d) => x-center[d]+this.scale*node.u[d]))
        node.screen = [p[0]*ratio, p[1]*ratio, p[2]]
      }
      const [min,max] = this.range()
      const edge = this.edges ? .43*ratio : 0
      this.faces.forEach(({cell, f, verts}, id) => {
        const dir = f%2 ? 1 : -1
        if (!this.scale && dir*normal[f>>1] <= 0) return
        const n = values[this.modeKey](cell)
        const t = max === min ? .5 : (n-min)/(max-min)
        const plain = this.modeKey === "model" || !Number.isFinite(n)
        const base = plain ? [166, 189, 212] : rgb(this.modeKey === "safety" ? 1-t : t)
        const light = (plain ? .81 : .93) + dir*[-.07, -.11, .13][f>>1]
        const fill = base.map(x => x*light)
        const [a,b,c,d] = verts.map(node => node.screen)
        triangle(buf, a,b,c,id,fill,edge)
        triangle(buf, c,d,a,id,fill,edge)
      })
      layer.putImageData(buf.image,0,0)
      ctx.drawImage(this.layer,0,0,width,height)
      if (this.probe) {
        const c = this.probe
        const world = spacing.map((s,d) => origin[d]+(c[d]+.5)*s-center[d]+this.scale*(c[4+d] || 0))
        const [x,y] = project(world)
        ctx.beginPath()
        ctx.arc(x, y, 5, 0, Math.PI*2)
        ctx.strokeStyle = "#162e44"
        ctx.lineWidth = 4
        ctx.stroke()
        ctx.strokeStyle = "white"
        ctx.lineWidth = 2
        ctx.stroke()
      }
      this.markers(ctx, right, down, normal, ratio)
    }
    this.axes(ctx, right, down, normal, height)
  }

  markers(ctx, right, down, normal, ratio) {
    for (const [label, fixed] of [[this.fixed, true], [this.loaded, false]]) {
      const index = names.indexOf(label)
      if (index < 0) continue
      const d = index >> 1
      const limit = this.bounds[index%2][d] - index%2
      let x = 0, y = 0, count = 0
      for (const {f, cell, verts} of this.faces) {
        if (f !== index || cell[d] !== limit) continue
        for (const node of verts) {
          x += node.screen[0]
          y += node.screen[1]
          count++
        }
      }
      if (!count) continue
      ctx.save()
      ctx.translate(x/count/ratio, y/count/ratio)
      const ink = fixed ? "#1b5083" : "#c24620"
      ctx.strokeStyle = "#fff"
      ctx.lineWidth = 3
      ctx.fillStyle = ink
      ctx.beginPath()
      if (fixed) {
        ctx.moveTo(0,-4)
        ctx.lineTo(-8,8)
        ctx.lineTo(8,8)
        ctx.closePath()
        ctx.stroke()
        ctx.fill()
        ctx.strokeStyle = ink
        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(-10,11)
        ctx.lineTo(10,11)
        ctx.stroke()
      } else if (this.force && Math.hypot(...this.force)) {
        const dx = dot(this.force, right), dy = dot(this.force, down)
        const length = Math.hypot(dx,dy)/Math.hypot(...this.force)
        if (length > .08) {
          ctx.rotate(Math.atan2(dy,dx))
          const start = -18-30*length
          ctx.moveTo(0,0)
          ctx.lineTo(-13,-6)
          ctx.lineTo(-13,-2)
          ctx.lineTo(start,-2)
          ctx.lineTo(start,2)
          ctx.lineTo(-13,2)
          ctx.lineTo(-13,6)
          ctx.closePath()
          ctx.stroke()
          ctx.fill()
        } else {
          ctx.arc(0,0,6,0,2*Math.PI)
          ctx.stroke()
          ctx.fill()
          ctx.beginPath()
          if (dot(normal, this.force) > 0) {
            ctx.fillStyle = "#fff"
            ctx.arc(0,0,2,0,2*Math.PI)
            ctx.fill()
          } else {
            ctx.lineWidth = 1.5
            ctx.moveTo(-3,-3)
            ctx.lineTo(3,3)
            ctx.moveTo(-3,3)
            ctx.lineTo(3,-3)
            ctx.stroke()
          }
        }
      }
      ctx.restore()
    }
  }

  axes(ctx, right, down, normal, height) {
    ctx.save()
    ctx.translate(50, height-52)
    ctx.font = "600 11px system-ui"
    ctx.textAlign = "center"
    ctx.textBaseline = "middle"
    ctx.lineWidth = 2
    for (const k of [0,1,2].sort((a,b) => normal[a]-normal[b])) {
      ctx.strokeStyle = ctx.fillStyle = ["#c34546", "#158350", "#2467be"][k]
      ctx.beginPath()
      ctx.moveTo(0,0)
      ctx.lineTo(28*right[k],28*down[k])
      ctx.stroke()
      ctx.fillText("XYZ"[k],39*right[k],39*down[k])
    }
    ctx.restore()
  }

  hit(x,y) {
    if (!this.cells.length || !this.buffer) return
    const box = this.canvas.getBoundingClientRect()
    const {width, height, ids} = this.buffer
    const i = Math.floor((x-box.left)*width/box.width)
    const j = Math.floor((y-box.top)*height/box.height)
    if (i>=0 && j>=0 && i<width && j<height) return this.faces[ids[i+width*j]]
  }

  listen() {
    const c = this.canvas
    c.style.touchAction = "none"
    let drag
    c.addEventListener("keydown", e => {
      if (e.altKey || e.ctrlKey || e.metaKey) return
      const step = Math.PI / 18
      switch (e.key) {
        case "ArrowUp": this.elevation = Math.min(Math.PI/2, this.elevation+step); break
        case "ArrowDown": this.elevation = Math.max(-Math.PI/2, this.elevation-step); break
        case "ArrowLeft": this.azimuth -= step; break
        case "ArrowRight": this.azimuth += step; break
        case "+": case "=": this.zoom = Math.min(50, this.zoom*1.2); break
        case "-": this.zoom = Math.max(.1, this.zoom/1.2); break
        case "Home": this.fit(); break
        default: return
      }
      e.preventDefault()
      this.draw()
    })
    c.addEventListener("contextmenu", e => e.preventDefault())
    c.addEventListener("dblclick", () => this.fit())
    c.addEventListener("pointerdown", e => {
      if (drag) return
      c.setPointerCapture(e.pointerId)
      drag = {x:e.clientX, y:e.clientY, pan:e.button !== 0 || e.shiftKey, id:e.pointerId}
      this.onHover?.(null)
    })
    c.addEventListener("pointermove", e => {
      if (!drag) {
        this.onHover?.(this.hit(e.clientX,e.clientY)?.cell || null)
        return
      }
      if (drag.id !== e.pointerId) return
      const dx = e.clientX-drag.x, dy = e.clientY-drag.y
      if (!drag.moved && Math.hypot(dx,dy)<3) return
      drag.moved = true
      drag.x = e.clientX
      drag.y = e.clientY
      if (drag.pan) {
        this.pan[0] += dx
        this.pan[1] += dy
      } else {
        this.azimuth -= dx*.009
        this.elevation = clamp(this.elevation+dy*.009,-Math.PI/2,Math.PI/2)
      }
      this.draw()
    })
    c.addEventListener("pointerleave", () => this.onHover?.(null))
    c.addEventListener("lostpointercapture", e => {
      if (drag?.id === e.pointerId) drag = null
    })
    c.addEventListener("pointerup", e => {
      if (drag?.id !== e.pointerId) return
      if (!drag.pan && !drag.moved) {
        const face = this.hit(e.clientX,e.clientY)
        if (face) this.onPick?.(face.cell,names[face.f])
      }
      drag = null
    })
    c.addEventListener("wheel", e => {
      e.preventDefault()
      const zoom = clamp(this.zoom*Math.exp(-e.deltaY*(e.deltaMode ? .05 : .0014)),.1,50)
      const box = c.getBoundingClientRect()
      const x = e.clientX-box.left-box.width/2
      const y = e.clientY-box.top-box.height/2
      this.pan = [x+(this.pan[0]-x)*zoom/this.zoom, y+(this.pan[1]-y)*zoom/this.zoom]
      this.zoom = zoom
      this.draw()
    }, {passive:false})
  }
}
