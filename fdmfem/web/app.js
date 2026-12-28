import {Viewer, color, FEATURE_COLORS} from "./viewer.js"
import {$, download, h} from "./scene/dom.js"
import * as P from "./scene/plain.js"
import {renderCompare, renderImprove, renderResult} from "./scene/results.js"
import {printReport, saveReport} from "./scene/report.js"

const viewer = new Viewer($("canvas"))
const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
const OVERRIDES = ["wall_loops", "sparse_infill_density", "sparse_infill_pattern", "nozzle_temperature", "layer_height"]
const PATTERNS = ["grid", "gyroid", "cubic", "crosshatch", "honeycomb", "zig-zag"]
const FEATURE_NAMES = {outer: "Outer wall", inner: "Inner wall", solid: "Solid infill", sparse: "Sparse infill", bridge: "Bridge", support: "Support"}
const COLOURS = {
  surface: [["plain", "Plain"], ["safety", "Safety factor"], ["stress", "Stress"], ["displacement", "Movement"]],
  layers: [["feature", "Road type"], ["bond", "Weld strength"], ["safety", "Safety factor"], ["stress", "Stress"]],
  cells: [["safety", "Safety factor"], ["interlayer", "Safety between layers"], ["stress", "Stress (von Mises)"], ["displacement", "Movement"],
    ["normal", "Stress across layers"], ["shear", "Shear between layers"], ["bond", "Weld strength"]],
}
const WAYS = [["X-", "Left"], ["X+", "Right"], ["Y-", "Front"], ["Y+", "Back"], ["Z-", "Down"], ["Z+", "Up"]]

const newCase = n => ({name: n === 1 ? "Main load" : `Load case ${n}`, loads: [], repeat: false, cycles: 10000, reversed: false})
const blank = () => ({
  supports: [], cases: [newCase(1)], active: 0, analysis: null, failure: null, compare: null, optimize: null, variants: [{}],
  slice: null, sliceFailed: null, toolpaths: null, shownStudy: null, gcodeName: null, R: IDENTITY, layer: 0, hover: null,
  triangles: null, faces: new Map(),
})
const S = {
  version: "", profiles: {supported: [], filaments: [], processes: []}, part: null, custom: null, customName: "",
  build: [0, 0, 1], overrides: {}, target: 2, display: "surface", chosen: false,
  colour: {surface: "plain", layers: "feature", cells: "safety"}, ...blank(),
}

// ---- server ---------------------------------------------------------------------------------------

async function api(path, body) {
  const init = body === undefined ? {} : body instanceof Blob ? {method: "POST", body}
    : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}
  let response
  try { response = await fetch("api/" + path, init) }
  catch { throw Error("The app does not answer. Check that 3D Print FEM is still running, then try again.") }
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw Error(data.error || `The request failed (${response.status}).`)
  return data
}

// One calculation at a time, with progress and cancel.
let queue = Promise.resolve(), job = null, pending = 0
function run(label, work) {
  pending++
  updateRun()
  const next = queue.then(async () => {
    const mine = job = {cancelled: false}
    const began = performance.now()
    $("progressText").textContent = label
    announce(label)
    const bar = $("progressBar")
    bar.removeAttribute("value")
    const tick = setInterval(async () => {
      const seconds = Math.round((performance.now()-began)/1000)
      if (seconds < 1 && performance.now()-began < 400) return
      $("progress").hidden = false
      $("elapsed").textContent = seconds + " s"
      const state = await api("progress").catch(() => null)
      if (job !== mine || !state?.busy) return
      $("progressText").textContent = state.text || label
      if (state.fraction > 0) bar.value = state.fraction
    }, 400)
    renderPanel()
    try { return await work(mine) }
    catch (error) { if (!mine.cancelled) throw error }
    finally {
      clearInterval(tick)
      job = null
      $("progress").hidden = true
      if (mine.cancelled) announce("Cancelled.")
    }
  }).finally(() => { pending--; updateRun(); renderPanel() })
  queue = next.catch(() => {})
  return next
}

function cancel() {
  if (!job) return
  job.cancelled = true
  $("progressText").textContent = "Cancelling…"
  api("cancel", {}).catch(() => {})
}

const announce = text => { $("announce").textContent = text }
function fail(error) {
  $("alertText").textContent = error.message || String(error)
  $("alert").hidden = false
}

// ---- request --------------------------------------------------------------------------------------

const materialOk = () => !!S.custom || S.profiles.supported.includes($("filament").value)
const quality = () => $("quality").value

function request(full) {
  const body = {
    model: S.part.model, printer: $("printer").value, filament: $("filament").value, process: $("process").value,
    target: S.target, custom: S.custom, build_direction: S.build, settings: {...S.overrides}, quality: quality(), voxel_mm: null,
  }
  if (!full) return body
  body.supports = S.supports.map(s => ({...s}))
  body.cases = S.cases.filter(c => c.loads.length).map(P.apiCase)
  return body
}

// The target only changes how a result is read, so it never makes one out of date.
const keyOf = body => JSON.stringify({...body, target: 0, gcode: S.gcodeName})
const resultKey = () => S.part ? keyOf(request(true)) : ""
const sliceKey = () => keyOf(request(false))
const stale = () => !!S.analysis && S.analysis.key !== resultKey()
const reason = () => P.blocked({part: S.part, supports: S.supports, cases: S.cases, materialOk: materialOk()})

// ---- calculations -----------------------------------------------------------------------------------

async function showStudy(study, rotation) {
  S.R = rotation || P.rotationToZ(S.build)
  if (study === S.shownStudy) return
  const [surface, toolpaths] = await Promise.all([api("surface?study=" + encodeURIComponent(study)), api("toolpaths?study=" + encodeURIComponent(study))])
  const before = S.toolpaths?.layers.length, old = S.layer
  viewer.dropField()
  viewer.surface(P.decodeFloats(surface.triangles))
  viewer.toolpaths(toolpaths)
  const used = new Set(atob(toolpaths.feature))
  S.toolpaths = {layers: toolpaths.layers, features: toolpaths.features.filter((_, i) => used.has(String.fromCharCode(i)))}
  S.shownStudy = study
  const count = toolpaths.layers.length
  S.layer = before === count && old < count ? old : count-1
  $("layer").max = count
  $("layerCount").textContent = "of " + count
  // the first slice of a part opens the layers, unless the user already picked a view
  if (!S.chosen) S.display = "layers"
  setDisplay(S.display)
  setLayer(S.layer)
  drawMarks()
}

let sliceTimer
function scheduleSlice(delay = 700) {
  clearTimeout(sliceTimer)
  if (!S.part) return
  sliceTimer = setTimeout(sliceNow, delay)
}

function sliceNow() {
  clearTimeout(sliceTimer)
  const wanted = sliceKey()
  if (!S.part || S.slice?.key === wanted || S.sliceFailed === wanted) return
  return run("Slicing the part…", async mine => {
    const body = request(false), key = keyOf(body)
    if (S.slice?.key === key || key !== sliceKey()) return
    busyLayers(true)
    try {
      const data = await api("slice", body)
      if (mine.cancelled || key !== sliceKey()) return
      S.slice = {key, ...data}
      await showStudy(data.study)
      announce(`Sliced: ${data.slicing.layers} layers.`)
    } catch (error) {
      S.sliceFailed = key
      throw error
    } finally {
      busyLayers(false)
      footnote()
    }
  }).catch(fail)
}

function busyLayers(on) {
  const radio = $("display").querySelector("[value=layers]")
  radio.classList.toggle("busy", on)
  radio.setAttribute("aria-busy", on)
}

async function analyze() {
  if (!S.part || reason()) return
  S.failure = null
  $("alert").hidden = true
  selectTab("result")
  await run("Analyzing strength…", async mine => {
    const body = request(true), key = keyOf(body), slicedKey = keyOf(request(false))
    const data = await api("analyze", body)
    if (mine.cancelled) return
    S.analysis = {key, body, ...data}
    S.slice = {key: slicedKey, study: data.study, slicing: data.slicing, thermal: data.thermal, mass_g: data.result.mass_g, print_time_s: data.result.print_time_s}
    await showStudy(data.study, data.rotation)
    viewer.show(data.field)
    S.colour.surface = S.colour.layers = "safety"
    setDisplay(S.display)
    setLayer(S.layer)
    drawMarks()
    footnote()
    const kind = P.verdict(data.result.safety_factor, data.result.safety_range, S.target)
    announce(`Analysis done. ${kind === "holds" ? "Holds" : kind === "breaks" ? "Breaks" : "Marginal"}, safety factor ${data.result.safety_factor.toFixed(2)}.`)
  }).catch(error => { S.failure = error.message; renderPanel() })
}

function compare() {
  if (reason()) return
  const base = request(true), key = resultKey()
  const variants = [base.settings, ...S.variants.map(v => {
    const settings = {...base.settings}
    for (const [name, value] of Object.entries(v)) if (value != null) settings[name] = name === "sparse_infill_density" ? value/100 : value
    return settings
  })]
  run("Comparing settings…", async mine => {
    const data = await api("compare", {...base, variants})
    if (!mine.cancelled) S.compare = {key, rows: data.rows}
    announce("Comparison done.")
  }).then(renderTab, fail)
}

function optimize() {
  if (reason()) return
  const body = request(true), key = resultKey()
  run("Searching for better settings…", async mine => {
    const data = await api("optimize", body)
    if (!mine.cancelled) S.optimize = {key, ...data}
    announce("Search done.")
  }).then(renderTab, fail)
}

// Take the settings (and orientation) of a compared or recommended design into the setup.
function apply(base, best, build) {
  for (const name of P.changedSettings(base, best)) if (best[name] != null) S.overrides[name] = best[name]
  if (build) S.build = build
  fillOverrides()
  fillBuild()
  $("tune").open = true
  changed()
  selectTab("result")
  announce("Settings applied. Analyze to confirm them.")
}

// ---- viewport ----------------------------------------------------------------------------------------

function setDisplay(name) {
  S.display = name
  const has = {surface: !!S.part, layers: !!S.toolpaths, cells: !!viewer.field}
  if (!has[name]) name = S.display = has.layers ? "layers" : "surface"
  for (const radio of $("display").querySelectorAll("input")) {
    radio.disabled = !has[radio.value]
    radio.checked = radio.value === name
  }
  viewer.display(name)
  const options = COLOURS[name].filter(([key]) => ["plain", "feature", "bond"].includes(key) && !(key === "bond" && name === "cells") || !!viewer.field)
  if (!options.some(([key]) => key === S.colour[name])) S.colour[name] = options[0][0]
  $("colour").replaceChildren(...options.map(([key, label]) => h("option", {value: key}, label)))
  $("colour").value = S.colour[name]
  $("rail").hidden = $("readout").hidden = name !== "layers"
  $("cutbar").hidden = name !== "cells"
  $("edges").hidden = name === "layers" || !viewer.field
  $("deform").hidden = !viewer.field
  if (!viewer.field) setDeform(false)
  if (name === "cells") {
    const count = viewer.bounds[1][2]
    $("cut").max = count
    $("cut").value = count
    cut()
  } else viewer.cut(1)
  if (name === "layers") viewer.layer(S.layer, single() ? "single" : "upto")
  else viewer.layer(null)
  closePop()
  paint()
}

function paint() {
  const name = S.display, key = S.colour[name]
  if (name === "layers") viewer.colorBy(key === "feature" ? "feature" : key === "bond" ? "bond" : "field")
  viewer.mode(key === "plain" || key === "feature" ? "model" : key, 2*S.target)
  legend(key)
  drawStrip()
  drawMarks()
}

function legend(key) {
  const box = $("legend")
  box.hidden = !S.part || key === "plain"
  if (box.hidden) return
  if (key === "feature") {
    box.replaceChildren(h("strong", {}, "Road type"), h("ul", {}, (S.toolpaths?.features || []).map(f =>
      h("li", {}, h("i", {style: `background:${FEATURE_COLORS[f]}`}), FEATURE_NAMES[f] || f))))
    return
  }
  const gradient = "linear-gradient(to right," + Array.from({length: 21}, (_, i) => color(i/20, key)).join(",") + ")"
  const [min, max] = viewer.range()
  let title, ticks
  if (key === "safety" || key === "interlayer") {
    title = key === "safety" ? "Safety factor" : "Safety between layers"
    ticks = [[0, "0"], [.5, "target " + S.target], [1, (viewer.capped ? "≥ " : "") + P.fmt(max, 3)]]
  } else if (key === "bond") {
    title = "Weld strength vs datasheet"
    ticks = [[0, "40 %"], [.75, "100 %"], [1, "120 %"]]
  } else {
    const unit = key === "displacement" ? " mm" : " MPa"
    title = COLOURS.cells.find(([k]) => k === key)?.[1] || "Stress"
    ticks = [[0, P.fmt(min, 2)], [.5, P.fmt((min+max)/2, 2)], [1, P.fmt(max, 2) + unit]]
  }
  box.replaceChildren(h("strong", {}, title), h("div", {class: "ramp", style: `background:${gradient}`}),
    h("div", {class: "ticks"}, ticks.map(([at, text]) => h("span", {style: `left:${at*100}%`}, text))))
}

// ---- layers ----------------------------------------------------------------------------------------------

const single = () => $("single").getAttribute("aria-pressed") === "true"
const bondOf = (layer, i) => layer.bond ?? S.slice?.thermal?.layers?.[i]?.bond

function setLayer(index) {
  if (!S.toolpaths) return
  const layers = S.toolpaths.layers
  S.layer = Math.max(0, Math.min(layers.length-1, Math.round(index)))
  $("layer").value = S.layer+1
  $("layerNow").textContent = S.layer+1
  const layer = layers[S.layer], heat = S.slice?.thermal?.layers?.[S.layer], bond = bondOf(layer, S.layer)
  $("layer").setAttribute("aria-valuetext", `Layer ${S.layer+1} of ${layers.length}, height ${layer.z.toFixed(2)} mm`
    + (bond == null ? "" : `, weld ${Math.round(bond*100)} percent`))
  if (S.display === "layers") viewer.layer(S.layer, single() ? "single" : "upto")
  const weakest = P.weakestLayer(S.slice?.thermal)
  const item = (label, value, flag) => h("div", {}, h("dt", {}, label), h("dd", {class: flag ? "weak" : null}, value))
  $("readout").replaceChildren(h("dl", {style: "display:contents"},
    item("Height", layer.z.toFixed(2) + " mm"), item("Layer time", P.duration(layer.time_s)), item("Fan", Math.round(layer.fan) + " %"),
    heat?.nozzle_c ? item("Nozzle", Math.round(heat.nozzle_c) + " °C") : null,
    bond == null ? null : item(weakest === S.layer ? "Weld (weakest)" : "Weld", S.layer ? Math.round(bond*100) + " %" : "on the plate", weakest === S.layer)))
  drawStrip()
}

// Weld strength of every layer, bottom to top: weak welds show as warm bands. Click to jump.
function drawStrip() {
  const canvas = $("strip")
  if (!S.toolpaths || $("rail").hidden) return
  const width = canvas.clientWidth, height = canvas.clientHeight, ratio = window.devicePixelRatio || 1
  if (!width || !height) return
  canvas.width = width*ratio
  canvas.height = height*ratio
  const ctx = canvas.getContext("2d")
  ctx.scale(ratio, ratio)
  const layers = S.toolpaths.layers, step = height/layers.length
  layers.forEach((layer, i) => {
    const bond = i ? bondOf(layer, i) : null
    ctx.fillStyle = bond == null ? "#8a94a3" : color((bond-.4)/.8, "bond")
    ctx.fillRect(0, height-(i+1)*step, width, step+.6)
  })
  const mark = (index, style, size) => {
    const y = height-(index+.5)*step
    ctx.fillStyle = style
    ctx.beginPath()
    ctx.moveTo(0, y-size)
    ctx.lineTo(size*1.4, y)
    ctx.lineTo(0, y+size)
    ctx.fill()
  }
  const result = S.analysis?.result
  if (result?.interlayer && !stale()) {
    const z = P.mul(S.R, result.critical_point_mm)[2], at = P.layerAt(layers, z)
    ctx.fillStyle = "#14171c"
    ctx.fillRect(0, height-(at+.5)*step-2, width, 4)
    ctx.fillStyle = "#fff"
    ctx.fillRect(0, height-(at+.5)*step-.75, width, 1.5)
  }
  mark(S.layer, "#14171c", 5)
  ctx.strokeStyle = "#fff"
  ctx.lineWidth = 1
  ctx.stroke()
}

let timer = null
function play(on) {
  clearInterval(timer)
  timer = null
  if (on && S.toolpaths) {
    const count = S.toolpaths.layers.length, stride = Math.max(1, Math.round(count/240))
    if (S.layer >= count-1) setLayer(0)
    timer = setInterval(() => {
      if (S.layer >= count-1 || S.display !== "layers") return play(false)
      setLayer(S.layer+stride)
    }, 40)
  }
  $("play").setAttribute("aria-label", timer ? "Pause" : "Play layers")
  $("play").title = timer ? "Pause" : "Play layers"
  $("playShape").setAttribute("d", timer ? "M7 4v16M17 4v16" : "M7 4l13 8-13 8z")
}

function showLayer(index, only = true) {
  if (!S.toolpaths) return
  S.chosen = true
  setDisplay("layers")
  $("single").setAttribute("aria-pressed", only)
  setLayer(index)
  announce(`Layer ${index+1} shown.`)
}

// The camera flies to the weak point; for a failure between layers that layer is shown on its own.
function showWeak(point, between) {
  const at = P.mul(S.R, point)
  if (S.toolpaths) {
    S.colour.layers = viewer.field ? "safety" : "bond"
    const index = P.layerAt(S.toolpaths.layers, at[2])
    showLayer(index, between)
  }
  viewer.focus(at, {zoom: 2.4})
  if (window.innerWidth < 1100) $("stage").scrollIntoView({behavior: "smooth"})
}

function cut() {
  const count = +$("cut").max, value = +$("cut").value
  viewer.cut(value/count)
  if (viewer.field) $("depth").textContent = (viewer.field.origin[2] + value*viewer.field.spacing[2]).toFixed(1) + " mm"
}

function setDeform(on) {
  $("deform").setAttribute("aria-pressed", on)
  const size = S.part ? Math.max(...S.part.size) : 0
  const moved = S.analysis?.result.displacement_mm
  const factor = on && moved > 0 ? Math.max(1, Math.round(size*.07/moved)) : 0
  $("deform").title = factor ? `Movement drawn ${factor} times larger` : "Exaggerate movement"
  viewer.deform(factor)
  if (factor) announce(`Movement drawn ${factor} times larger.`)
}

// ---- supports and loads on the part ------------------------------------------------------------------------

function faceData(face) {
  if (!S.faces.has(face)) S.faces.set(face, P.faceTriangles(S.triangles || [], face, S.part.min, S.part.max))
  return S.faces.get(face)
}
const holeCenter = i => P.mul(S.R, S.part.holes[i].center)

function drawMarks() {
  if (!S.part) return
  const items = [], tints = [], roles = new Map()
  const fill = ["plain", "feature"].includes(S.colour[S.display])
  const tint = (face, color) => tints.push({points: P.rotatePoints(S.R, faceData(face).points), normal: P.mul(S.R, P.vec(face)), color, fill})
  const mark = (kind, face, dir) => items.push({kind, center: P.mul(S.R, faceData(face).center), dir})
  for (const s of S.supports) {
    if (s.type === "screw") { roles.set(s.hole, "fixed"); items.push({kind: "fixed", center: holeCenter(s.hole)}) }
    else { tint(s.face, "#1f5fbf"); mark(s.type === "table" ? "table" : "fixed", s.face) }
  }
  for (const load of S.cases[S.active]?.loads || []) {
    const dir = P.mul(S.R, load.dir)
    if (load.type === "hole") {
      if (!roles.has(load.hole)) roles.set(load.hole, "load")
      items.push({kind: "force", center: holeCenter(load.hole), dir})
    } else {
      tint(load.face, "#d9480f")
      mark(load.type === "torque" ? "torque" : "force", load.face, dir)
    }
  }
  const hover = S.hover
  if (hover?.face) tint(hover.face, "#7c3aed")
  if (hover?.hole != null) roles.set(hover.hole, "load")
  viewer.patches(tints)
  viewer.conditions(items)
  viewer.holes((S.part.holes || []).map((hole, i) => ({
    ...hole, id: i, center: holeCenter(i), axis: P.mul(S.R, hole.axis), role: roles.get(i), label: String(i+1),
  })))
}

const faceTitle = face => `${P.faceWord(face, S.R)} face`
const holeSize = i => `Ø${P.fmt(2*S.part.holes[i].radius, 2)} mm`
const axisDir = (word) => P.tmul(S.R, P.vec(WAYS.find(([, w]) => w === word)[0])).map(v => +v.toFixed(6) + 0)

function addSupport(type, where) {
  const support = type === "screw" ? {type, hole: where, head_diameter: null, clamp_length: null, head: "one_sided", shank: "radial"}
    : type === "table" ? {type, face: where, bonded: false} : {type, face: where}
  if (!S.supports.some(s => s.type === type && (s.hole === where || s.face === where))) S.supports.push(support)
  renderSupports()
  changed()
  announce(type === "screw" ? `Screw added in hole ${where+1}.` : `${type === "table" ? "Resting" : "Clamp"} added on ${faceTitle(where)}.`)
}

function addLoad(type, where) {
  const caseNow = S.cases[S.active]
  const load = type === "torque" ? {type, face: where, amount: 1, dir: P.vec(where)}
    : {type, [type]: where, amount: 20, unit: "N", dir: axisDir("Down")}
  caseNow.loads.push(load)
  renderCases()
  changed()
  announce(`Load added to ${caseNow.name}.`)
}

// ---- popover ------------------------------------------------------------------------------------------------

function closePop(focus) {
  if ($("pop").hidden) return
  $("pop").hidden = true
  viewer.probe = null
  viewer.draw()
  if (focus) $("canvas").focus()
}

function openPop(event, title, lines, actions) {
  const pop = $("pop"), stage = $("stage").getBoundingClientRect()
  pop.replaceChildren(
    h("button", {type: "button", class: "close", "aria-label": "Close", onclick: () => closePop(true)}, "×"),
    h("h3", {}, title), ...lines.map(t => h("p", {}, t)),
    h("div", {class: "acts"}, actions.map(([label, act, primary]) =>
      h("button", {type: "button", class: primary ? "primary" : null, onclick: () => { closePop(true); act() }}, label))))
  pop.hidden = false
  const x = event.clientX-stage.left+12, y = event.clientY-stage.top+12
  pop.style.left = Math.max(8, Math.min(x, stage.width-pop.offsetWidth-8)) + "px"
  pop.style.top = Math.max(8, Math.min(y, stage.height-pop.offsetHeight-8)) + "px"
  pop.querySelector(".acts button, .close").focus({preventScroll: true})
}

viewer.onHole = (hole, event) => {
  if (!S.part) return
  const i = hole.id, screwed = S.supports.some(s => s.type === "screw" && s.hole === i)
  openPop(event, `Hole ${i+1}`, [`${holeSize(i)}, ${P.fmt(S.part.holes[i].length, 3)} mm long`], [
    ...(screwed ? [] : [["Screw it down", () => addSupport("screw", i), true]]),
    ["Load this hole", () => addLoad("hole", i), screwed],
  ])
}

viewer.onPick = (hit, event) => {
  if (!S.part) return
  const face = P.faceAt(P.tmul(S.R, hit.point), P.tmul(S.R, hit.normal), S.part.min, S.part.max, hit.layer != null)
  const lines = []
  if (hit.layer != null) lines.push(`Layer ${hit.layer+1}, ${P.fmt(S.toolpaths.layers[hit.layer].z, 3)} mm high`)
  if (hit.cell && viewer.field && !stale()) {
    const c = hit.cell
    lines.push(`Safety ${P.fmt(c[3], 3)} · stress ${P.fmt(c[7], 3)} MPa`, `Moves ${P.fmt(Math.hypot(c[4], c[5], c[6]), 2)} mm`)
    viewer.probe = c
    viewer.draw()
  }
  openPop(event, face ? faceTitle(face) : "This spot", face ? lines : [...lines, "Supports and loads go on the six outer faces or on holes."], face ? [
    ["Clamp", () => addSupport("face", face), !S.supports.length],
    ["Rest on surface", () => addSupport("table", face)],
    ["Push or pull", () => addLoad("face", face), !!S.supports.length],
    ["Twist", () => addLoad("torque", face)],
  ] : [])
}

// ---- setup rail ---------------------------------------------------------------------------------------------

const hoverProps = target => {
  const set = value => () => { S.hover = value; drawMarks() }
  return {onpointerenter: set(target), onpointerleave: set(null), onfocusin: set(target), onfocusout: set(null)}
}
const removeButton = (label, onclick) => h("button", {type: "button", class: "remove", "aria-label": label, title: label, onclick}, "×")
const itemHead = (dot, title, sub, remove) => h("div", {class: "item-head"}, h("span", {class: "dot " + dot, "aria-hidden": "true"}),
  h("strong", {}, title, h("small", {}, sub)), remove)
const options = list => list.map(([value, label]) => h("option", {value}, label))
const numberOrNull = e => e.target.value === "" ? null : +e.target.value

function renderSupports() {
  $("supports").replaceChildren(...S.supports.map((s, i) => {
    const drop = removeButton("Remove support", () => { S.supports.splice(i, 1); S.hover = null; renderSupports(); changed(); $("addSupport").focus() })
    if (s.type === "screw") {
      const field = (key, label, hint) => h("label", {}, label, h("input", {type: "number", min: "0", step: ".1", placeholder: hint, value: s[key] ?? "",
        oninput: e => { s[key] = numberOrNull(e); changed() }}))
      const pick = (key, label, list) => h("label", {}, label, h("select", {value: s[key], onchange: e => { s[key] = e.target.value; changed() }}, options(list)))
      return h("li", {class: "item", ...hoverProps({hole: s.hole})},
        itemHead("", `Screw in hole ${s.hole+1}`, holeSize(s.hole), drop),
        h("details", {}, h("summary", {}, "Screw head and fit"), h("div", {class: "pair"},
          field("head_diameter", "Head or washer (mm)", "automatic"), field("clamp_length", "Clamped length (mm)", "whole hole"),
          pick("head", "Head", [["one_sided", "Presses only"], ["bonded", "Holds both ways"], ["none", "No head"]]),
          pick("shank", "Shank", [["radial", "Touches the hole"], ["lateral", "Holds sideways"]]))))
    }
    const table = s.type === "table"
    return h("li", {class: "item", ...hoverProps({face: s.face})},
      itemHead("", table ? "Rests on a surface" : "Clamped", `${faceTitle(s.face)} (CAD ${P.minus(s.face)})${table ? "" : ", held all ways"}`, drop),
      table ? h("label", {class: "check"}, h("input", {type: "checkbox", checked: s.bonded || null, onchange: e => { s.bonded = e.target.checked; changed() }}), "Glued down (cannot lift)") : null)
  }))
  const used = new Set(S.supports.map(s => s.type === "screw" ? "screw:" + s.hole : s.type + ":" + s.face))
  const group = (label, list) => list.length ? h("optgroup", {label}, options(list.filter(([value]) => !used.has(value)))) : null
  $("addSupport").replaceChildren(h("option", {value: ""}, "Add a support…"),
    ...[group("Screw through a hole", (S.part?.holes || []).map((_, i) => [`screw:${i}`, `Hole ${i+1} (${holeSize(i)})`])),
      group("Clamp a face", P.FACES.map(f => [`face:${f}`, S.part ? faceTitle(f) : f])),
      group("Rest a face on a surface", P.FACES.map(f => [`table:${f}`, S.part ? faceTitle(f) : f]))].filter(Boolean))
  $("addSupport").value = ""
  $("addSupport").disabled = !S.part
}

function vectorInputs(load) {
  return h("div", {class: "vector", role: "group", "aria-label": "Direction vector in the CAD frame"}, [0, 1, 2].map(k =>
    h("label", {}, "CAD " + "XYZ"[k], h("input", {type: "number", step: "any", value: load.dir[k], oninput: e => { load.dir[k] = +e.target.value || 0; changed() }}))))
}

function loadItem(load, caseIndex, i) {
  const caseNow = S.cases[caseIndex]
  const drop = removeButton("Remove load", () => { caseNow.loads.splice(i, 1); renderCases(); changed() })
  const torque = load.type === "torque"
  const where = load.type === "hole" ? `Hole ${load.hole+1} (${holeSize(load.hole)})` : `${faceTitle(load.face)} (CAD ${P.minus(load.face)})`
  const amount = h("input", {type: "number", min: "0", step: "any", value: load.amount, "aria-label": torque ? "Torque in newton metres" : "Force",
    oninput: e => { load.amount = +e.target.value; changed() }})
  const unit = torque ? h("span", {class: "note", style: "align-self:center"}, "N·m")
    : h("select", {"aria-label": "Force unit", value: load.unit, onchange: e => { load.unit = e.target.value; changed() }}, options([["N", "N"], ["kg", "kg"]]))
  // Buttons are named after the screen; the stored vector is in the part's own frame.
  const buttons = WAYS.map(([face, word]) => {
    const dir = torque ? P.vec(face) : axisDir(word)
    const pressed = dir.every((v, k) => Math.abs(v-load.dir[k]) < 1e-3)
    return h("button", {type: "button", "aria-pressed": String(pressed), "aria-label": torque ? `Turn about CAD ${P.minus(face)}` : word,
      onclick: e => {
        load.dir = dir
        e.currentTarget.parentElement.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === e.currentTarget)))
        renderVector()
        changed()
      }}, torque ? "about" : word, h("small", {}, torque ? P.minus(face) : P.minus(P.faceOf(dir))))
  })
  const holder = h("div", {})
  const renderVector = () => { if (holder.firstChild) holder.replaceChildren(vectorInputs(load)) }
  const free = h("details", {open: P.dirWord(load.dir, S.R) === "Custom" || null,
    ontoggle: e => holder.replaceChildren(...(e.target.open ? [vectorInputs(load)] : []))},
  h("summary", {}, torque ? "Other axis" : "Other direction"), holder)
  if (free.open) holder.replaceChildren(vectorInputs(load))
  return h("div", {class: "item", ...hoverProps(load.type === "hole" ? {hole: load.hole} : {face: load.face})},
    itemHead("load", torque ? "Twist" : "Push or pull", where, drop),
    h("div", {class: "amount"}, amount, unit),
    h("div", {class: "axes", role: "group", "aria-label": torque ? "Axis of rotation" : "Direction"}, buttons),
    torque ? h("p", {class: "note"}, "Turns by the right-hand rule around the arrow.") : null,
    free)
}

function renderCases() {
  $("cases").replaceChildren(...S.cases.map((c, n) => {
    const holes = (S.part?.holes || []).map((_, i) => [`hole:${i}`, `Hole ${i+1} (${holeSize(i)})`])
    const add = h("select", {class: "add", "aria-label": `Add a load to ${c.name}`, disabled: !S.part || null,
      onchange: e => {
        const [type, where] = e.target.value.split(":")
        S.active = n
        addLoad(type, type === "hole" ? +where : where)
      }},
    h("option", {value: ""}, "Add a load…"),
    holes.length ? h("optgroup", {label: "Push or pull a hole"}, options(holes)) : null,
    h("optgroup", {label: "Push or pull a face"}, options(P.FACES.map(f => [`face:${f}`, S.part ? faceTitle(f) : f]))),
    h("optgroup", {label: "Twist a face"}, options(P.FACES.map(f => [`torque:${f}`, S.part ? faceTitle(f) : f]))))
    const repeat = h("label", {class: "check"}, h("input", {type: "checkbox", checked: c.repeat || null,
      onchange: e => { c.repeat = e.target.checked; renderCases(); changed() }}), "Repeats (fatigue)")
    return h("div", {class: "case", onfocusin: () => { if (S.active !== n) { S.active = n; drawMarks() } }},
      S.cases.length > 1 || c.loads.length ? h("div", {class: "case-head"},
        h("input", {type: "text", value: c.name, "aria-label": "Name of this load case", maxlength: "60", oninput: e => { c.name = e.target.value; changed() }}),
        S.cases.length > 1 ? removeButton("Remove load case " + c.name, () => { S.cases.splice(n, 1); S.active = 0; renderCases(); changed(); $("addCase").focus() }) : null) : null,
      c.loads.map((load, i) => loadItem(load, n, i)),
      add,
      c.loads.length ? repeat : null,
      c.loads.length && c.repeat ? h("div", {class: "pair"},
        h("label", {}, "How many times", h("input", {type: "number", min: "1", step: "1000", value: c.cycles, oninput: e => { c.cycles = +e.target.value; changed() }})),
        h("label", {}, "Each time", h("select", {value: c.reversed ? "1" : "0", onchange: e => { c.reversed = e.target.value === "1"; changed() }},
          options([["0", "On and off"], ["1", "Back and forth"]])))) : null)
  }))
}

function fillBuild() {
  const faces = [["Z+", "Top of the model (as drawn)"], ["Z-", "Bottom of the model"], ["X+", "CAD X+ side"], ["X-", "CAD X− side"], ["Y+", "CAD Y+ side"], ["Y-", "CAD Y− side"]]
  const current = P.faceOf(S.build), tilted = !S.build.some(v => Math.abs(v) > .999)
  $("build").replaceChildren(...options(faces), ...(tilted ? [h("option", {value: "tilted"}, "Tilted (from the search)")] : []))
  $("build").value = tilted ? "tilted" : current
}

function fillOverrides() {
  for (const key of OVERRIDES) {
    const value = S.overrides[key], input = $("o_" + key)
    input.value = value == null ? "" : key === "sparse_infill_density" ? Math.round(value*100) : value
  }
}

function footnote() {
  const slicing = S.slice?.slicing
  const source = {bambu: "Layers sliced by Bambu Studio", file: `Layers from ${S.gcodeName || "your file"}`, nominal: "Nominal layers: Bambu Studio not found, roads are approximate"}
  $("sliceNote").textContent = slicing ? `${source[slicing.source] || slicing.source} · ${slicing.layers} layers` : ""
  $("partMeta").textContent = S.part ? S.part.size.map(v => P.fmt(v, 3)).join(" × ") + " mm" + (S.gcodeName ? " · own G-code" : "") : ""
}

// ---- results panel ----------------------------------------------------------------------------------------------

const actions = {
  analyze, compare, optimize, showWeak, apply, showLayer,
  key: resultKey,
  variants: list => { S.variants = list; renderTab() },
  save: () => saveReport(S, stale()),
  print: () => {
    const dark = viewer.dark
    viewer.dark = false
    const picture = viewer.snapshot()
    viewer.theme(dark)
    printReport(S, picture, stale())
  },
  preset: key => download(`3d-print-fem-${key}-preset.json`, S.optimize.presets[key]),
}

let tab = "result"
function renderTab() {
  const view = {S, stale: stale(), busy: pending > 0, reason: reason(), actions}
  const render = tab === "result" ? renderResult : tab === "compare" ? renderCompare : renderImprove
  render($("p-" + tab), view)
}

// Do not rebuild a tab under the user's cursor while they type into it.
function renderPanel() {
  const panel = $("p-" + tab)
  if (panel.contains(document.activeElement) && document.activeElement.matches("input")) return
  const open = [...panel.querySelectorAll("details")].map(d => d.open), top = panel.scrollTop
  renderTab()
  panel.querySelectorAll("details").forEach((d, i) => { d.open = !!open[i] })
  panel.scrollTop = top
}

function selectTab(name) {
  tab = name
  for (const key of ["result", "compare", "improve"]) {
    const on = key === name
    $("tab-" + key).setAttribute("aria-selected", on)
    $("tab-" + key).tabIndex = on ? 0 : -1
    $("p-" + key).hidden = !on
  }
  $("main").classList.toggle("wide", name !== "result")
  renderTab()
}

function updateRun() {
  const why = reason()
  $("run").disabled = !!why || pending > 0
  $("why").textContent = why || (stale() ? "Setup changed since the last result." : "")
  $("why").classList.toggle("blocked", !why && stale())
  $("gcode").disabled = !S.part
}

function materialNote() {
  const ready = S.profiles.supported.includes($("filament").value)
  $("materialNote").textContent = S.custom ? `Measured data: ${S.customName}` : ready ? "Strength values are estimates from the data sheet." : "No strength data for this filament: load a material file."
  $("material").textContent = S.custom ? "Remove material data" : "Load material data…"
}

function changed() {
  updateRun()
  drawMarks()
  renderPanel()
  drawStrip()
  if (S.part) scheduleSlice(900)
}

// ---- opening ----------------------------------------------------------------------------------------------------

async function profileList() {
  S.profiles = await api("profiles?printer=" + encodeURIComponent($("printer").value))
  const {filaments, processes, supported, default_filament, default_process} = S.profiles
  const pick = (id, list, preferred) => {
    const keep = $(id).value
    $(id).replaceChildren(...list.map(v => h("option", {value: v}, v)))
    $(id).value = list.includes(keep) ? keep : list.includes(preferred) ? preferred : list[0]
  }
  pick("filament", filaments, supported.includes(default_filament) ? default_filament : supported[0])
  pick("process", processes, default_process)
  materialNote()
}

async function exampleProfiles(wanted) {
  for (const id of ["printer", "filament", "process"]) {
    if ([...$(id).options].some(o => o.value === wanted[id])) $(id).value = wanted[id]
    if (id === "printer") await profileList()
  }
  materialNote()
}

async function openPart(file) {
  cancel()
  $("alert").hidden = true
  let part, surface
  try {
    part = file ? await api("upload?name=" + encodeURIComponent(file.name), file) : await api("demo")
    surface = await api("surface?model=" + encodeURIComponent(part.model))
    if (!file && !$("printer").dataset.chosen) await exampleProfiles(part.request)
  } catch (error) {
    fail(error)
    $("empty").hidden = !!S.part
    return
  }
  play(false)
  closePop()
  Object.assign(S, blank(), {part: {...part, holes: part.holes || [], name: file?.name || "Example part", file}, chosen: false, display: "surface", build: [0, 0, 1], overrides: {}})
  S.triangles = P.decodeFloats(surface.triangles)
  S.colour = {surface: "plain", layers: "feature", cells: "safety"}
  viewer.show(null)
  viewer.surface(S.triangles)
  viewer.focus(null)
  viewer.view("iso")
  $("view").value = "iso"
  $("single").setAttribute("aria-pressed", "false")
  $("empty").hidden = true
  $("partName").textContent = S.part.name
  if (!file) {
    S.supports = part.request.supports
    S.cases = part.request.cases.map(P.uiCase)
  }
  fillOverrides()
  fillBuild()
  renderSupports()
  renderCases()
  setDisplay("surface")
  footnote()
  selectTab("result")
  updateRun()
  drawMarks()
  announce(`${S.part.name} opened.`)
  const sliced = sliceNow()
  if (!file) { await sliced; if (S.part?.model === part.model && S.slice) analyze() }
}

// ---- events -------------------------------------------------------------------------------------------------------

$("open").onclick = $("emptyOpen").onclick = () => $("upload").click()
$("upload").onchange = () => {
  const file = $("upload").files[0]
  $("upload").value = ""
  if (file) openPart(file)
}
$("demo").onclick = () => openPart()
$("gcode").onclick = () => $("gcodeFile").click()
$("gcodeFile").onchange = () => {
  const file = $("gcodeFile").files[0]
  $("gcodeFile").value = ""
  if (!file || !S.part) return
  run("Reading your G-code…", async () => {
    await api(`gcode?name=${encodeURIComponent(file.name)}&model=${encodeURIComponent(S.part.model)}`, file)
    S.gcodeName = file.name
    S.sliceFailed = null
  }).then(() => { footnote(); changed(); sliceNow() }, fail)
}
$("printer").onchange = () => {
  $("printer").dataset.chosen = "1"
  localStorage.setItem("printer", $("printer").value)
  profileList().then(changed, fail)
}
$("filament").onchange = () => { materialNote(); changed() }
$("process").onchange = changed
$("build").onchange = () => {
  if ($("build").value === "tilted") return
  S.build = P.vec($("build").value)
  S.R = IDENTITY
  renderSupports()
  renderCases()
  changed()
}
$("quality").onchange = changed
$("target").oninput = () => {
  const value = +$("target").value
  if (!(value >= 1)) return
  S.target = value
  paint()
  updateRun()
  renderPanel()
}
for (const key of OVERRIDES) {
  $("o_" + key).oninput = () => {
    const input = $("o_" + key), text = input.value
    if (text === "" || !input.checkValidity() && input.type === "number" && !input.validity.stepMismatch) delete S.overrides[key]
    else if (key === "sparse_infill_pattern") S.overrides[key] = text
    else S.overrides[key] = key === "sparse_infill_density" ? +text/100 : key === "wall_loops" ? Math.round(+text) : +text
    changed()
  }
}
$("o_sparse_infill_pattern").replaceChildren(h("option", {value: ""}, "from profile"), ...PATTERNS.map(v => h("option", {value: v}, v)))
$("material").onclick = () => {
  if (!S.custom) return $("materialFile").click()
  S.custom = null
  materialNote()
  changed()
}
$("materialFile").onchange = async () => {
  const file = $("materialFile").files[0]
  $("materialFile").value = ""
  if (!file) return
  try {
    const data = JSON.parse(await file.text())
    if (!data || Array.isArray(data) || typeof data !== "object") throw Error()
    S.custom = data
    S.customName = file.name
    S.sliceFailed = null
    materialNote()
    changed()
  } catch { fail(Error("That is not a material file: expected a JSON object keyed by filament.")) }
}
$("addSupport").onchange = () => {
  const [type, where] = $("addSupport").value.split(":")
  addSupport(type, type === "screw" ? +where : where)
}
$("addCase").onclick = () => {
  S.cases.push(newCase(S.cases.length+1))
  S.active = S.cases.length-1
  renderCases()
  changed()
  $("cases").lastElementChild.querySelector("select.add").focus()
}
$("run").onclick = analyze
$("cancel").onclick = cancel
$("dismiss").onclick = () => { $("alert").hidden = true }

for (const radio of $("display").querySelectorAll("input"))
  radio.onchange = () => { S.chosen = true; play(false); setDisplay(radio.value) }
$("colour").onchange = () => { S.colour[S.display] = $("colour").value; paint() }
$("view").onchange = () => viewer.view($("view").value)
$("fit").onclick = () => { viewer.focus(null); viewer.fit() }
$("edges").onclick = () => {
  const on = $("edges").getAttribute("aria-pressed") !== "true"
  $("edges").setAttribute("aria-pressed", on)
  viewer.mesh(on)
}
$("deform").onclick = () => setDeform($("deform").getAttribute("aria-pressed") !== "true")
$("cut").oninput = cut
$("layer").oninput = () => { play(false); setLayer($("layer").value-1) }
$("play").onclick = () => play(!timer)
$("single").onclick = () => { $("single").setAttribute("aria-pressed", !single()); setLayer(S.layer) }
$("weakest").onclick = () => {
  const i = P.weakestLayer(S.slice?.thermal)
  if (i != null) { play(false); showLayer(i) }
}
$("strip").onclick = e => {
  const box = $("strip").getBoundingClientRect()
  play(false)
  setLayer(Math.floor((box.bottom-e.clientY)/box.height*S.toolpaths.layers.length))
}
new ResizeObserver(drawStrip).observe($("strip"))

// Up and down step through the layers, also while the 3D view has the focus.
window.addEventListener("keydown", e => {
  if (e.key === "Escape") { closePop(true); $("alert").hidden = true; return }
  if (S.display !== "layers" || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
  if (e.target !== document.body && e.target !== $("canvas")) return
  const step = {ArrowUp: 1, ArrowDown: -1, PageUp: 10, PageDown: -10}[e.key]
  if (!step) return
  e.preventDefault()
  e.stopPropagation()
  play(false)
  setLayer(S.layer+step)
}, true)

for (const name of ["result", "compare", "improve"]) $("tab-" + name).onclick = () => selectTab(name)
document.querySelector("[role=tablist]").addEventListener("keydown", e => {
  const names = ["result", "compare", "improve"], step = {ArrowRight: 1, ArrowLeft: -1}[e.key]
  if (!step) return
  const next = names[(names.indexOf(tab)+step+3)%3]
  selectTab(next)
  $("tab-" + next).focus()
})

const scheme = window.matchMedia("(prefers-color-scheme: dark)")
viewer.theme(scheme.matches)
scheme.addEventListener("change", () => { viewer.theme(scheme.matches); paint() })

async function start() {
  const data = await api("catalog")
  S.version = data.version
  $("printer").replaceChildren(...data.printers.map(v => h("option", {value: v}, v)))
  const preferred = [data.preferred, localStorage.getItem("printer")].find(p => data.printers.includes(p))
  if (preferred) { $("printer").value = preferred; $("printer").dataset.chosen = "1" }
  await profileList()
  await openPart()
}
renderSupports()
renderCases()
setDisplay("surface")
selectTab("result")
updateRun()
start().catch(error => { fail(error); $("empty").hidden = false })
