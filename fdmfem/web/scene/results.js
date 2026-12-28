// The right-hand panel: result, comparison and optimizer. Each render rebuilds one tab from the state.
import {h} from "./dom.js"
import * as P from "./plain.js"

const ICONS = {holds: "M4 12l5 5L20 6", marginal: "M12 3l10 18H2zM12 10v4m0 3v.5", breaks: "M6 6l12 12M18 6 6 18"}
const WORDS = {holds: "Holds", marginal: "Marginal", breaks: "Breaks"}
const LEVELS = {low: ["good", "holds"], moderate: ["warn", "marginal"], high: ["bad", "breaks"]}
const icon = d => h("svg:svg", {viewBox: "0 0 24 24", "aria-hidden": "true"}, h("svg:path", {d}))
const chip = (tone, name, text) => h("span", {class: "chip " + tone}, icon(ICONS[name]), text)
const verdictChip = kind => chip({holds: "good", marginal: "warn", breaks: "bad"}[kind], kind, WORDS[kind])
const riskChip = level => chip(...(LEVELS[level] || LEVELS.moderate), level)
const button = (text, onclick, attrs = {}) => h("button", {type: "button", onclick, ...attrs}, text)
const callout = (text, ...more) => h("div", {class: "callout"}, icon(ICONS.marginal), h("p", {}, text), more)
const stat = (label, value) => h("div", {}, h("dt", {}, label), h("dd", {}, value))
const percent = x => x == null ? "\u2013" : Math.round(x*100) + " %"
const grams = x => x == null ? "\u2013" : P.fmt(x, 3) + " g"
const safetyText = x => x == null || x > 99 ? "> 99" : x.toFixed(2)

export function thermalCard(thermal, actions) {
  const risk = thermal?.risk
  if (!risk) return null
  const weakest = P.weakestLayer(thermal)
  const at = Math.min(100, Math.max(1, risk.energy_ratio/.8*100))
  return h("section", {class: "block", "aria-label": "Delamination risk"},
    h("div", {class: "row-head"}, h("h4", {}, "Delamination risk"), riskChip(risk.level)),
    h("div", {class: "meter", role: "meter", "aria-label": "Delamination energy ratio", "aria-valuemin": "0", "aria-valuemax": "0.8",
      "aria-valuenow": risk.energy_ratio.toFixed(2)}, h("i", {style: `left:${at}%`})),
    h("p", {class: "note"}, `Shrinkage stores ${percent(risk.energy_ratio)} of the energy that would open a crack between layers `
      + "(moderate from 20 %, high from 50 %)."),
    risk.drivers?.length && risk.level !== "low" ? [h("p", {class: "note"}, "Driven mostly by:"),
      h("ul", {class: "drivers"}, risk.drivers.map(d => h("li", {}, d)))] : null,
    weakest == null ? null : h("p", {}, `Weakest weld: layer ${weakest+1}, ${percent(thermal.bond_min)} of datasheet strength between layers. `,
      actions.showLayer && button("Show layer", () => actions.showLayer(weakest), {class: "link"})),
    h("p", {class: "note"}, `Average weld ${percent(thermal.bond_mean)}. Locked-in tension between layers up to ${P.fmt(thermal.residual_max_mpa, 2)} MPa.`))
}

export function renderResult(el, {S, stale, busy, reason, actions}) {
  const parts = []
  const run = S.analysis, result = run?.result
  if (S.failure) parts.push(h("div", {class: "callout", role: "alert"}, icon(ICONS.breaks),
    h("div", {class: "stack"}, h("p", {}, "The analysis stopped: " + S.failure), button("Try again", actions.analyze, {disabled: !!reason || busy}))))
  if (!result) {
    const loaded = S.cases.some(c => c.loads.length)
    parts.push(h("div", {class: "empty-note"},
      h("h3", {}, S.part ? "No result yet" : "Open a part"),
      h("ol", {},
        h("li", {class: S.supports.length ? "done" : null}, "Hold it: click a face or a hole and choose a support."),
        h("li", {class: loaded ? "done" : null}, "Load it: click where the force goes and give an amount."),
        h("li", {}, "Press Analyze strength."))))
    if (S.slice) parts.push(h("dl", {class: "stats"}, stat("Layers", String(S.slice.slicing?.layers ?? "\u2013")),
      stat("Mass", grams(S.slice.mass_g)), stat("Print time", P.duration(S.slice.print_time_s))),
    thermalCard(S.slice.thermal, actions))
    return el.replaceChildren(...parts.filter(Boolean))
  }

  if (stale) parts.push(h("div", {class: "callout stale"}, h("p", {}, "The setup changed. These numbers are for the previous one."),
    button("Analyze again", actions.analyze, {disabled: !!reason || busy})))
  const target = +S.target
  const kind = P.verdict(result.safety_factor, result.safety_range, target)
  const governing = result.cases[result.governing] || result.cases[0]
  const input = run.body.cases[result.governing]
  const force = input ? input.loads.reduce((s, l) => s + Math.hypot(...(l.force_n || [0, 0, 0])), 0) : 0
  const [low, high] = result.safety_range || []
  const body = h("div", {class: "stack" + (stale ? " stale-body" : ""), style: "gap:14px"},
    h("section", {class: "verdict " + kind, "aria-label": "Verdict"},
      h("h3", {}, icon(ICONS[kind]), WORDS[kind]),
      h("div", {class: "hero"}, h("b", {}, safetyText(result.safety_factor)),
        h("span", {}, "safety factor", h("br"), low == null ? "one mesh" : `${safetyText(low)} to ${safetyText(high)} on two meshes`,
          h("br"), `target ${target}`)),
      governing?.break_load && h("p", {class: "breaks-at"}, "Breaks at about ", h("b", {}, governing.break_load),
        force ? [" \u00b7 you load it with ", h("b", {}, P.fmt(force, 3) + " N")] : null),
      governing?.cycles_to_failure != null && h("p", {class: "breaks-at"}, "Survives about ", h("b", {}, P.fmt(governing.cycles_to_failure, 2)),
        " repeats", input?.cycles ? `; you need ${P.fmt(input.cycles, 3)}` : "", "."),
      result.cases.length > 1 && h("p", {class: "note"}, `Worst case: ${governing.name}`)),
    result.reliable === false && callout(`Not reliable: the two meshes disagree by ${Math.round(result.spread_pct)} %. `
      + "Treat the number as rough and set Detail to Fine."),
    h("section", {class: "block"}, h("h4", {}, "Where and why"),
      h("p", {}, result.explanation),
      h("ul", {class: "tags"}, h("li", {}, result.mode), h("li", {}, result.interlayer ? "between layers" : "through the layers"),
        result.phase && h("li", {}, "in the " + result.phase),
        h("li", {}, `between layers: safety ${safetyText(result.interlayer_safety_factor)}`)),
      h("div", {class: "buttons"}, button("Show weak point", () => actions.showWeak(result.critical_point_mm, result.interlayer), {class: "primary big", disabled: stale}))),
    h("dl", {class: "stats"}, stat("Moves at most", P.fmt(result.displacement_mm, 2) + " mm"), stat("Mass", grams(result.mass_g)),
      stat("Print time", P.duration(result.print_time_s)), stat("Support material", grams(result.support_g))),
    thermalCard(run.thermal, actions),
    result.cases.length > 1 && h("section", {class: "block"}, h("h4", {}, "Load cases"), h("div", {class: "table-wrap"}, h("table", {},
      h("thead", {}, h("tr", {}, ["Case", "Safety", "Breaks at", "Repeats", ""].map(t => h("th", {scope: "col"}, t)))),
      h("tbody", {}, result.cases.map(c => h("tr", {}, h("th", {scope: "row"}, c.name, h("br"), h("small", {}, c.mode)),
        h("td", {}, safetyText(c.safety_factor)), h("td", {}, c.break_load ?? "\u2013"),
        h("td", {}, c.cycles_to_failure == null ? "\u2013" : P.fmt(c.cycles_to_failure, 2)),
        h("td", {}, button("Show", () => actions.showWeak(c.critical_point_mm, /delam|interlayer/i.test(c.mode)), {class: "link", disabled: stale, "aria-label": "Show weak point of " + c.name})))))))),
    (run.warnings?.length || run.info?.length) && h("section", {class: "block"}, h("h4", {}, "Notes"),
      run.warnings?.map(w => callout(w)),
      run.info?.length ? h("details", {}, h("summary", {}, "Assumptions and details"), h("ul", {class: "drivers"}, run.info.map(t => h("li", {}, t)))) : null),
    h("section", {class: "block"}, h("h4", {}, "Report"), h("div", {class: "buttons"},
      button("Save report (JSON)", actions.save), button("Printable report", actions.print))))
  parts.push(body)
  el.replaceChildren(...parts)
}

// ---- compare -------------------------------------------------------------------------------------

export const VARIANT_FIELDS = [["wall_loops", "Walls", 1], ["sparse_infill_density", "Infill %", 100],
  ["nozzle_temperature", "Nozzle °C", 1], ["layer_height", "Layer mm", 1]]
const QUICK = [["2 more walls", "wall_loops", s => (s.wall_loops ?? 2) + 2], ["40 % infill", "sparse_infill_density", () => 40],
  ["10 °C hotter", "nozzle_temperature", s => (s.nozzle_temperature ?? 250) + 10], ["0.16 mm layers", "layer_height", () => .16]]

export function renderCompare(el, {S, stale, busy, reason, actions}) {
  const current = S.compare?.rows[0]?.settings || S.analysis?.settings || {}
  const letter = i => String.fromCharCode(65+i)
  const cards = S.variants.map((variant, i) => h("fieldset", {class: "variant"},
    h("legend", {class: "sr"}, "Variant " + letter(i)),
    h("div", {class: "row-head"}, h("h3", {"aria-hidden": "true"}, "Variant " + letter(i)),
      S.variants.length > 1 && button("Remove", () => actions.variants(S.variants.filter((_, j) => j !== i)), {class: "link", "aria-label": "Remove variant " + letter(i)})),
    h("div", {class: "fields"}, VARIANT_FIELDS.map(([key, label]) => h("label", {}, label,
      h("input", {type: "number", step: key === "layer_height" ? ".01" : "1", min: "0", value: variant[key] ?? "", placeholder: "same",
        oninput: e => { variant[key] = e.target.value === "" ? undefined : +e.target.value }}))))))
  const add = (key, value) => {
    const list = S.variants.map(v => ({...v})), free = list.findIndex(v => !Object.values(v).some(x => x != null))
    const entry = {[key]: value(current)}
    if (free >= 0) list[free] = entry
    else if (list.length < 3) list.push(entry)
    else return
    actions.variants(list)
  }
  const nodes = [
    h("p", {class: "note"}, "Try up to three changes against the current setup, with the same supports and loads."),
    ...cards,
    h("div", {class: "quick", role: "group", "aria-label": "Quick variants"}, QUICK.map(([text, key, value]) => button(text, () => add(key, value)))),
    h("div", {class: "buttons"},
      S.variants.length < 3 && button("Add variant", () => actions.variants([...S.variants, {}])),
      button("Compare settings", actions.compare, {class: "primary big", disabled: !!reason || busy})),
    reason && h("p", {class: "note"}, reason),
  ]
  const rows = S.compare?.rows
  if (rows) {
    const target = +S.target
    const kinds = rows.map(r => P.verdict(r.result.safety_factor, r.result.safety_range, target))
    const enough = rows.map((r, i) => [r.result.mass_g, i]).filter(([, i]) => kinds[i] === "holds").sort((a, b) => a[0]-b[0])
    const strongest = rows.reduce((b, r, i) => r.result.safety_factor > rows[b].result.safety_factor ? i : b, 0)
    const changes = rows.map((r, i) => i ? P.changedSettings(rows[0].settings, r.settings).map(k => `${P.SETTINGS[k]} ${P.showSetting(k, r.settings[k])}`) : [])
    const line = (label, value, best) => h("tr", {}, h("th", {scope: "row"}, label),
      rows.map((r, i) => h("td", {class: best === i ? "best" : null}, value(r, i))))
    nodes.push(h("section", {class: "block" + (S.compare.key !== actions.key() ? " stale-body" : "")},
      h("h4", {}, "Side by side"),
      S.compare.key !== actions.key() && h("p", {class: "note"}, "The setup changed since this comparison."),
      h("div", {class: "table-wrap"}, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {scope: "col"}, h("span", {class: "sr"}, "Measure")),
          rows.map((r, i) => h("th", {scope: "col"}, i ? "Variant " + letter(i-1) : "Now")))),
        h("tbody", {},
          h("tr", {}, h("th", {scope: "row"}, "Changes"), rows.map((r, i) => h("td", {}, i ? (changes[i].length ? changes[i].map(t => [t, h("br")]) : "none") : "\u2013"))),
          h("tr", {}, h("th", {scope: "row"}, "Verdict"), rows.map((r, i) => h("td", {}, verdictChip(kinds[i])))),
          line("Safety factor", r => safetyText(r.result.safety_factor), strongest),
          line("Breaks at", r => r.result.cases?.[r.result.governing]?.break_load ?? "\u2013"),
          line("Mass", r => grams(r.result.mass_g)),
          line("Print time", r => P.duration(r.result.print_time_s)),
          line("Weakest weld", r => percent(r.thermal?.bond_min)),
          line("Delamination", r => r.thermal?.risk ? riskChip(r.thermal.risk.level) : "\u2013"),
          h("tr", {}, h("th", {scope: "row"}, h("span", {class: "sr"}, "Apply")),
            rows.map((r, i) => h("td", {}, i ? button("Use", () => actions.apply(rows[0].settings, r.settings), {"aria-label": "Use the settings of variant " + letter(i-1)}) : null))))),
      ),
      h("p", {class: "note"}, enough.length
        ? `Lightest that holds with margin: ${enough[0][1] ? "variant " + letter(enough[0][1]-1) : "the current settings"}.`
        : "None reaches the target with margin.")))
  }
  el.replaceChildren(...nodes.filter(Boolean))
}

// ---- optimizer ------------------------------------------------------------------------------------

const same = (a, b) => JSON.stringify([a.settings, a.modifiers]) === JSON.stringify([b.settings, b.modifiers])
const nameOf = (p, o) => same(p, o.recommended) ? (same(p, o.baseline) ? "Current and recommended" : "Recommended")
  : same(p, o.baseline) ? "Current" : "Tried"
const describe = p => `safety ${safetyText(p.safety_factor)}, ${grams(p.mass_g)}, ${P.duration(p.print_time_s)}`

function ticks(low, high, count = 4) {
  const raw = (high-low)/count || 1, size = 10**Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map(m => m*size).find(s => s >= raw)
  const out = []
  for (let v = Math.ceil(low/step)*step; v <= high + step*1e-6; v += step) out.push(+v.toFixed(6))
  return out
}

function scatter(o, points, x, label, unit, tip) {
  const W = 420, H = 170, L = 34, R = 14, T = 16, B = 30
  const xs = points.map(x), ys = points.map(p => p.safety_factor)
  const pad = (Math.max(...xs)-Math.min(...xs))*.12 || 1
  const x0 = Math.min(...xs)-pad, x1 = Math.max(...xs)+pad
  const y0 = Math.max(0, Math.min(...ys, o.target)*.85), y1 = Math.max(...ys, o.target)*1.1
  const X = v => L + (v-x0)/(x1-x0)*(W-L-R), Y = v => H-B - (v-y0)/(y1-y0)*(H-T-B)
  const text = (tx, ty, value, attrs = {}) => h("svg:text", {x: tx, y: ty, ...attrs}, value)
  const marks = points.map(p => {
    const best = same(p, o.recommended), current = same(p, o.baseline)
    const cx = X(x(p)), cy = Y(p.safety_factor), name = nameOf(p, o)
    const shape = best ? h("svg:path", {class: "shape", d: `M${cx} ${cy-7}l7 7-7 7-7-7z`})
      : current ? h("svg:rect", {class: "shape", x: cx-5, y: cy-5, width: 10, height: 10})
        : h("svg:circle", {class: "shape", cx, cy, r: 4.5})
    const info = `${name}\n${describe(p)}`
    const show = () => tip(info, cx/W, cy/H), hide = () => tip(null)
    return h("svg:g", {class: "point" + (best ? " best" : current ? " current" : ""), tabindex: "0", role: "img", "aria-label": `${name}: ${describe(p)}`,
      onpointerenter: show, onpointerleave: hide, onfocus: show, onblur: hide},
    h("svg:circle", {class: "hit", cx, cy, r: 12}), shape,
    (best || current) && text(cx, best ? cy-11 : cy+18, best && current ? "now = recommended" : best ? "recommended" : "now", {class: "mark", "text-anchor": cx > W-70 ? "end" : cx < L+40 ? "start" : "middle"}))
  })
  // points drawn last sit on top: the two named ones
  marks.sort((a, b) => a.getAttribute("class").length - b.getAttribute("class").length)
  return h("svg:svg", {viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": `Safety factor against ${label}`},
    ticks(y0, y1).map(v => [h("svg:line", {class: "grid", x1: L, x2: W-R, y1: Y(v), y2: Y(v)}), text(L-6, Y(v)+4, String(v), {"text-anchor": "end"})]),
    ticks(x0, x1, 5).map(v => text(X(v), H-B+14, String(v), {"text-anchor": "middle"})),
    h("svg:line", {class: "axis", x1: L, x2: W-R, y1: H-B, y2: H-B}),
    h("svg:line", {class: "target", x1: L, x2: W-R, y1: Y(o.target), y2: Y(o.target)}),
    text(W-R, Y(o.target)-4, `target ${o.target}`, {"text-anchor": "end"}),
    text(L+(W-L-R)/2, H-3, `${label} (${unit})`, {"text-anchor": "middle"}),
    text(2, 9, "safety"),
    marks)
}

function chart(o) {
  const points = [o.baseline, o.recommended, ...o.pareto].filter((p, i, list) => list.findIndex(q => same(p, q)) === i)
  const make = (x, label, unit) => {
    const box = h("div", {class: "chart"}), note = h("div", {class: "tip", hidden: true, "aria-hidden": "true"})
    box.append(scatter(o, points, x, label, unit, (text, fx, fy) => {
      note.hidden = !text
      if (!text) return
      note.textContent = text
      note.style.left = `${Math.min(78, Math.max(22, fx*100))}%`
      note.style.top = `${fy*100}%`
    }), note)
    return box
  }
  return [make(p => p.mass_g + (p.support_g || 0), "mass incl. supports", "g"), make(p => p.print_time_s/60, "print time", "min"),
    h("details", {}, h("summary", {}, "Designs as a table"), h("div", {class: "table-wrap"}, h("table", {},
      h("thead", {}, h("tr", {}, ["Design", "Safety", "Mass", "Time"].map(t => h("th", {scope: "col"}, t)))),
      h("tbody", {}, points.map(p => h("tr", {}, h("th", {scope: "row"}, nameOf(p, o) + (nameOf(p, o) === "Tried" ? `: ${p.settings.wall_loops} walls, ${P.showSetting("sparse_infill_density", p.settings.sparse_infill_density)}` : "")),
        h("td", {}, safetyText(p.safety_factor)), h("td", {}, grams(p.mass_g + (p.support_g || 0))), h("td", {}, P.duration(p.print_time_s)))))))) ]
}

export function renderImprove(el, {S, busy, reason, actions}) {
  const o = S.optimize
  const nodes = [
    h("p", {class: "note"}, `Looks for the lightest print settings that reach safety ${S.target}. Every try is a full analysis, so it can take 10 minutes or more. You can cancel.`),
    h("div", {class: "buttons"}, button("Find better settings", actions.optimize, {class: "primary big", disabled: !!reason || busy})),
    reason && h("p", {class: "note"}, reason),
  ]
  if (!o) return el.replaceChildren(...nodes.filter(Boolean))
  const base = o.baseline, best = o.recommended
  const changed = P.changedSettings(base.settings, best.settings)
  const turned = JSON.stringify(base.build_direction) !== JSON.stringify(best.build_direction)
  const row = (label, a, b) => h("tr", {}, h("th", {scope: "row"}, label), h("td", {}, a), h("td", {class: a !== b ? "best" : null}, b))
  const [tone, name, title] = o.with_margin ? ["good", "holds", "Target reached"] : o.reached ? ["warn", "marginal", "Reached, without margin"] : ["bad", "breaks", "Target not reached"]
  const preset = (key, label) => button(label, () => actions.preset(key), {disabled: !o.presets?.[key]})
  nodes.push(h("section", {class: "stack" + (o.key !== actions.key() ? " stale-body" : ""), style: "gap:14px"},
    o.key !== actions.key() && h("p", {class: "note"}, "The setup changed since this search."),
    h("div", {class: "row-head"}, h("h3", {}, "Recommendation"), chip(tone, name, title)),
    h("div", {class: "table-wrap"}, h("table", {},
      h("thead", {}, h("tr", {}, ["", "Now", "Recommended"].map(t => h("th", {scope: "col"}, t)))),
      h("tbody", {}, row("Safety factor", safetyText(base.safety_factor), safetyText(best.safety_factor)),
        row("Mass", grams(base.mass_g), grams(best.mass_g)), row("Print time", P.duration(base.print_time_s), P.duration(best.print_time_s)),
        changed.map(k => row(P.SETTINGS[k], P.showSetting(k, base.settings[k]), P.showSetting(k, best.settings[k]))),
        turned && row("Orientation", P.describeOrientation(base.build_direction), P.describeOrientation(best.build_direction))))),
    !changed.length && !turned && h("p", {class: "note"}, "No setting change is worth it: keep what you have."),
    best.modifiers?.length ? callout("This design also needs a local reinforcement box in Bambu Studio (a modifier); see the changes below. The preset files do not carry it.") : null,
    (changed.length || turned) && h("div", {class: "buttons"}, button("Use these settings", () => actions.apply(base.settings, best.settings, turned ? best.build_direction : null))),
    o.reasons?.length ? h("section", {class: "block"}, h("h4", {}, "What each change does"), h("ul", {class: "reasons"}, o.reasons.map(t => h("li", {}, t)))) : null,
    o.warnings?.length ? h("section", {class: "block"}, h("h4", {}, "Warnings"), o.warnings.map(w => callout(w))) : null,
    o.advice && h("section", {class: "block"}, h("h4", {}, "Change the part"), h("p", {}, o.advice)),
    h("section", {class: "block"}, h("h4", {}, `Safety against cost (${o.evaluations} tries)`), chart(o)),
    o.rejected?.length ? h("details", {}, h("summary", {}, `Changes that did not pay (${o.rejected.length})`),
      h("ul", {class: "reasons"}, o.rejected.map(r => h("li", {}, `${r.change}: ${r.reason}`)))) : null,
    h("section", {class: "block"}, h("h4", {}, "Bambu Studio presets"),
      h("div", {class: "buttons"}, preset("process", "Save process preset"), preset("filament", "Save filament preset")),
      h("p", {class: "note"}, "In Bambu Studio: File, Import, Import Configs. Temperature and fan live in the filament preset."))))
  el.replaceChildren(...nodes.filter(Boolean))
}
