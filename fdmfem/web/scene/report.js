// Saved report (JSON) and the printable page.
import {$, download, h} from "./dom.js"
import * as P from "./plain.js"

export function saveReport(S, stale) {
  const run = S.analysis
  const {model, custom, ...request} = run.body
  download("3d-print-fem-report.json", JSON.stringify({
    saved: new Date().toISOString(), bambu_profiles: S.version, part: S.part.name, size_mm: S.part.size, out_of_date: stale,
    measured_material_data: custom ? S.customName : null, own_gcode: S.gcodeName, request,
    result: run.result, thermal: run.thermal, slicing: run.slicing, settings: run.settings, warnings: run.warnings, info: run.info,
    compare: S.compare?.rows, optimize: S.optimize && {...S.optimize, presets: undefined, key: undefined},
    scope: "Estimate for design decisions, not a certification. Verify on a printed part.",
  }, null, 1))
}

function supportText(s, S) {
  if (s.type === "screw") return `Screw in hole ${s.hole+1}`
  const face = `${P.faceWord(s.face, S.R)} face (CAD ${P.minus(s.face)})`
  return s.type === "face" ? `Clamped ${face}` : `${face} resting on a surface${s.bonded ? ", glued" : ""}`
}

function loadText(l, S) {
  const where = l.type === "hole" ? `hole ${l.hole+1}` : `${P.faceWord(l.face, S.R)} face (CAD ${P.minus(l.face)})`
  if (l.type === "torque") return `${l.amount} N\u00b7m twist on ${where} about CAD ${P.minus(P.faceOf(l.dir))}`
  const way = P.dirWord(l.dir, S.R)
  return `${l.amount} ${l.unit} ${way === "Custom" ? `along (${l.dir.join(", ")})` : way.toLowerCase()} on ${where}`
}

export async function printReport(S, picture, stale) {
  const run = S.analysis, result = run.result, thermal = run.thermal
  const kind = P.verdict(result.safety_factor, result.safety_range, +S.target)
  const [low, high] = result.safety_range || []
  const image = h("img", {src: picture, alt: "The part as shown in the 3D view"})
  const table = rows => h("table", {}, h("tbody", {}, rows.map(([a, b]) => h("tr", {}, h("th", {scope: "row"}, a), h("td", {}, b)))))
  const list = items => h("ul", {}, items.map(t => h("li", {}, t)))
  $("report").replaceChildren(
    h("h1", {}, "Strength report: " + S.part.name),
    h("p", {}, `${new Date().toLocaleDateString("en-GB")} \u00b7 ${S.part.size.map(v => P.fmt(v, 3)).join(" \u00d7 ")} mm \u00b7 ${$("printer").value} \u00b7 ${$("filament").value}`),
    stale ? h("p", {}, h("strong", {}, "Out of date: the setup changed after this analysis.")) : null,
    h("section", {class: "verdict " + kind}, h("h3", {}, {holds: "Holds", marginal: "Marginal", breaks: "Breaks"}[kind]),
      h("p", {}, `Safety factor ${P.fmt(result.safety_factor, 3)}${low == null ? "" : ` (${P.fmt(low, 3)} to ${P.fmt(high, 3)} on two meshes)`}, target ${S.target}.`),
      result.reliable === false ? h("p", {}, `Not reliable: the two meshes disagree by ${Math.round(result.spread_pct)} %.`) : null,
      h("p", {}, result.explanation)),
    image,
    h("section", {}, h("h3", {}, "Numbers"), table([
      ["Failure mode", result.mode], ["Safety between layers", P.fmt(result.interlayer_safety_factor, 3)],
      ["Weakest point (CAD, mm)", result.critical_point_mm.map(v => P.fmt(v, 3)).join(", ")],
      ["Moves at most", P.fmt(result.displacement_mm, 2) + " mm"], ["Mass", P.fmt(result.mass_g, 3) + " g"],
      ["Print time", P.duration(result.print_time_s)],
      ["Delamination risk", thermal?.risk ? `${thermal.risk.level} (${thermal.risk.drivers.join(", ") || "no single driver"})` : "\u2013"],
      ["Weakest weld between layers", thermal ? Math.round(thermal.bond_min*100) + " % of datasheet" : "\u2013"]])),
    h("section", {}, h("h3", {}, "Load cases"), table(result.cases.map((c, i) => [c.name,
      `safety ${P.fmt(c.safety_factor, 3)}, breaks at about ${c.break_load ?? "\u2013"}, ${c.mode}${c.cycles_to_failure == null ? "" : `, about ${P.fmt(c.cycles_to_failure, 2)} repeats`}`]))),
    h("section", {}, h("h3", {}, "Test setup"), list([...S.supports.map(s => supportText(s, S)),
      ...S.cases.flatMap(c => c.loads.map(l => `${c.name}: ${loadText(l, S)}`))])),
    h("section", {}, h("h3", {}, "Print settings"), table(Object.keys(P.SETTINGS).filter(k => run.settings?.[k] != null)
      .map(k => [P.SETTINGS[k], P.showSetting(k, run.settings[k])]))),
    run.warnings?.length ? h("section", {}, h("h3", {}, "Warnings"), list(run.warnings)) : null,
    h("p", {}, "Estimate for design decisions, not a certification. Break a test print before you trust a part."))
  await image.decode().catch(() => {})
  window.print()
}
