// Colour ramps. The shaders sample a texture built from these, so the legend always matches the model.
const RAMPS = {
  // viridis: perceptually ordered and readable with colour vision deficiencies
  magnitude: [[0, "#440154"], [.125, "#482878"], [.25, "#3e4a89"], [.375, "#31688e"], [.5, "#26828e"],
    [.625, "#1f9e89"], [.75, "#35b779"], [.875, "#8fd744"], [1, "#fde725"]],
  // t = value / (2 * target): warm below the target, muted cool from the target up
  safety: [[0, "#6d0014"], [.2, "#b80f1f"], [.36, "#e4572e"], [.497, "#f5ad35"], [.503, "#bccbc6"],
    [.75, "#88a8b8"], [1, "#587a99"]],
  // t = (factor - 0.4) / 0.8: weak welds warm, datasheet strength and above cool
  bond: [[0, "#6d0014"], [.25, "#c8321f"], [.5, "#f29c38"], [.75, "#bccbc6"], [1, "#587a99"]],
}
export const ROWS = ["magnitude", "safety", "bond"]
export const FEATURE_COLORS = {
  outer: "#e0861b", inner: "#e8cb5c", solid: "#9a6cae", sparse: "#c4553f", bridge: "#3d7cc0", support: "#27987a",
}
export const kind = key => key === "safety" || key === "interlayer" ? "safety" : key === "bond" ? "bond" : "magnitude"

export const hex = text => [1, 3, 5].map(i => parseInt(text.slice(i, i+2), 16))

export function sample(name, t) {
  const stops = RAMPS[name]
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : .5))
  let i = 1
  while (i < stops.length-1 && stops[i][0] < x) i++
  const [a, from] = stops[i-1], [b, to] = stops[i]
  const low = hex(from), high = hex(to)
  return low.map((v, k) => Math.round(v + (high[k]-v)*(x-a)/(b-a)))
}

let onScreen = "model"
export const setMode = key => { onScreen = key }

// color(t, key): t is the position of a value in viewer.range(key), 0 = minimum, 1 = maximum.
// color(t, "feature"): t is a feature name. color(t) keeps the old meaning: blue-to-hot severity of
// the field on screen, so for the safety factor 0 is the safe end.
export function color(t, key) {
  if (key === "feature") return FEATURE_COLORS[t] || "#8a949e"
  if (key === undefined) {
    key = onScreen
    if (key === "safety") t = 1-t
  }
  return `rgb(${sample(kind(key), t).join(",")})`
}
