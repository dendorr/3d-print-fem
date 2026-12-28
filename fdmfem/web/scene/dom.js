export const $ = id => document.getElementById(id)

// Element builder; text is always set as text, never as markup.
export function h(tag, attrs, ...kids) {
  const svg = tag.startsWith("svg:")
  const el = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag.slice(4)) : document.createElement(tag)
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value == null || value === false || key === "value") continue
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value)
    else el.setAttribute(key, value === true ? "" : value)
  }
  el.append(...kids.flat(2).filter(kid => kid != null && kid !== false))
  // after the children: a select only accepts a value once its options exist
  if (attrs?.value != null) el.value = attrs.value
  return el
}

export function download(name, text, type = "application/json") {
  const url = URL.createObjectURL(new Blob([text], {type}))
  h("a", {href: url, download: name}).click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
