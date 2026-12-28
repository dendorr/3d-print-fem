// Small WebGL2 helpers. Every resource carries free() so it can be replaced.
export function program(gl, vertex, fragment) {
  const p = gl.createProgram()
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type)
    gl.shaderSource(s, "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n" + source)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw Error(gl.getShaderInfoLog(s))
    gl.attachShader(p, s)
  }
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw Error(gl.getProgramInfoLog(p))
  const found = new Map()
  const u = name => {
    if (!found.has(name)) found.set(name, gl.getUniformLocation(p, name))
    return found.get(name)
  }
  return {p, u, free: () => gl.deleteProgram(p)}
}

export function buffer(gl, data, target = gl.ARRAY_BUFFER) {
  const b = gl.createBuffer()
  gl.bindBuffer(target, b)
  gl.bufferData(target, data, gl.STATIC_DRAW)
  return b
}

// attributes: [location, buffer, size, type, divisor]
export function vao(gl, attributes, index) {
  const v = gl.createVertexArray()
  gl.bindVertexArray(v)
  for (const [location, b, size, type = gl.FLOAT, divisor = 0] of attributes) {
    gl.bindBuffer(gl.ARRAY_BUFFER, b)
    gl.enableVertexAttribArray(location)
    gl.vertexAttribPointer(location, size, type, false, 0, 0)
    gl.vertexAttribDivisor(location, divisor)
  }
  if (index) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index)
  gl.bindVertexArray(null)
  return v
}

// A mesh owning its buffers. attributes: [location, typed array, size, type]
export function mesh(gl, attributes) {
  const buffers = attributes.map(([, data]) => buffer(gl, data))
  const v = vao(gl, attributes.map(([location, , size, type], i) => [location, buffers[i], size, type]))
  return {
    vao: v, buffers,
    free() { buffers.forEach(b => gl.deleteBuffer(b)); gl.deleteVertexArray(v) },
  }
}

export function texture(gl, data, width, height, internal, format, type = gl.FLOAT) {
  const t = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, t)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, data)
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST)
  return {t, free: () => gl.deleteTexture(t)}
}
