// GLSL sources. Positions are build-frame mm. uPick > 0 writes an object id instead of a colour.
const COMMON = `
uniform mat4 uMVP;
uniform vec3 uView, uLight;
uniform sampler2D uDisp, uVal, uLut;
uniform ivec3 uDims;
uniform vec3 uCorner, uStep;
uniform float uScale, uMin, uMax;
uniform int uRamp, uPick;

ivec2 texel(ivec3 c) {
  int n = c.x + uDims.x*(c.y + uDims.y*c.z);
  return ivec2(n % 2048, n / 2048);
}
bool outside(ivec3 c) { return any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, uDims)); }

// Trilinear over solid cells only; the one-cell halo is used where no solid cell is near.
float sampleValue(vec3 p) {
  vec3 g = (p - uCorner)/uStep - .5;
  ivec3 base = ivec3(floor(g));
  vec3 f = g - floor(g);
  float sw = 0., sv = 0., dw = 0., dv = 0.;
  for (int k = 0; k < 8; k++) {
    ivec3 o = ivec3(k & 1, (k >> 1) & 1, k >> 2), c = base + o;
    if (outside(c)) continue;
    ivec2 t = texel(c);
    float v = texelFetch(uVal, t, 0).r;
    if (v < -1e29) continue;
    vec3 a = mix(1. - f, f, vec3(o));
    float w = a.x*a.y*a.z + 1e-4;
    if (texelFetch(uDisp, t, 0).a > .75) { sw += w; sv += v*w; } else { dw += w; dv += v*w; }
  }
  return sw > 0. ? sv/sw : dw > 0. ? dv/dw : -1e30;
}
vec3 sampleMove(vec3 p) {
  vec3 g = (p - uCorner)/uStep - .5;
  ivec3 base = ivec3(floor(g));
  vec3 f = g - floor(g), sum = vec3(0);
  float total = 0.;
  for (int k = 0; k < 8; k++) {
    ivec3 o = ivec3(k & 1, (k >> 1) & 1, k >> 2), c = base + o;
    if (outside(c)) continue;
    vec4 d = texelFetch(uDisp, texel(c), 0);
    if (d.a < .25) continue;
    vec3 a = mix(1. - f, f, vec3(o));
    float w = (a.x*a.y*a.z + 1e-4) * (d.a > .75 ? 1. : .5);
    sum += d.xyz*w;
    total += w;
  }
  return total > 0. ? sum/total : vec3(0);
}
float occupancy(vec3 p) {
  vec3 g = (p - uCorner)/uStep - .5;
  ivec3 base = ivec3(floor(g));
  vec3 f = g - floor(g);
  float sum = 0.;
  for (int k = 0; k < 8; k++) {
    ivec3 o = ivec3(k & 1, (k >> 1) & 1, k >> 2), c = base + o;
    if (outside(c) || texelFetch(uDisp, texel(c), 0).a < .75) continue;
    vec3 a = mix(1. - f, f, vec3(o));
    sum += a.x*a.y*a.z;
  }
  return sum;
}
vec3 ramp(float v) {
  float t = uMax > uMin ? clamp((v - uMin)/(uMax - uMin), 0., 1.) : .5;
  return texelFetch(uLut, ivec2(int(t*255. + .5), uRamp), 0).rgb;
}
float shade(vec3 n) { return mix(.52, .73, n.z*.5 + .5) + .40*max(dot(n, uLight), 0.); }
float shine(vec3 n) { return pow(max(dot(n, normalize(uLight + uView)), 0.), 40.); }
vec4 pickColour(int id) {
  return vec4(float(id & 255), float((id >> 8) & 255), float((id >> 16) & 255), float(uPick))/255.;
}
`

// gl_FragCoord only exists in fragment shaders.
const FRAG = COMMON + `
// Screen-space stripes: "no value here" can never be read as a colour of the scale.
vec3 noData() { return mod(gl_FragCoord.x + gl_FragCoord.y, 8.) < 3. ? vec3(.60, .63, .66) : vec3(.76, .78, .80); }
`

export const SURFACE_VS = COMMON + `
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
centroid out vec3 vRest;
out vec3 vNormal;
flat out int vId;
void main() {
  vec3 p = aPos;
  if (uScale != 0.) p += sampleMove(aPos)*uScale;
  vRest = aPos;
  vNormal = aNormal;
  vId = gl_VertexID/3;
  gl_Position = uMVP*vec4(p, 1);
}`

export const SURFACE_FS = FRAG + `
centroid in vec3 vRest;
in vec3 vNormal;
flat in int vId;
uniform float uCutZ;
uniform int uUseValue, uGrid;
uniform vec3 uPlain;
out vec4 outColor;
void main() {
  if (vRest.z > uCutZ) discard;
  if (uPick > 0) { outColor = pickColour(vId); return; }
  vec3 n = normalize(vNormal);
  if (dot(n, uView) < 0.) n = -n;
  vec3 base = uPlain;
  float light = shade(n);
  if (uUseValue == 1) {
    float v = sampleValue(vRest);
    base = v < -1e29 ? noData() : ramp(v);
    light = .22 + .76*light;
  }
  float ao = uDims.x > 0 ? 1. - .38*smoothstep(.12, .6, occupancy(vRest + n*1.5*uStep)) : 1.;
  vec3 colour = base*light*ao + .07*shine(n);
  if (uGrid == 1 && uDims.x > 0) {
    vec3 q = (vRest - uCorner)/uStep, w = fwidth(q);
    vec3 line = step(abs(fract(q + .5) - .5), w*.6)*step(abs(normalize(vNormal)), vec3(.75));
    if (max(line.x, max(line.y, line.z)) > 0.) colour *= .62;
  }
  if (uCutZ - vRest.z < 1.8*fwidth(vRest.z)) colour *= .3;
  outColor = vec4(colour, 1);
}`

export const EDGE_FS = FRAG + `
centroid in vec3 vRest;
in vec3 vNormal;
flat in int vId;
uniform float uCutZ;
out vec4 outColor;
void main() {
  if (vRest.z > uCutZ) discard;
  outColor = vec4(.04, .09, .14, .42);
}`

export const CAP_FS = FRAG + `
centroid in vec3 vRest;
in vec3 vNormal;
flat in int vId;
uniform int uUseValue;
uniform float uDpr;
out vec4 outColor;
void main() {
  if (uPick > 0) { outColor = pickColour(0); return; }
  if (uUseValue == 1) {
    float v = sampleValue(vRest);
    outColor = vec4(v < -1e29 ? noData() : ramp(v), 1);
    return;
  }
  // engineering section hatching
  float stripe = mod(gl_FragCoord.x - gl_FragCoord.y, 9.*uDpr);
  outColor = vec4(stripe < 1.4*uDpr ? vec3(.20, .34, .45) : vec3(.72, .80, .87), 1);
}`

export const CELLS_VS = COMMON + `
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aMove;
layout(location=2) in float aSide;
layout(location=3) in float aValue;
out vec2 vUv;
out float vValue;
flat out int vSide, vId;
void main() {
  const vec2 corners[6] = vec2[6](vec2(0,0), vec2(1,0), vec2(1,1), vec2(1,1), vec2(0,1), vec2(0,0));
  vUv = corners[gl_VertexID % 6];
  vValue = aValue;
  vSide = int(aSide);
  vId = gl_VertexID/6;
  gl_Position = uMVP*vec4(aPos + aMove*uScale, 1);
}`

export const CELLS_FS = FRAG + `
in vec2 vUv;
in float vValue;
flat in int vSide, vId;
uniform int uUseValue, uGrid;
uniform vec3 uPlain;
out vec4 outColor;
void main() {
  if (uPick > 0) { outColor = pickColour(vId); return; }
  bool plain = uUseValue == 0 || vValue < -1e29;
  float side = vSide % 2 == 1 ? 1. : -1.;
  int axis = vSide/2;
  float light = (plain ? .81 : .93) + side*(axis == 0 ? -.07 : axis == 1 ? -.11 : .13);
  vec3 base = plain ? (uUseValue == 1 ? noData() : uPlain) : ramp(vValue);
  vec3 colour = base*light;
  if (uGrid == 1) {
    vec2 d = min(vUv, 1. - vUv)/fwidth(vUv);
    if (min(d.x, d.y) < .8) colour *= .55;
  }
  outColor = vec4(colour, 1);
}`

export const ROAD_VS = COMMON + `
layout(location=0) in vec3 aCorner;   // end 0|1, across, up
layout(location=1) in vec2 aNormal;
layout(location=2) in vec4 aSeg;
layout(location=3) in float aWidth;   // 0.01 mm
layout(location=4) in float aFeature;
layout(location=5) in float aLayer;
uniform sampler2D uLayers;            // top z, height, bond
uniform int uBase;
out vec3 vRest, vNormal;
out float vUp;
flat out int vFeature, vLayer, vId;
flat out float vBond;
void main() {
  int layer = int(aLayer);
  vec4 L = texelFetch(uLayers, ivec2(layer % 1024, layer/1024), 0);
  vec2 d = aSeg.zw - aSeg.xy;
  float len = length(d), w = aWidth*.01;
  vec2 along = len > 1e-6 ? d/len : vec2(1, 0), across = vec2(-along.y, along.x);
  // ends overlap a little so corners have no notches; the tiny z step stops coplanar flicker
  vec2 xy = mix(aSeg.xy, aSeg.zw, aCorner.x) + along*(aCorner.x*2. - 1.)*.22*w + across*aCorner.y*w;
  // walls win where infill overlaps them, as the eye expects on a real print
  float sink = (aFeature > 1.5 ? .006 : 0.) + float(gl_InstanceID % 5)*1e-4;
  vec3 rest = vec3(xy, L.x - L.y + aCorner.z*L.y - sink);
  vec3 p = rest;
  if (uScale != 0.) p += sampleMove(rest)*uScale;
  vRest = rest;
  vNormal = vec3(across*aNormal.x, aNormal.y);
  vUp = aCorner.z;
  vFeature = int(aFeature);
  vLayer = layer;
  vBond = L.z;
  vId = gl_InstanceID + uBase;
  gl_Position = uMVP*vec4(p, 1);
}`

export const ROAD_FS = FRAG + `
in vec3 vRest, vNormal;
in float vUp;
flat in int vFeature, vLayer, vId;
flat in float vBond;
uniform vec3 uPalette[8];
uniform int uColourBy, uSupport, uGhost, uLayerBond;
uniform vec3 uPaper;
uniform float uDetail, uBand;
out vec4 outColor;
void main() {
  if (uPick > 0) { outColor = pickColour(vId); return; }
  // Below a few pixels per layer the rounded bead would alias into a weave: flatten its sides and
  // keep only alternating layer bands, which are real triangle edges and get antialiased.
  vec3 n = normalize(vec3(vNormal.xy, vNormal.z*(vUp > .999 ? 1. : uDetail)));
  vec3 base;
  float depth = .50;
  if (uColourBy == 0) base = uPalette[min(vFeature, 7)];
  else if (vFeature == uSupport) base = noData();
  else {
    float v = uColourBy == 2 && uLayerBond == 1 ? (vBond < 0. ? -1e30 : vBond) : sampleValue(vRest);
    base = v < -1e29 ? noData() : ramp(v);
    depth = .36;
  }
  // dark at the foot of every bead: that line is what makes each layer readable
  float groove = 1. - uDetail*depth*(1. - smoothstep(0., .62, vUp));
  float alternate = vLayer % 2 == 1 ? 1. - uBand : 1.;
  vec3 colour = base*(.16 + .84*shade(n))*groove*alternate + .10*uDetail*shine(n);
  if (uGhost == 1) colour = mix(uPaper, base*shade(n)*groove, .24);
  outColor = vec4(colour, 1);
}`

export const PLATE_VS = `
uniform mat4 uMVP;
layout(location=0) in vec3 aPos;
out vec2 vXY;
void main() { vXY = aPos.xy; gl_Position = uMVP*vec4(aPos, 1); }`

export const PLATE_FS = `
in vec2 vXY;
uniform vec2 uAnchor;
uniform int uDark;
out vec4 outColor;
float grid(float period) {
  vec2 q = (vXY - uAnchor)/period, d = abs(fract(q + .5) - .5)/fwidth(q);
  return 1. - clamp(min(d.x, d.y) - .2, 0., 1.);
}
void main() {
  float perMm = 1./max(fwidth(vXY.x) + fwidth(vXY.y), 1e-6);
  float minor = grid(1.)*smoothstep(4., 9., perMm), major = grid(10.), fifth = grid(50.);
  float line = max(max(minor*.13, major*.34), fifth*.5);
  vec3 tone = uDark == 1 ? mix(vec3(.16, .19, .24), vec3(.47, .55, .68), clamp(line*1.7, 0., 1.))
    : mix(vec3(.80, .83, .86), vec3(.30, .42, .53), clamp(line*1.7, 0., 1.));
  float alpha = max(.42, line + .22);
  outColor = vec4(tone*alpha, alpha);
}`
