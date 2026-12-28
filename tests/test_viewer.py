"""Self-check of the viewer's pure JavaScript modules, run with Node when it is installed."""
from pathlib import Path
import shutil
import subprocess
import unittest

SCENE = Path(__file__).resolve().parents[1] / "fdmfem" / "web" / "scene"

SCRIPT = r"""
import assert from "node:assert/strict"
const load = name => import(new URL(name + ".js", process.argv[1]))
const {color, setMode} = await load("colors")
const {prepare, voxelFaces} = await load("mesh")
const {bead, decode} = await load("toolpaths")
const {Field, NONE} = await load("field")
const {apiCase, uiCase} = await load("plain")

// a case from the server survives the trip through the form
const asked = {name: "a", cycles: 500, R: -1, loads: [{type: "hole", hole: 1, force_n: [30, 0, 40]},
  {type: "torque", face: "X+", moment_nm: 2, axis: [0, 0, 1]}]}
assert.deepEqual(apiCase(uiCase(asked)), asked)

// legend: the old one-argument call means severity, so the safety factor runs the other way
setMode("safety")
assert.equal(color(0), color(1, "safety"))
setMode("stress")
assert.equal(color(.3), color(.3, "stress"))
assert.notEqual(color(.49, "safety"), color(.51, "safety"))

// a 10 mm cube refined for 1 mm cells stays closed, keeps its area and its sharp edges
const corner = i => [i&1, i>>1&1, i>>2].map(v => v*10)
const quads = [[0,2,3,1], [4,5,7,6], [0,1,5,4], [2,6,7,3], [0,4,6,2], [1,3,7,5]]
const cube = new Float32Array(quads.flatMap(([a,b,c,d]) => [a,b,c, a,c,d].flatMap(corner)))
const m = prepare(cube, 1)
const P = i => [...m.positions.subarray(3*i, 3*i+3)]
const edges = new Map()
let area = 0
for (let t = 0; t < m.positions.length/9; t++) {
  const [a, b, c] = [0, 1, 2].map(i => P(3*t+i))
  const u = b.map((v, i) => v-a[i]), v = c.map((w, i) => w-a[i])
  area += Math.hypot(u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])/2
  for (const [p, q] of [[a, b], [b, c], [c, a]]) {
    assert.ok(Math.hypot(...p.map((x, i) => x-q[i])) <= 1.5 + 1e-4)
    const key = [p.join(), q.join()].sort().join("|")
    edges.set(key, (edges.get(key) || 0) + 1)
  }
}
assert.ok([...edges.values()].every(n => n === 2), "crack in the refined mesh")
assert.ok(Math.abs(area-600) < .01)
for (let i = 0; i < m.normals.length; i += 3)
  assert.ok(Math.max(...m.normals.subarray(i, i+3).map(Math.abs)) > .999, "crease was smoothed away")
assert.ok(Math.abs(m.lines.reduce((s, _, i) => i%6 ? s : s + Math.hypot(...[0,1,2].map(d => m.lines[i+d]-m.lines[i+3+d])), 0) - 120) < .01)

// every bead triangle faces away from the road, otherwise back-face culling would hide it
for (const lite of [false, true]) {
  const g = bead(lite)
  const at = i => [g.corners[3*i], g.corners[3*i+1], g.corners[3*i+2]]   // along, across, up
  for (let t = 0; t < g.index.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map(i => at(g.index[t+i]))
    const u = b.map((v, i) => v-a[i]), v = c.map((w, i) => w-a[i])
    const n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    const out = [0, 1, 2].map(i => (a[i]+b[i]+c[i])/3 - [.5, 0, .5][i])
    const cap = a[0] === b[0] && b[0] === c[0]
    assert.ok(cap ? n[0]*out[0] > 0 : n[1]*out[1] + n[2]*out[2] > 0, `inward triangle ${t/3}, lite ${lite}`)
  }
}

// toolpaths: the second copy of the roads has the top layer first
const b64 = a => Buffer.from(a.buffer).toString("base64")
const paths = decode({features: ["outer"], count: 3, layers: [{z: .2, h: .2, start: 0, count: 2}, {z: .4, h: .2, start: 2, count: 1}],
  xy: b64(new Float32Array([0,0,1,0, 1,0,1,1, 5,5,6,5])), width: b64(new Uint8Array([45,45,42])), feature: b64(new Uint8Array(3))})
assert.deepEqual([...paths.reverse.layer], [1, 0, 0])
assert.deepEqual([...paths.reverse.xy.subarray(0, 4)], [5,5,6,5])
assert.deepEqual([...paths.forward.layer], [0, 0, 1])
assert.equal(paths.box[1][2], .4)
assert.throws(() => decode({count: 2, layers: [], xy: "", width: "", feature: ""}))

// field: lookups, the one-cell halo, and no invented values
const field = new Field({origin: [0,0,0], spacing: [1,1,2], cells: [[0,0,0, 2, 0,0,1, 7,0,0], [1,0,0, 4, 0,0,3, 9,0,0]]})
assert.equal(field.nearest([1.5, .5, 1])[3], 4)
assert.equal(field.nearest([2.4, .5, 1])[3], 4)
assert.equal(field.nearest([30, 0, 0]), undefined)
const values = field.valueData("safety")
assert.equal(values[field.index(0,0,0)], 2)
assert.equal(values[field.index(-1,0,0)], 2)
assert.ok(field.valueData("bond").every(v => v === Math.fround(NONE)))
assert.equal(field.displacementData()[4*field.index(2,0,0)+3], .5)
const voxels = voxelFaces(field, 1)
assert.equal(voxels.faces.length, 10)
for (let t = 0; t < voxels.positions.length/9; t++) {
  const [a, b, c] = [0, 1, 2].map(i => [...voxels.positions.subarray(9*t+3*i, 9*t+3*i+3)])
  const u = b.map((v, i) => v-a[i]), v = c.map((w, i) => w-a[i]), side = voxels.sides[3*t], d = side >> 1, j = (d+1)%3, k = (d+2)%3
  assert.ok((u[j]*v[k]-u[k]*v[j])*(side%2 ? 1 : -1) > 0, "voxel face wound inwards")
}
console.log("ok")
"""


@unittest.skipUnless(shutil.which("node"), "Node is not installed")
class ViewerModuleTests(unittest.TestCase):
    def test_modules(self):
        run = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, SCENE.as_uri() + "/"],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.stdout.strip(), "ok", run.stderr)


if __name__ == "__main__":
    unittest.main()
