import {Viewer, color} from "./viewer.js"

const $ = id => document.getElementById(id)
const icons = {
  run:"M6 4l13 8-13 8Z", save:"M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  open:"M3 19V5h7l3 3h8v3M3 19l3-8h16l-3 8Z",
  printer:"M6 8V3h12v5M6 17H3V8h18v9h-3M6 14h12v7H6zM17 11h1",
  force:"M12 2v12m-5-5 5 5 5-5M3 18h18M7 18l-3 4m9-4-3 4m9-4-3 4",
  mesh:"M3 3h18v18H3zM3 9h18M3 15h18M9 3v18m6-18v18",
  compare:"M3 7h18l-4-4M21 17H3l4 4",
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3q-1 .4-1 2M12 17v.2",
  fit:"M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6",
  slice:"M2 12l10-6 10 6-10 6zM12 2v4m0 12v4",
  shape:"M3 5q8 6 18 2v10q-10 4-18-2zM3 10q8 6 18 2M12 9v9"
}
for(const icon of document.querySelectorAll("[data-icon]")){
  icon.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="'+icons[icon.dataset.icon]+'"/></svg>'
}
for(const label of document.querySelectorAll(".vectors label")) label.dataset.axis=label.textContent.trim()
const viewer = new Viewer($("canvas"))
const fmt = x => Math.abs(x)>1e8 ? "> 10⁸" : Number(x.toPrecision(3)).toString()
const force = () => ["fx","fy","fz"].map(k=>Number($(k).value))
let part, profiles, custom, field, solution, comparison, busy=false, demo=false, version
const setText = (id,text) => { $(id).textContent=text }
const options = (id, values, preferred) => {
  $(id).replaceChildren(...values.map(v=>new Option(v,v)))
  if(values.includes(preferred)) $(id).value=preferred
}
const faces = ["X-","X+","Y-","Y+","Z-","Z+"]
for(const id of ["fixed","loaded"]) {
  options(id,faces)
  $(id).prepend(new Option("Select…",""))
}
async function request(path, body) {
  const init = !body ? {} : body instanceof File ? {method:"POST",body} :
    {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}
  const response = await fetch("/api/"+path,init)
  const data = await response.json()
  if(!response.ok) throw Error(data.error||"Request failed")
  return data
}
function clearProbe(){
  $("probe").hidden=true
  viewer.probe=null
  viewer.draw()
}
function notice(message=""){
  $("notice").hidden=!message
  setText("notice",message)
}
function enable(){
  $("critical").hidden=!solution
  $("critical").disabled=busy
  document.querySelector(".section").hidden=!field
  $("shape").disabled=$("mode").disabled=!solution
  for(const key of ["inputs","demo","open"]) $(key).disabled=busy
  for(const key of ["run","compare"]) $(key).disabled=busy||!part
  $("export").disabled=busy||!(solution||comparison)
  $("trials").hidden=!comparison
  $("trials").disabled=busy
  $("status").hidden=!busy
}
async function task(label,fn){
  if(busy)return
  busy=true
  notice()
  clearProbe()
  setText("status",label)
  enable()
  try { await fn() }
  catch(e) { notice(e.message) }
  finally { busy=false;enable() }
}
function materialInfo(){
  const ready=profiles.supported.includes($("filament").value)
  setText("materialNote",custom?"Local data selected":ready?"Estimated properties":"Mechanical data required")
  setText("custom",custom?"Clear data":"Load data")
}
async function profileList(){
  const name=$("printer").value
  profiles=await request("profiles?printer="+encodeURIComponent(name))
  const supported=profiles.supported
  options("filament",profiles.filaments,supported.includes(profiles.default_filament)?profiles.default_filament:supported[0])
  options("process",profiles.processes,profiles.default_process)
  custom=null
  materialInfo()
}
function marks(){
  viewer.conditions($("fixed").value,$("loaded").value,force())
}
function metric(label,value,state=""){
  const item=document.createElement("div")
  const strong=document.createElement("strong")
  strong.textContent=value
  strong.className=state
  item.append(label,strong)
  return item
}
function results(){
  const r=solution?.result
  setText("resultTitle",r?"Static result   /   "+r.walls+" walls, "+fmt(r.infill_pct)+"% "+r.pattern:"Model preview")
  const rows=r ? [
    metric("Min. safety factor",fmt(r.safety_factor),r.meets_target?"pass":"below"),
    metric("Max. displacement",fmt(r.displacement_mm)+" mm"),
    metric("Part mass",fmt(r.mass_g)+" g"),
    metric("Critical region",r.phase)
  ]:part.size.map((v,i)=>metric("XYZ"[i]+" extent",fmt(v)+" mm")).concat(metric("Cell pitch",fmt(field.spacing[0])+" mm"))
  $("metrics").replaceChildren(...rows)
  setText("context",r?(r.meets_target?"Meets":"Below")+" the target of "+$("target").value+
    " with this mesh. Estimated static response only. Verify on a printed part." :
    "Set the support, loaded face and force, then run the analysis. Click a face to inspect its position.")
}
function showMode(){
  const key=$("mode").value
  viewer.mode(key,2*Number($("target").value))
  $("legend").hidden=key==="model"
  if(key==="model")return
  const [min,max]=viewer.range()
  const safety=key==="safety"
  setText("unit",safety?"Factor":key==="displacement"?"mm":"MPa")
  $("scale").style.background="linear-gradient(to bottom,"+
    Array.from({length:5},(_,i)=>color(safety?i/4:1-i/4)).join(",")+")"
  $("ticks").replaceChildren(...Array.from({length:6},(_,i)=>{
    const label=document.createElement("span")
    label.textContent=(safety&&viewer.capped&&i===0?"≥ ":"")+fmt(max*(1-i/5)+min*(i/5))
    return label
  }))
}
function section(){
  const n=+$("cut").value
  const count=+$("cut").max
  viewer.cut(n/count)
  clearProbe()
  const z=field.origin[2]+n*field.spacing[2]
  setText("cutlabel",solution&&$("layers").checked?"Layer "+n+" / "+count:"Z section")
  setText("depth",z.toFixed(2)+" mm")
}
function deform(on){
  $("shape").setAttribute("aria-pressed",on)
  const scale=on?Math.max(1,Math.round(Math.max(...part.size)*.08/Math.max(1e-12,solution.result.displacement_mm))):0
  setText("amplification",on?"Displacement ×"+scale:"")
  viewer.deform(scale)
}
function display(data){
  solution=data.result?data:null
  field=data.field
  $("mode").disabled=!solution
  $("mode").value=solution?($("mode").value==="model"?"stress":$("mode").value):"model"
  $("shape").disabled=!solution
  clearProbe()
  $("cut").max=field.cells.reduce((n,c)=>Math.max(n,c[2]+1),1)
  $("cut").value=$("cut").max
  viewer.show(field)
  deform(false)
  showMode()
  section()
  marks()
  results()
  setText("cells",field.cells.length.toLocaleString("en-US")+" elements · ΔZ "+fmt(field.spacing[2])+" mm")
}
function invalidate(){
  solution=null
  comparison=null
  clearProbe()
  notice()
  if(field){
    $("mode").disabled=true
    $("mode").value="model"
    $("shape").disabled=true
    deform(false)
    showMode()
    results()
    marks()
    section()
  }
  enable()
}
async function preview(){
  const data=await request("preview",{model:part.model,voxel_mm:+$("voxel").value})
  display(data)
}
async function openPart(file){
  const next=await (file?request("upload?name="+encodeURIComponent(file.name),file):request("demo"))
  part=next
  demo=!file
  comparison=solution=field=null
  $("example").hidden=!demo
  setText("filename",file?file.name:"Perforated bracket")
  $("fixed").value=demo?"X-":""
  $("loaded").value=demo?"X+":""
  for(const k of ["fx","fy","fz"]) $(k).value=demo?(k==="fz"?-25:0):""
  $("layers").checked=false
  pitchHint()
  $("voxel").value=demo?1:Math.max(.05,Math.ceil(Math.cbrt(part.size.reduce((a,b)=>a*b,1)/45000)*20)/20)
  $("view").value="iso"
  enable()
  viewer.show(null)
  setText("cells","")
  setText("amplification","")
  viewer.view("iso")
  $("legend").hidden=true
  $("metrics").replaceChildren()
  setText("context","")
  setText("resultTitle","Preparing model")
  setText("size",part.size.map(fmt).join(" × ")+" mm")
  await preview()
  if(demo&&profiles.supported.includes($("filament").value)){
    setText("status","Solving the example study…")
    await solve()
  }
}
function pitchHint(){
  setText("resolution",$("layers").checked?"XY uses cell size. Z follows the nominal layer height. Layers are bonded.":"Uniform cells. A cell can span several layers.")
}
function inputs(){
  const data={model:part.model,voxel_mm:+$("voxel").value,target:+$("target").value,layer_resolved:$("layers").checked,force_n:force()}
  for(const k of ["printer","filament","process","fixed","loaded"])data[k]=$(k).value
  if(custom)data.custom=custom
  return data
}
async function solve(row){
  const data=inputs()
  if(row)Object.assign(data,{walls:row.walls,infill_pct:row.infill_pct})
  const response=await request("analyze",data)
  display(response)
}
function trials(){
  const best=comparison.recommendation
  setText("verdict",best?"Lightest passing trial: "+best.walls+" walls, "+fmt(best.infill_pct)+"% "+best.pattern+".":"No tested combination reached the target.")
  $("rows").replaceChildren()
  for(const row of comparison.candidates){
    const tr=$("rows").insertRow()
    if(row.walls===best?.walls&&row.infill_pct===best.infill_pct)tr.className="best"
    for(const text of [row.walls,fmt(row.infill_pct)+"%",fmt(row.mass_g)+" g",fmt(row.safety_factor),fmt(row.displacement_mm)+" mm"])tr.insertCell().textContent=text
    const btn=document.createElement("button")
    btn.textContent="View"
    btn.onclick=()=>{$("comparison").close();task("Solving selected trial…",()=>solve(row))}
    tr.insertCell().append(btn)
  }
  $("comparison").showModal()
}
function numbers(id){
  const value=$(id).value.trim()
  if(!value)return []
  const list=value.split(",").map(Number)
  if(list.some(x=>!Number.isFinite(x)||x<=0))throw Error("Enter positive numbers separated by commas.")
  return list
}
$("compare").onclick=()=>{
  if(!$("setup").reportValidity())return
  task("Comparing print settings…",async()=>{
    comparison=await request("compare",{...inputs(),walls:numbers("walls"),infill_pct:numbers("fills")})
    trials()
  })
}
$("trials").onclick=trials
$("setup").onsubmit=e=>{e.preventDefault();task("Solving static study…",()=>solve())}
$("inputs").oninput=e=>{
  if(e.target.type==="file")return
  if(e.target.id==="walls"||e.target.id==="fills"){comparison=null;enable();return}
  invalidate()
  pitchHint()
}
$("printer").onchange=()=>task("Reading compatible presets…",profileList)
$("filament").onchange=()=>{custom=null;materialInfo()}
$("voxel").onchange=()=>{if(part&&$("voxel").checkValidity()) task("Updating mesh…",preview)}
$("custom").onclick=()=>{if(custom){custom=null;invalidate();materialInfo()}else $("data").click()}
$("data").onchange=()=>task("Reading mechanical data…",async()=>{
  const file=$("data").files[0]
  $("data").value=""
  if(!file)return
  const data=JSON.parse(await file.text())
  if(!data||Array.isArray(data)||typeof data!=="object")throw Error("Expected an object keyed by filament ID.")
  custom=data;invalidate();materialInfo()
})
$("open").onclick=()=>$("upload").click()
$("upload").onchange=()=>{
  const f=$("upload").files[0]
  $("upload").value=""
  if(f)task("Building the mesh…",()=>openPart(f))
}
$("demo").onclick=()=>task("Opening example…",()=>openPart())
$("help").onclick=()=>$("guide").showModal()
$("fit").onclick=()=>viewer.fit()
$("view").onchange=()=>viewer.view($("view").value)
$("mode").onchange=showMode
$("mesh").onclick=()=>{
  const on=$("mesh").getAttribute("aria-pressed")!=="true"
  $("mesh").setAttribute("aria-pressed",on)
  viewer.mesh(on)
}
$("shape").onclick=()=>deform($("shape").getAttribute("aria-pressed")!=="true")
$("cut").oninput=section
$("dismiss").onclick=()=>{clearProbe()}
$("critical").onclick=()=>{
  const cell=field.cells.reduce((a,b)=>a[3]<=b[3]?a:b)
  $("mode").value="safety"
  showMode()
  $("cut").value=cell[2]+1
  section()
  viewer.onPick(cell,"Z+")
  $("assign").hidden=true
}
viewer.onPick=(cell,face)=>{
  if(!field||busy)return
  notice()
  const pos=field.origin.map((o,i)=>fmt(o+(cell[i]+.5)*field.spacing[i]))
  const lines=["Cell center   "+pos.join(", ")+" mm","Section   "+(cell[2]+1)+"   /   "+face]
  if(solution) lines.push("Von Mises   "+fmt(cell[7])+" MPa","Z normal   "+fmt(cell[8])+" MPa",
    "Z shear   "+fmt(cell[9])+" MPa","Travel   "+fmt(Math.hypot(...cell.slice(4,7)))+" mm","Safety factor   "+fmt(cell[3]))
  const axis="XYZ".indexOf(face[0])
  const extreme=viewer.bounds[face.endsWith("+")?1:0][axis]-(face.endsWith("+")?1:0)
  $("assign").hidden=cell[axis]!==extreme
  for(const [button,key] of [["supportPick","fixed"],["loadPick","loaded"]]){
    setText(button,(key==="fixed"?"Fix ":"Load ")+face+" plane")
    $(button).onclick=()=>{$(key).value=face;invalidate()}
  }
  setText("readout",lines.join("\n"))
  viewer.probe=cell
  viewer.draw()
  $("probe").hidden=false
}
window.addEventListener("keydown",e=>{if(e.key==="Escape"){clearProbe();notice()}})
$("export").onclick=()=>{
  const {model,custom,...settings}=inputs()
  const data={part:$("filename").textContent,version,settings,result:solution?.result,comparison,
    layer_mm:solution?.layer_mm,field:solution?.field,
    columns:["i","j","k","safety_factor","ux_mm","uy_mm","uz_mm","von_mises_mpa","normal_z_mpa","shear_z_mpa"],
    scope:"Estimated static response with perfectly bonded layers. Verify on a printed part."}
  const link=document.createElement("a")
  link.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}))
  link.download="static-study.json"
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
task("Reading Bambu Studio profiles…",async()=>{
  const data=await request("catalog")
  version=data.version
  options("printer",data.printers,data.preferred)
  await profileList()
  await openPart()
})
