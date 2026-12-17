// node test-expand.mjs (Node 22+). Exercise the shipped worker and WASM.
// Set FRAMES to a directory of 0.rgba .. 8.rgba for a separate image test.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const [math,worker,app]=[...fs.readFileSync('expand.html','utf8').matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(x=>x[1])
new Function(app)
const binary=fs.readFileSync('wasm39/colmap.wasm')
globalThis.fetch=async()=>new Response(binary,{headers:{'Content-Type':'application/wasm'}})
const self={navigator:{}}
let msg
const api=new Function('self','postMessage',math+'\n'+worker+'\nreturn {rot,mv,mul,act,inv,sub,len,project,radialPixel,idealPixel,angle,setExtractor(fn){gpuSift={extract:fn}},model:()=>mapModel}')(self,m=>msg=m)
const {rot,mv,mul,act,inv,len,sub,project,radialPixel,idealPixel,angle}=api
let seed=713
const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
const real=!!process.env.FRAMES
const w=480,h=720,k={fx:650,fy:650,cx:240,cy:360},truth={...k,cx:real?240:252,cy:real?360:351,k1:real?0:-.075}
const initial=real?k:{...k,fx:675,fy:675}
for(const k1 of [-.11,0,.11]){
 const K={...k,k1}
 for(let i=0;i<100;i++){
   const u=[rand()*w,rand()*h]
   assert(len(sub(radialPixel(K,idealPixel(K,u)),u))<1e-6)
 }
}
const pts=Array.from({length:400},()=>({X:[(rand()-.5)*1.8,(rand()-.5)*2.1,1.5+rand()*2],d:Uint8Array.from({length:128},()=>rand()*125)}))
const run=async data=>{
 await self.onmessage({data})
 assert(!msg.error,msg.error)
 return msg
}
assert((await run({init:true,base:new URL('./wasm39/',import.meta.url).href})).ready)
if(!real)api.setExtractor(async ({p})=>pts.flatMap(({X,d})=>{
 const u=radialPixel(truth,project(truth,act(p,X))).map(v=>v+.25*(rand()-.5))
 return u[0]>1&&u[0]<w-1&&u[1]>1&&u[1]<h-1?[{d,u,kp:[...u,1,0,0,1]}]:[]
}))
for(let i=0;i<=8;i++){
 const x=i===8?.13:(i-3.5)*.135,y=.09*Math.sin(i),R=rot([-y/2.5,x/2.5,.04*Math.sin(i*2)]),p={R,t:mul(mv(R,[x,y,.3*x*x]),-1)}
 const rgba=real?fs.readFileSync(process.env.FRAMES+'/'+i+'.rgba'):null
 const r=await run({w,h,p,k:initial,rgba})
 if(i<7){assert.equal(r.index,i+1);continue}
 if(i===7){
   console.log('estimated center',r.baCenter,'truth',truth.cx,truth.cy)
   console.log('mapping',r.n,r.registered,r.focal,r.cal.k1,r.cm,r.deg,r.mapRms)
   assert(r.registered>=7&&r.n>70&&r.mapRms<1.6&&r.cm<6)
   assert(Math.abs(r.focal-k.fx)<25&&Math.abs(r.cal.k1-truth.k1)<.06)
   assert(Math.hypot(r.baCenter[0]-truth.cx,r.baCenter[1]-truth.cy)<(real?12:5))
   assert.equal(api.model().tracks.length,r.n)
   assert(api.model().views.every(v=>!v.rgba))
 }else{
   console.log('query',r.n,r.rms,len(r.fix.t),angle(r.fix.R))
   assert(r.step===3&&r.n>30&&r.rms<2&&len(r.fix.t)<.05&&angle(r.fix.R)<.035)
   assert(Math.abs(r.K.cx-truth.cx)<(real?12:5)&&Math.abs(r.K.cy-truth.cy)<(real?12:5))
   assert(Math.abs(r.fix.R[1][1]-1)<1e-8)
 }
}
const photo=async i=>{
 const x=i===8?.13:(i-3.5)*.135,y=.09*Math.sin(i),R=rot([-y/2.5,x/2.5,.04*Math.sin(i*2)]),p={R,t:mul(mv(R,[x,y,.3*x*x]),-1)}
 const rgba=real?fs.readFileSync(process.env.FRAMES+'/'+i+'.rgba'):null
 return {w,h,p,k:initial,rgba,epoch:1,mapPose:p}
}
for(const i of real?[8]:[8,9]){
 const r=await run({...await photo(i),extend:true})
 assert(r.extend&&r.cams.length===i+1&&r.cams.every(c=>c.prior&&c.ba))
 assert(r.counts.at(-1)>=10)
 console.log('added',r.registered,r.n,r.mapRms)
}
const previous=api.model()
await self.onmessage({data:{...await photo(8),extend:true,w:w-1}})
assert(msg.error&&previous===api.model())
const check=await run(await photo(real?6:10))
assert(check.n>30&&check.six&&check.pose)
console.log('PASS')
