import fs from 'node:fs'
import assert from 'node:assert/strict'
import factory from './wasm/colmap.mjs'
const wasm=fs.readFileSync('wasm/colmap.wasm')
globalThis.fetch=async()=>new Response(wasm,{headers:{'Content-Type':'application/wasm'}})
const mod=await factory()
const [math,worker,app]=[...fs.readFileSync(fs.existsSync('drift3.html')?'drift3.html':'index.html','utf8').matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1])
new Function(app)
const api=new Function('module','self','postMessage',math+'\n'+worker+'\n M=module;native=true;return {sift,initLocalizer,localizeFrame,verify}')(mod,{},()=>{})
const w=480,h=360,rgba=new Uint8Array(w*h*4)
let seed=12345
const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
for(let i=0;i<rgba.length;i+=4){rgba.fill(255*rand(),i,i+3);rgba[i+3]=255}
const f={rgba,w,h},k={fx:430,fy:425,cx:240,cy:180}
const features=api.sift(f)
assert(features.length>35)
const xyz=features.map(({u:[x,y]},i)=>{
 let z=1+rand()*2
 return [(x-240)*z/430-.1,(y-180)*z/425+.12,z-.05]
})
const bank=features.map(({d},i)=>({X:xyz[i],d}))
api.initLocalizer(xyz,[bank,bank,bank])
for(let i=0;i<3;i++){
 const clock={start:performance.now()}
 const r=api.localizeFrame(f,k,clock)
 assert(r.n>30)
 assert(Math.hypot(r.p.t[0]-.1,r.p.t[1]+.12,r.p.t[2]-.05)<.002)
 assert(r.rms<.2)
 assert(r.xyz.every(x=>xyz.includes(x)))
 console.log('PnP',r.n,r.rms,performance.now()-clock.start)
}
const put=a=>{const ptr=mod._malloc(a.byteLength);mod.HEAPU8.set(new Uint8Array(a.buffer),ptr);return ptr}
const ptrs=[put(new Float32Array(features.flatMap(x=>x.kp))),put(new Uint8Array(features.flatMap(x=>Array.from(x.d)))),put(new Float64Array([430,425,240,180]))]
assert(mod._dl_features(ptrs[0],ptrs[1],features.length,w,h,ptrs[2])>30)
ptrs.forEach(p=>mod._free(p))
assert.throws(()=>api.localizeFrame({...f,rgba:new Uint8Array(rgba.length)},k,{start:performance.now()}),/bez spoľahlivej zhody/)
console.log('PASS')

