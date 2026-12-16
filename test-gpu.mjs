// npm install --no-save webgpu, then run node test-gpu.mjs [cpu] (Node 22+).
// Synthetic scene with known motion. Uses the actual application worker handler.
import assert from 'node:assert/strict'
import {create,globals} from 'webgpu'
import fs from 'node:fs'
Object.assign(globalThis,globals)
globalThis.gpuInstance=create([])
try{
let [math,worker,app]=[...fs.readFileSync('index.html','utf8').matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(x=>x[1])
new Function(app)
const dir='wasm'
let wasm=fs.readFileSync(dir+'/colmap.wasm')
globalThis.fetch=async()=>new Response(wasm,{headers:{'Content-Type':'application/wasm'}})
let self={navigator:{gpu:process.argv.includes('cpu')?null:gpuInstance}},msg
let {rot,mv,mul,tr}=new Function('self','postMessage',math+'\n'+worker+'\nreturn {rot,mv,mul,tr}')(self,x=>msg=x)
await self.onmessage({data:{init:true,base:new URL('./'+dir+'/',import.meta.url).href,gpuURL:new URL('./gpu-sift.mjs',import.meta.url).href}})
console.log(msg)
assert.equal(msg.ready,true,msg.error)
assert.equal(msg.backend,process.argv.includes('cpu')?'CPU SIFT':'GPU SIFT')
let seed=713,rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
let planes=[[1.85,-.37,-.35,.25,.35],[2.1,.42,.65,.31,.32],[2.35,.49,-.45,.42,.55],[2.9,-.6,.5,.5,.6],[4,0,0,3,4]].map(([z,x,y,a,b])=>{
 let W=Math.round(a*800)+2,H=Math.round(b*800)+2,T=new Uint8Array(W*H).fill(138)
 for(let i=0;i<3000*a*b;i++){
 let u=Math.floor(rand()*W),v=Math.floor(rand()*H),r=Math.min(W,u+3+Math.floor(rand()*32)),d=Math.min(H,v+3+Math.floor(rand()*32)),c=rand()*255
 for(let j=v;j<d;j++)T.fill(c,j*W+u,j*W+r)
 }
 return {z,x,y,a,b,W,T}
})
let w=480,h=720,k={fx:650,fy:650,cx:240,cy:360}
for(let i=0;i<11;i++){
 let x=i>=8?.13+(i-8)*.055:(i-3.5)*.135,y=.09*Math.sin(i),R=rot([-y/2.5,x/2.5,.04*Math.sin(i*2)]),C=[x,y,.3*x*x],p={R,t:mul(mv(R,C),-1)},rgba=new Uint8Array(w*h*4),A=tr(R)
 for(let v=0;v<h;v++)for(let u=0;u<w;u++){
 let d=mv(A,[(u+.5-240)/650,(v+.5-360)/650,1])
 for(let l of planes){
 let t=(l.z-C[2])/d[2],a=C[0]+t*d[0]-l.x,b=C[1]+t*d[1]-l.y
 if(Math.abs(a)>l.a||Math.abs(b)>l.b)continue
 let X=(a+l.a)*400,Y=(b+l.b)*400,H=X%1,V=Y%1,W=l.W,T=l.T,j=Math.floor(X)+Math.floor(Y)*W
 let c=(1-V)*((1-H)*T[j]+H*T[j+1])+V*((1-H)*T[j+W]+H*T[j+W+1])
 rgba.fill(c,4*(v*w+u),4*(v*w+u)+3);break
 }}
 await self.onmessage({data:{w,h,p,k,base:k,rgba}})
 let {xyz,rows,fix,...log}=msg;console.log(i,JSON.stringify(log))
 if(msg.error)throw Error(msg.error)
 if(i===7)assert(msg.registered===8 && msg.n>100)
 if(i>=8){
   assert(msg.n>40 && msg.rms<2)
   assert(Math.hypot(...fix.t)<.03)
   assert(fix.R[0][0]+fix.R[1][1]+fix.R[2][2]>1+2*Math.cos(.02))
   const {sift,match,pnp,total}=msg.timing
   assert(sift>0 && match>0 && pnp>0 && Math.abs(total-sift-match-pnp)<.01)
 }
}
console.log('PASS')
process.exit(0)
}catch(e){console.error(e.stack.slice(0,480));process.exit(1)}