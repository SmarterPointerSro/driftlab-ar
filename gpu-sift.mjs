// SIFT variant for mobile AR. Native-resolution first octave, one dominant
// orientation and 128-byte RootSIFT. Keep this extractor fixed for a map.
export async function makeSift(gpu){
 if(!gpu)throw Error('WebGPU nedostupné')
 const adapter=await gpu.requestAdapter()
 if(!adapter)throw Error('GPU adaptér nedostupný')
 const device=await adapter.requestDevice()
 let lost=false,cache=null
 device.lost.then(()=>lost=true)
 const pyramid=device.createShaderModule({code:`
struct Params {
 w:u32,h:u32,src:u32,dst:u32,
 stride:u32,radius:u32,step:u32,oct:u32,
 weights:array<vec4f,5>
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read_write> img:array<f32>;
@group(0) @binding(2) var<storage,read> rgba:array<u32>;
struct Candidates {count:atomic<u32>, items:array<vec4f>}
@group(0) @binding(3) var<storage,read_write> list:Candidates;

@compute @workgroup_size(16,16)
fn init(@builtin(global_invocation_id) g:vec3u){
 if(g.x>=p.w||g.y>=p.h){return;}
 let i=g.y*p.w+g.x;
 if(p.oct==0u){img[p.dst+i]=dot(unpack4x8unorm(rgba[i]).rgb,vec3f(.299,.587,.114));}
 else{img[p.dst+i]=img[p.src+g.y*2u*p.stride+g.x*2u];}
}
@compute @workgroup_size(16,16)
fn blur(@builtin(global_invocation_id) g:vec3u){
 if(g.x>=p.w||g.y>=p.h){return;}
 let i=g.y*p.w+g.x;
 let a=select(g.y,g.x,p.step==1u);
 let b=select(p.h,p.w,p.step==1u)-1u-a;
 var v=img[p.src+i]*p.weights[0].x;
 for(var j=1u;j<=p.radius;j++){
  v+=(img[p.src+i-min(a,j)*p.step]+img[p.src+i+min(b,j)*p.step])*p.weights[j/4u][j%4u];
 }
 img[p.dst+i]=v;
}
fn dog(i:u32)->f32{return img[i+p.w*p.h]-img[i];}
@compute @workgroup_size(16,16)
fn detect(@builtin(global_invocation_id) g:vec3u){
 if(g.x<5u||g.y<5u||g.x+5u>=p.w||g.y+5u>=p.h){return;}
 let n=p.w*p.h;let w=p.w;
 let i=p.src+(1u+g.z)*n+g.y*w+g.x;
 let d=dog(i);
 if(abs(d)<.005){return;}
 let s=sign(d);
 for(var a=-1;a<=1;a++){for(var b=-1;b<=1;b++){for(var c=-1;c<=1;c++){
  let offset=a*i32(n)+b*i32(w)+c;
  if(offset!=0&&dog(u32(i32(i)+offset))*s>=abs(d)){return;}
 }}}
 let xx=dog(i+1u)+dog(i-1u)-2.*d;
 let yy=dog(i+w)+dog(i-w)-2.*d;
 let zz=dog(i+n)+dog(i-n)-2.*d;
 let xy=.25*(dog(i+w+1u)-dog(i+w-1u)-dog(i-w+1u)+dog(i-w-1u));
 let xz=.25*(dog(i+n+1u)-dog(i+n-1u)-dog(i-n+1u)+dog(i-n-1u));
 let yz=.25*(dog(i+n+w)-dog(i+n-w)-dog(i-n+w)+dog(i-n-w));
 if((xx+yy)*(xx+yy)>=12.1*(xx*yy-xy*xy)){return;}
 let A=vec3f(xx,xy,xz);let B=vec3f(xy,yy,yz);let C=vec3f(xz,yz,zz);
 let det=dot(A,cross(B,C));if(abs(det)<1e-12){return;}
 let grad=.5*vec3f(dog(i+1u)-dog(i-1u),dog(i+w)-dog(i-w),dog(i+n)-dog(i-n));
 let delta=-(mat3x3f(cross(B,C),cross(C,A),cross(A,B))*grad)/det;
 let strength=abs(d+.5*dot(grad,delta));
 if(any(abs(delta)>vec3f(.65))||strength<.009){return;}
 let id=atomicAdd(&list.count,1u);
 if(id<arrayLength(&list.items)){
  list.items[id]=vec4f(vec2f(g.xy)+delta.xy,f32(p.oct*8u+g.z+1u)+clamp(delta.z,-.49,.49),strength);
 }
}
`})
 const desc=device.createShaderModule({code:`
struct Key {x:f32,y:f32,sigma:f32,offset:u32,w:u32,h:u32}
@group(0) @binding(0) var<storage,read> pyramid:array<f32>;
@group(0) @binding(1) var<storage,read> keys:array<Key>;
@group(0) @binding(2) var<storage,read_write> outputData:array<u32>;
var<workgroup> bins:array<atomic<u32>,128>;
var<workgroup> values:array<f32,128>;
var<workgroup> angle:f32;
var<workgroup> norm:f32;
const tau=6.28318530718;
fn gradient(k:Key,x:i32,y:i32)->vec2f{
 let i=k.offset+u32(y)*k.w+u32(x);
 return vec2f(pyramid[i+1u]-pyramid[i-1u],pyramid[i+k.w]-pyramid[i-k.w]);
}
fn addBin(x:i32,y:i32,z:i32,v:f32){
 if(x>=0&&x<4&&y>=0&&y<4){
  atomicAdd(&bins[u32((y*4+x)*8+(z&7))],u32(v*65536.+.5));
 }
}
@compute @workgroup_size(128)
fn describe(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) tid:u32){
 let k=keys[g.x];
 let center=vec2i(round(vec2f(k.x,k.y)));
 let r=i32(round(4.5*k.sigma));
 let side=2*r+1;
 atomicStore(&bins[tid],0u);
 workgroupBarrier();
 for(var j=i32(tid);j<side*side;j+=128){
  let q=center+vec2i(j%side-r,j/side-r);
  let u=vec2f(q)-vec2f(k.x,k.y);
  if(q.x<=0||q.y<=0||q.x>=i32(k.w)-1||q.y>=i32(k.h)-1||dot(u,u)>f32(r*r)){continue;}
  let v=gradient(k,q.x,q.y);
  if(dot(v,v)<1e-10){continue;}
  let b=u32(round(atan2(v.y,v.x)*36./tau+36.))%36u;
  atomicAdd(&bins[b],u32(65536.*length(v)*exp(-dot(u,u)/(4.5*k.sigma*k.sigma))+.5));
 }
 workgroupBarrier();
 if(tid<36u){
  values[tid]=f32(atomicLoad(&bins[(tid+34u)%36u])+atomicLoad(&bins[(tid+2u)%36u])+4u*(atomicLoad(&bins[(tid+35u)%36u])+atomicLoad(&bins[(tid+1u)%36u]))+6u*atomicLoad(&bins[tid]));
 }
 workgroupBarrier();
 if(tid==0u){
  var top=0u;
  for(var j=1u;j<36u;j++){if(values[j]>values[top]){top=j;}}
  let l=values[(top+35u)%36u];let m=values[top];let h=values[(top+1u)%36u];
  angle=(f32(top)+.5*(h-l)/max(1.,2.*m-l-h))*tau/36.;
  outputData[g.x*33u+32u]=bitcast<u32>(angle);
 }
 atomicStore(&bins[tid],0u);
 workgroupBarrier();
 let cs=cos(angle);let sn=sin(angle);
 let radius=i32(round(10.6066*k.sigma));
 let width=2*radius+1;
 for(var j=i32(tid);j<width*width;j+=128){
  let q=center+vec2i(j%width-radius,j/width-radius);
  if(q.x<=0||q.y<=0||q.x>=i32(k.w)-1||q.y>=i32(k.h)-1){continue;}
  let u=vec2f(q)-vec2f(k.x,k.y);
  let t=vec2f(cs*u.x+sn*u.y,cs*u.y-sn*u.x)/(3.*k.sigma);
  if(any(abs(t)>=vec2f(2.5))){continue;}
  let grad=gradient(k,q.x,q.y);
  if(dot(grad,grad)<1e-10){continue;}
  let a=(atan2(grad.y,grad.x)-angle)*8./tau+24.;
  let v=vec3f(t+vec2f(1.5),a);
  let base=vec3i(floor(v));let f=fract(v);
  let mag=length(grad)*exp(-dot(t,t)/8.);
  for(var y=0;y<2;y++){for(var x=0;x<2;x++){
    let weight=mag*select(1.-f.x,f.x,x==1)*select(1.-f.y,f.y,y==1);
    addBin(base.x+x,base.y+y,base.z,weight*(1.-f.z));
    addBin(base.x+x,base.y+y,base.z+1,weight*f.z);
  }}
 }
 workgroupBarrier();
 values[tid]=f32(atomicLoad(&bins[tid]))/65536.;
 workgroupBarrier();
 if(tid==0u){
  var sum=0.;
  for(var i=0u;i<128u;i++){sum+=values[i]*values[i];}
  norm=.2*sqrt(sum);
 }
 workgroupBarrier();
 values[tid]=min(values[tid],norm);
 workgroupBarrier();
 if(tid==0u){
  var sum=0.;
  for(var i=0u;i<128u;i++){sum+=values[i];}
  norm=1./max(sum,1e-10);
 }
 workgroupBarrier();
 if(tid<32u){
  let i=tid*4u;
  let v=vec4f(values[i],values[i+1u],values[i+2u],values[i+3u]);
  outputData[g.x*33u+tid]=pack4x8unorm(sqrt(v*norm)*(512./255.));
 }
}
`})
 // Compile before accepting a photo, so the caller can fall back to CPU.
 const names=['init','blur','detect','describe'],pipes={}
 try{await Promise.all(names.map(async name=>{
  pipes[name]=await device.createComputePipelineAsync({layout:'auto',compute:{module:name==='describe'?desc:pyramid,entryPoint:name}})
 }))}catch(e){device.destroy();throw e}
 const U=GPUBufferUsage
 const cap=4096,max=1100
 function setup(w,h){
  if(cache)cache.buffers.forEach(b=>b.destroy())
  const buffers=[]
  function buf(size,usage=U.STORAGE|U.COPY_DST){
   const b=device.createBuffer({size,usage});buffers.push(b);return b
  }
  let layers=[],end=0
  for(let o=0;o<4&&Math.min(w>>o,h>>o)>=28;o++){
   let W=w>>o,H=h>>o,n=W*H
   layers.push({o,W,H,n,start:end});end+=n*6
  }
  const pixels=buf(w*h*4),image=buf((end+w*h)*4),bytes=16+cap*16
  const list=buf(bytes,U.STORAGE|U.COPY_SRC|U.COPY_DST),read=buf(bytes,U.MAP_READ|U.COPY_DST)
  const keys=buf(max*24),out=buf(max*132,U.STORAGE|U.COPY_SRC),result=buf(max*132,U.MAP_READ|U.COPY_DST)
  const steps=[]
  function group(name,entries){
    return device.createBindGroup({layout:pipes[name].getBindGroupLayout(0),entries:entries.flatMap((b,binding)=>b?[{binding,resource:{buffer:b}}]:[])})
  }
  for(const {o,W,H,n,start} of layers){
   function schedule(name,src,dst,sigma=0,step=0){
    let u=buf(112,U.UNIFORM|U.COPY_DST),arr=new Uint32Array(28),floats=new Float32Array(arr.buffer)
    let r=Math.ceil(3*sigma)
    arr.set([W,H,src,dst,o?layers[o-1].W:W,r,step,o])
    if(sigma){
      let weights=Array.from({length:r+1},(_,i)=>Math.exp(-i*i/(2*sigma*sigma)))
      let sum=2*weights.reduce((a,b)=>a+b)-1
      floats.set(weights.map(x=>x/sum),8)
    }
    device.queue.writeBuffer(u,0,arr)
    steps.push({name,bind:group(name,[u,image,name==='init'?pixels:null,name==='detect'?list:null]),x:Math.ceil(W/16),y:Math.ceil(H/16),z:name==='detect'?3:1})
   }
   schedule('init',o?layers[o-1].start+3*layers[o-1].n:0,start)
   for(let j=o?1:0;j<=5;j++){
    const sigma=Math.sqrt((1.6*2**(j/3))**2-(j?(1.6*2**((j-1)/3))**2:.25))
    schedule('blur',start+Math.max(0,j-1)*n,end,sigma,1)
    schedule('blur',end,start+j*n,sigma,W)
   }
   schedule('detect',start,0)
  }
  const bind=group('describe',[image,keys,out])
  return cache={buffers,w,h,async extract(rgba){
   device.queue.writeBuffer(pixels,0,rgba)
   const enc=device.createCommandEncoder();enc.clearBuffer(list,0,16)
   let pass=enc.beginComputePass()
   for(let s of steps){pass.setPipeline(pipes[s.name]);pass.setBindGroup(0,s.bind);pass.dispatchWorkgroups(s.x,s.y,s.z)}
   pass.end();enc.copyBufferToBuffer(list,0,read,0,bytes);device.queue.submit([enc.finish()])
   await read.mapAsync(GPUMapMode.READ)
   let raw=read.getMappedRange(),N=Math.min(cap,new Uint32Array(raw)[0]),a=new Float32Array(raw,16,4*N).slice()
   read.unmap()
   let order=Array.from({length:N},(_,i)=>i*4).sort((i,j)=>a[j+3]-a[i+3]||a[i]-a[j]||a[i+1]-a[j+1])
   // Suppress duplicate image cells before spending time on descriptors.
   let picked=[],cells=new Set(),input=new Float32Array(max*6),ints=new Uint32Array(input.buffer)
   for(let i of order){
    let z=a[i+2],oct=Math.floor(z/8),L=layers[oct],scale=2**oct
    if(!L)continue
    let x=a[i]*scale+.5,y=a[i+1]*scale+.5,cell=(y>>2)*4096+(x>>2)
    if(cells.has(cell))continue
    cells.add(cell)
    let sigma=1.6*2**((z-8*oct)/3),j=picked.length*6
    input.set([a[i],a[i+1],sigma],j)
    ints.set([L.start+L.n*(Math.round(z)-8*oct),L.W,L.H],j+3)
    picked.push([x,y,sigma*scale])
    if(picked.length===max)break
   }
   if(!picked.length)return []
   device.queue.writeBuffer(keys,0,input)
   const cmd=device.createCommandEncoder()
   pass=cmd.beginComputePass();pass.setPipeline(pipes.describe);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(picked.length);pass.end()
   const size=picked.length*132
   cmd.copyBufferToBuffer(out,0,result,0,size);device.queue.submit([cmd.finish()])
   await result.mapAsync(GPUMapMode.READ)
   const data=new Uint8Array(result.getMappedRange()).slice(0,size);result.unmap()
   const angles=new Float32Array(data.buffer)
   return picked.map(([x,y,s],i)=>{
    let th=angles[i*33+32],c=s*Math.cos(th),sn=s*Math.sin(th)
    return {u:[x,y],kp:[x,y,c,-sn,sn,c],d:data.slice(i*132,i*132+128)}
   })
  }}
 }
 return {async extract({w,h,rgba}){
  if(lost)throw Error('WebGPU device lost')
  device.pushErrorScope('validation')
  let features,error
  try{features=await (cache?.w===w&&cache.h===h?cache:setup(w,h)).extract(rgba)}
  finally{error=await device.popErrorScope()}
  if(error)throw Error(error.message)
  return features
 },close(){device.destroy()}}
}