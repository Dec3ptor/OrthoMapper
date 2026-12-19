import {test} from 'node:test';
import assert from 'node:assert/strict';
import {TrainingPages} from '../js/trainingPages.js';
import {SplatGPU} from '../js/gpusplat.js';
import {continuity} from '../js/splatSurface.js';

function files() {
  const disk=new Map();
  return {disk,async write(_,name,img){
    disk.set(name,new Uint8Array(img.buffer).slice());return true;
  },async read(_,name){return disk.get(name).slice();}};
}
const pixels=i=>Uint32Array.of(i,0xffaa1133,0x00ff2211,0xffffffff);
function attach(cache,i) {
  const view={cam:{w:2,h:2},img:null};
  cache.attach(view,i,()=>pixels(i));
  return view;
}

test('Adaptive+ evicts before decoding and reloads identical masked pixels',async()=>{
  const io=files(),cache=new TrainingPages('test',32,1024,io);
  const [a,b,c]=[0,1,2].map(i=>attach(cache,i));
  await a.load(); await b.load(); await a.load(); await c.load();
  assert.equal(b.img,null);
  assert.deepEqual(a.img,pixels(0));
  await b.load();
  assert.deepEqual(b.img,pixels(1));
  assert.equal(cache.stats.reads,1);
  assert.equal(cache.stats.peak,32);
  await cache.release();
  assert.equal(cache.used,0);
  assert.ok([a,b,c].every(v=>v.img===null));
});
test('Adaptive+ missing storage and incomplete pages regenerate the original pixels',async()=>{
  const io=files(),cache=new TrainingPages('test',16,16,io);
  const a=attach(cache,0),b=attach(cache,1);
  await a.load(); await b.load();
  io.disk.set('view-0',new Uint8Array(1));
  await a.load();await b.load();
  assert.deepEqual(b.img,pixels(1));
  assert.equal(cache.stats.decodes,4);
  assert.equal(cache.stats.written,16);
  assert.equal(cache.stats.peak,16);
});
test('storage refusal and overlapping requests never prevent a subsequent load',async()=>{
  const io=files();io.write=async()=>{throw Error('quota');};
  const cache=new TrainingPages('test',8,200,io);
  const a=attach(cache,2),b=attach(cache,3);
  await Promise.all([a.load(),a.load(),b.load()]);
  assert.equal(cache.stats.decodes,2);
  assert.equal(cache.stats.hits,1);
  assert.deepEqual(b.img,pixels(3));
  assert.equal(cache.used,16);
  await cache.release();
});
test('depth uploads reuse slot zero and change only when the requested camera changes',()=>{
  const g=new SplatGPU(),calls=[];
  g.views=[0,1].map(()=>({cam:{w:10,h:10,f:10,cx:5,cy:5,R:[1,0,0,0,1,0,0,0,1],C:[0,0,0]}}));
  g.device={queue:{writeBuffer:(buf,off,data)=>calls.push([buf,off,data])}};
  g.u='u';g.prior='prior';g.depthAt=[0,0];
  g.depth={paged:true,grids:[1,2].map(z=>({gw:1,gh:1,B:16,d:Float32Array.of(z)}))};
  for(const i of [1,1,0,1])g.writeUniform(i,{dw:0.12});
  assert.deepEqual(calls.filter(c=>c[0]==='prior').map(c=>c[2][0]),[2,1,2]);
  for(const [,off,data] of calls.filter(c=>c[0]==='u'))assert.equal(new Uint32Array(data)[36],0);
});
test('Adaptive+ requires neighbouring support and rejects steps and creases',()=>{
  const p={x:0,y:0,z:0,a:0,b:0,c:0,nx:0,ny:0,nz:1};
  const at=(x,y)=>({...p,x,y,nz:x<0?-1:1});
  assert.equal(continuity({...p},at,1),1);
  assert.equal(continuity({...p},()=>null,1),0);
  assert.equal(continuity({...p},(x,y)=>({...at(x,y),z:x<0?1:0}),1),-1);
  assert.equal(continuity({...p},(x,y)=>({...at(x,y),nx:1,nz:0}),1),-1);
});
