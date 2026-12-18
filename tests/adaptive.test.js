import test from 'node:test';
import assert from 'node:assert/strict';
import { adaptFootprints, initSplats, densify, SF, HF, sigmoid, pruneLowest } from '../js/splat.js';
import { SPLATS, splatModel, splatMade } from '../js/model3d.js';

test('thinning expands along the surface but respects edges and thickness', () => {
  const { S } = initSplats({ n: 3, spacing: 1, xyz: [0,0,0, 3,0,0, 0,3,0], rgb: [0,0,0, 255,255,255, 0,0,0] }, 3);
  const before = S.slice();
  adaptFootprints(S, 3, 1, 1);
  assert.deepEqual(S, before);
  adaptFootprints(S, 3, 1, 9);
  assert.ok(Math.abs(Math.exp(S[4]) - 1.26) < 1e-5);
  assert.ok(Math.abs(Math.exp(S[5]) - 3) < 1e-5);
  assert.equal(S[6], before[6]);
});

test('clone preserves centre opacity and clears just the GPU opacity moments', () => {
  const { S } = initSplats({ n: 1, xyz: [0,0,1] }, 1);
  const A = new Float32Array(2*SF).fill(2);
  for (const logit of [-4,0,3,80]) {
    S[3] = logit;
    const r = densify(S,A,1,[1],{grow:1,small:1,big:10,correctOpacity:true});
    assert.equal(r.cloned,1);
    assert.ok(Number.isFinite(r.S[3]));
    assert.equal(r.S[3],r.S[SF+3]);
    assert.ok(Math.abs(1-(1-sigmoid(r.S[3]))**2-sigmoid(logit)) < 1e-6);
    assert.deepEqual([...r.A.slice(0,8)],[2,2,2,0,2,2,2,0]);
    assert.equal(r.A[19],2);
    assert.ok(r.A.slice(2*SF).every(x=>x===0));
  }
});

test('at capacity, preserve unchanged buffers and compact each surviving run with its moments', () => {
  const n = 100, S = new Float32Array(n*SF), A = new Float32Array(n*2*SF);
  const H = new Float32Array(n*HF), HA = new Float32Array(n*2*HF);
  const opts = {grow:20,maxN:n,small:1,big:2,H,HA};
  for (const a of [S,A,H,HA]) for (let i=0;i<n;i++) a[i*a.length/n]=i;
  const keep = densify(S,A,n,null,opts);
  assert.equal(keep.S,S);
  assert.equal(keep.A,A);
  const gone = [0,17,18,55,99];
  for (const i of gone) S[i*SF+3]=-20;
  const r = densify(S,A,n,null,opts);
  const ids = Array.from({length:n},(_,i)=>i).filter(i=>!gone.includes(i));
  for (const a of [r.S,r.A,r.H,r.HA]) assert.deepEqual(ids.map((_,i)=>a[i*a.length/r.n]),ids);
});

test('selection matches full sorting for random, sorted and tied scores', () => {
  const n = 2039;
  for (const f of [i=>i, i=>n-i, i=>i%11, i=>(i*1237)%n, ()=>1]) {
    const scores = Float32Array.from({length:n},(_,i)=>f(i));
    const ids = Array.from(scores.keys()).sort((i,j)=>scores[i]-scores[j]);
    for (const frac of [0.01,0.3,0.5,0.99,1]) {
      const expected = new Uint8Array(n);
      for (const i of ids.slice(0,Math.floor(n*frac))) expected[i]=1;
      assert.deepEqual(pruneLowest(scores,n,frac),expected);
    }
  }
});

test('adaptive phone scan uses depth, keeps its own cache and respects manual depth override', async () => {
  const cloud = {n:2,xyz:new Float32Array([0,0,0,1,0,0]),rgb:new Uint8Array(6),spacing:0.1};
  let args;
  const p = {mobile:true,scan:{cloud,views:[{C:[0,0,1]}]},gpuStatus:async()=>({ok:true}),
    pool:{run:async(_,a)=>{args=a;return {loss:0,n:2};}}};
  await splatModel(p,'adaptive');
  assert.ok(args.adaptive && args.depth>0 && args.errGrow);
  assert.equal(args.previewLimit,0);
  assert.equal(args.decodedBudget,64*1024*1024);
  assert.equal(p.cache3d.splatRun,null);
  p.liveSplatPreview=true;
  await splatModel(p,'adaptive',undefined,true);
  assert.equal(args.previewLimit,32768);
  assert.equal(args.side,SPLATS.fastfine.phone.side);
  assert.ok(args.steps<SPLATS.fastfine.phone.steps);
  assert.ok(splatMade(p,'adaptive') && !splatMade(p,'standard'));
  p.splatDepth=0; p.splatShorten=true;
  await splatModel(p,'adaptive');
  assert.equal(args.depth,0);
  assert.ok(splatMade(p,'adaptive',false) && splatMade(p,'adaptive',true));
});

test('rebuild bypasses a saved result but failure keeps it available', async()=>{
  const cloud={n:1,xyz:new Float32Array(3),rgb:new Uint8Array(3),spacing:.1};
  let calls=0;
  const project={mobile:true,scan:{cloud,views:[{C:[0,0,1]}]},gpuStatus:async()=>({ok:true}),
    pool:{run:async()=>{if(++calls===2) throw Error('cancelled');return {loss:0,n:calls};}}};
  const first=await splatModel(project,'adaptive');
  await assert.rejects(splatModel(project,'adaptive',undefined,true),/cancelled/);
  assert.equal(await splatModel(project,'adaptive'),first);
  assert.equal((await splatModel(project,'adaptive',undefined,true)).n,3);
});

test('preview reads bounded, ordered blocks and cannot edit the training buffer', async()=>{
  const {SplatGPU} = await import('../js/gpusplat.js');
  const {previewData} = await import('../js/splat.js');
  const oldUsage = globalThis.GPUBufferUsage, oldMode = globalThis.GPUMapMode;
  globalThis.GPUBufferUsage = {MAP_READ:1,COPY_DST:2};
  globalThis.GPUMapMode = {READ:1};
  try {
    for (const n of [101, 256, 257, 3001]) {
      const S = new Float32Array(n*SF);
      for(let i=0;i<n;i++) { S[i*SF]=i; S[i*SF+8]=1; S[i*SF+7]=2; }
      const before = S.slice(), limit = 256;
      const bytes = new Uint8Array(Math.min(n,limit)*SF*4);
      const rb = {mapAsync:async()=>{},getMappedRange:()=>bytes.buffer,unmap(){}};
      const device = {queue:{submit(){}},createCommandEncoder:()=>({
        copyBufferToBuffer(src,a,dst,b,len) { bytes.set(new Uint8Array(src.buffer,a,len),b); },
        finish(){}
      })};
      const sample = await SplatGPU.prototype.preview.call({device,n,S,rb:{get:()=>rb}},limit);
      const D = previewData(sample,n);
      assert.equal(D.length,Math.min(n,limit)*SF);
      assert.ok(D.every(Number.isFinite));
      for(let j=SF;j<D.length;j+=SF) assert.ok(D[j]>D[j-SF]);
      assert.deepEqual(S,before);
    }
  } finally {
    if (oldUsage === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage=oldUsage;
    if (oldMode === undefined) delete globalThis.GPUMapMode; else globalThis.GPUMapMode=oldMode;
  }
});

test('initial and checkpoint previews leave the full training state intact', async()=>{
  const {samplePreview,previewData}=await import('../js/splat.js');
  const S=new Float32Array(17*SF);
  for(let i=0;i<17;i++){ S[i*SF]=i; S[i*SF+7]=3; S[i*SF+8]=1; }
  const before=S.slice();
  for(const max of [4,17,50]){
    const sample=samplePreview(S,17,max);
    const D=previewData(sample,17);
    assert.equal(D.length,Math.min(max,17)*SF);
    assert.ok(D.every(Number.isFinite));
    assert.deepEqual(S,before);
  }
});
