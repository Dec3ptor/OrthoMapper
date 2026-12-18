import test from 'node:test';
import assert from 'node:assert/strict';
import {surfaceGuide} from '../js/splatSurface.js';
import {initSplats, SF, logit} from '../js/splat.js';

const cams=[-0.6,0,0.6].map(x=>({C:[x,0,0],R:[1,0,0,0,1,0,0,0,1],w:160,h:160,cx:80,cy:80,f:120}));
const xyz=[];
for(let i=-30;i<=30;i++) for(let j=-30;j<=30;j++) xyz.push(i*.04,j*.04,2);
const cloud={xyz:new Float32Array(xyz),n:xyz.length/3,spacing:.04};
const guide=surfaceGuide(cloud,cams);
function sample(){
  const {S,n}=initSplats({n:100,xyz:new Float32Array(300),spacing:.04},100);
  for(let i=0;i<n;i++) {S[i*SF+2]=2; S[i*SF+6]=Math.log(.05);}
  return {S,n};
}

test('only prune faint splats in front of multiple reliable surfaces',()=>{
  const {S,n}=sample();
  S[2]=1.35; S[3]=logit(.1);
  S[SF+2]=2.8; S[SF+3]=logit(.1);
  S[2*SF+2]=1.35;
  const r=guide.refine(S,n,new Float32Array(n).fill(1));
  assert.equal(r.removed,1);
  assert.equal(r.drop[0],1);
  assert.equal(r.drop[1],0);
  assert.equal(r.drop[2],0);
  assert.ok(r.flattened>0);
  assert.ok(S[3*SF+6]<Math.log(.05));
  assert.equal(surfaceGuide(cloud,[cams[0],cams[0],cams[0]]).refine(S,n,new Float32Array(n)).removed,0);
  assert.equal(surfaceGuide(cloud,[]).refine(S,n,new Float32Array(n)).removed,0);
});

test('confidence distinguishes unsupported views and keeps inferred fills separate',()=>{
  const {S,n}=sample();
  for(let i=0;i<n;i++) S[i*SF]=i%2?-.05:.05;
  S[2*SF+2]=2.8;
  const copy=S.slice();
  const {confidence,fill}=guide.finish(S,n);
  assert.equal(confidence[0],255);
  assert.equal(confidence[2],0);
  assert.equal(fill.length,SF);
  assert.ok(Math.abs(fill[0])<1e-5);
  assert.deepEqual(S,copy);
  S[0]=0;
  assert.equal(guide.finish(S,n).fill.length,0);
  assert.equal(surfaceGuide(cloud,[cams[0]]).finish(S,n).fill.length,0);
});

test('trim only the end crossing a measured step and preserve the other endpoint',()=>{
  const pts=[];
  for(let i=-75;i<=75;i++) for(let j=-45;j<=45;j++) pts.push(i*.025,j*.025,i>12?3:2);
  const step={xyz:new Float32Array(pts),n:pts.length/3,spacing:.025};
  const views=cams.map(c=>({...c,C:[0,c.C[0],0]}));
  const {S,n}=sample();
  S[4]=Math.log(.4); S.set([1,0,0,0],8);
  const original=S.slice();
  const r=surfaceGuide(step,views).refine(S,n,new Float32Array(n));
  assert.equal(r.clipped,1);
  assert.ok(S[0]<0 && S[4]<original[4]);
  assert.ok(Math.abs(S[0]-2*Math.exp(S[4])+.8)<1e-6);
  const unknown=surfaceGuide(cloud,[]).refine(original,n,new Float32Array(n));
  assert.equal(unknown.clipped,0);
  assert.equal(original[0],0);
});
