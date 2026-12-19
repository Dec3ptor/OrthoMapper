import {test} from 'node:test';
import assert from 'node:assert/strict';
import {newGroups,grow,bounds,objectStyle,encodeGroups,decodeGroups} from '../js/objects.js';
import {alignThin} from '../js/splatSurface.js';
import {quatRot} from '../js/splat.js';
import {snapIndex} from '../js/splatMeasure.js';

function model() {
  const n=9,S=new Float32Array(16*n);
  for(let i=0;i<n;i++)S.set([i,0,0,3,0,0,-1,0,1,0,0,0,.3,.4,.1],16*i);
  S[16*4+12]=1;
  S[16*5]=23;
  return {S,n,visible:()=>true};
}
test('growth respects colour, connectivity, prior assignments and hidden samples',()=>{
  const s=model(), m=newGroups(s.n);
  grow(s,0,m.labels,1);
  assert.deepEqual([...m.labels],[1,1,1,1,0,0,0,0,0]);
  assert.deepEqual(bounds(s.S,m.labels,1,2),{count:4,dimensions:[6,0,0]});
  m.labels.fill(0);m.labels[2]=2;
  grow({...s,visible:i=>i!==1},0,m.labels,1);
  assert.deepEqual([...m.labels.slice(0,3)],[1,0,2]);
});
test('perpendicular surfaces do not join, even with matching colour',()=>{
  const s=model(),m=newGroups(s.n);
  s.S.set([Math.SQRT1_2,Math.SQRT1_2,0,0],24);
  grow(s,0,m.labels,1);
  assert.equal(m.labels[1],0);
  assert.equal(m.labels[0],1);
});
test('binary groups round trip and reject changed ordering, invalid IDs and truncated files',async()=>{
  const {S,n}=model(),m=newGroups(n);
  m.groups[1]={name:'Tōtara',colour:'#ff0011',hidden:true};m.labels[0]=1;
  const file=encodeGroups(S,m);
  assert.deepEqual(await decodeGroups(file,S,n),m);
  const other=S.slice();other[0]=1;other[16]=0;
  await assert.rejects(decodeGroups(file,other,n));
  await assert.rejects(decodeGroups(file.slice(0,-3),S,n));
  m.labels[2]=4;
  await assert.rejects(decodeGroups(encodeGroups(S,m),S,n));
});
test('isolation and colour are reversible, with no change to model coordinates',()=>{
  const {S,n}=model(),m=newGroups(n),original=S.slice();
  m.groups[1].colour='#ff0000';m.labels[0]=1;
  const style=objectStyle(m,1,true,false);
  assert.deepEqual(style(0),[1,0,0]);assert.equal(style(1),false);
  m.groups[1].hidden=true;assert.equal(objectStyle(m,1,false,true)(0),false);
  assert.deepEqual(S,original);
});
test('point selection returns the exact index of the nearest visible layer',()=>{
  const s=model();
  s.project=(x,y,z,p)=>{p[0]=20;p[1]=10;p[2]=x;return true;};
  s.visible=i=>i>0;
  assert.equal(snapIndex(s,20,10),1);
  assert.equal(snapIndex(s,200,10),-1);
});
test('normal refinement reduces angular residual, respects normal sign and resets only rotation state',()=>{
  const {S}=model(),A=new Float32Array(32).fill(2), R=quatRot(1,0,0,0);
  const p={nx:.2,ny:0,nz:Math.sqrt(.96)};
  const reversed=S.slice();
  assert.ok(alignThin(S,0,R,2,p,255,A));
  assert.ok(alignThin(reversed,0,R,2,{nx:-p.nx,ny:0,nz:-p.nz},255));
  assert.deepEqual(S,reversed);
  const q=S.slice(8,12),T=quatRot(...q);
  assert.ok(T[2]*p.nx+T[8]*p.nz>p.nz);
  assert.ok(Math.abs(Math.hypot(...q)-1)<1e-6);
  assert.ok(A.every((v,i)=>v===(i>=16&&i<24?0:2)));
});
test('uncertain, thick and strongly inconsistent surfaces are left alone',()=>{
  const {S}=model(),R=quatRot(1,0,0,0),p={nx:.2,ny:0,nz:Math.sqrt(.96)};
  assert.equal(alignThin(S,0,R,2,p,100),false);
  assert.equal(alignThin(S,0,R,2,{nx:1,ny:0,nz:0},255),false);
  S[6]=0;
  assert.equal(alignThin(S,0,R,2,p,255),false);
});

import {writeDotSplat,readDotSplat} from '../js/splatfile.js';
test('compact object export sorts selected indices, applies tint and keeps source intact',async()=>{
  const {S}=model();S[16*3+3]=5;
  const original=S.slice();
  const blob=writeDotSplat(S,2,new Uint32Array([1,3]),[0,1,0]);
  assert.equal(blob.size,64);
  const result=readDotSplat(await blob.arrayBuffer());
  assert.equal(result.S[0],3);
  assert.equal(result.S[16],1);
  assert.deepEqual([...result.S.slice(12,15)],[0,1,0]);
  assert.deepEqual(S,original);
});

import {objectPanel} from '../js/objectPanel.js';
test('object controls select, hide, undo and restore the viewer on exit',t=>{
  const controls=new Map(),listeners={};
  const element=()=>({classList:{add(){},remove(){}},append(){},prepend(b){controls.set('start',b);},
    getContext(){return {};},setAttribute(){},replaceChildren(){},querySelector(q){
      if(!controls.has(q))controls.set(q,element());
      return controls.get(q);
    }});
  globalThis.document={createElement:element};
  globalThis.Option=class {};
  t.after(()=>{delete globalThis.document;delete globalThis.Option;});
  const root=element(),s=model();
  root.addEventListener=(key,fn)=>listeners[key]=fn;
  s.canvas={getBoundingClientRect:()=>({left:0,top:0})};
  s.project=(x,y,z,out)=>{out.splice(0,3,x*30,10,1);return true;};
  let style;
  s.paint=fn=>style=fn;
  const panel=objectPanel(root,()=>s);
  controls.get('[type=range]').value=10;
  panel.draw();controls.get('start').onclick();
  const ev={isPrimary:true,pointerId:5,target:s.canvas,button:0,clientX:0,clientY:10};
  listeners.pointerdown(ev);listeners.pointerup(ev);
  assert.match(controls.get('output').textContent,/4 splats/);
  controls.get('[data-hide]').onclick();assert.equal(style(0),false);
  controls.get('[data-hide]').onclick();assert.ok(style(0));
  controls.get('[data-undo]').onclick();assert.equal(style(0),null);
  panel.close();assert.equal(style,null);
});
