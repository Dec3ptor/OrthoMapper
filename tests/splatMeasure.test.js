import {test} from 'node:test';
import assert from 'node:assert/strict';
import {segment,calibrate,volume,footprint,section,snap,cameraProjection} from '../js/splatMeasure.js';
import {pointPreview} from '../js/pointPreview.js';

function scene(points) {
  const S=new Float32Array(points.length*16);
  points.forEach((p,i)=>S.set(p,i*16));
  return {S,n:points.length,visible:()=>true};
}
const square=[[0,0,2],[4,0,2],[4,4,2],[0,4,2]];
test('calibration uses slope length and scales footprint quadratically',()=>{
  const a=[0,0,4],b=[3,0,0], k=calibrate(a,b,10);
  const m=segment(a,b,k);
  assert.equal(m.length,10);
  assert.equal(m.rise,-8);
  assert.equal(m.horizontal,6);
  assert.equal(segment(a,[0,0,10]).grade,null);
  assert.deepEqual(footprint(square,k),{area:64,perimeter:32});
  assert.throws(()=>calibrate(a,a,1));
  assert.throws(()=>calibrate(a,b,-1));
  assert.throws(()=>footprint([square[0],square[2],square[3],square[1]]));
});
test('basin volume scales cubically, respects offset and separates material above level',()=>{
  const pts=[];
  for(let i=0;i<1024;i++)for(const z of [0,0,0,100])pts.push([(i%32+.5)/8,(Math.floor(i/32)+.5)/8,z]);
  const v=volume(scene(pts),square,2);
  assert.equal(v.coverage,1);
  assert.equal(v.below,256);
  assert.equal(v.above,0);
  const raised=volume(scene(pts),square,2,-5);
  assert.equal(raised.above,64);
  assert.equal(raised.below,0);
});
test('gaps, hidden points and synthetic completion splats do not add volume',()=>{
  const points=[];
  for(let i=0;i<4;i++)for(let j=0;j<3;j++)points.push([i%2*2+1,i<2?1:3,0,i===2?-9:1]);
  const v=volume({...scene(points),n:9,visible:i=>i<3||i>=6},square,1,0,2);
  assert.equal(v.coverage,.25);
  assert.equal(v.below,8);
  assert.equal(v.sampledArea,4);
  assert.throws(()=>volume(scene([]),square));
});
test('profile uses relative elevations with explicit missing bins',()=>{
  const s=section(scene([[.5,0,4],[.5,0,5],[.5,0,6],[.5,3,100]]),[[0,0,2],[64,0,1]],2);
  assert.equal(s.relativeHeights[0],6);
  assert.equal(s.relativeHeights[1],null);
  assert.equal(s.length,128);
});
test('perspective snapping handles model origin, depth, hidden samples and camera motion',()=>{
  const m=[1,0,0,0,0,1,0,0,0,0,.5,1,0,0,0,0];
  const s=scene([[10,20,8],[10,20,-3],[10,20,2],[10,20,1]]);
  s.visible=i=>i!==3;
  s.project=cameraProjection(m,[10,20],400,200);
  assert.deepEqual(snap(s,200,100),[10,20,2]);
  assert.equal(snap(s,150,100),null);
  s.project=cameraProjection(m,[10.5,20],400,200);
  assert.deepEqual(snap(s,150,100),[10,20,2]);
});
test('WebGL preview aligns projection with canvas, orbit and zoom',t=>{
  const gl=new Proxy({getProgramParameter:()=>true},{get:(g,k)=>g[k]||(()=>{})});
  globalThis.ResizeObserver=class {observe(){} disconnect(){}};
  t.after(()=>delete globalThis.ResizeObserver);
  const canvas={clientWidth:400,clientHeight:200,getContext:()=>gl,setPointerCapture(){},remove(){}};
  const s=scene([[-1,0,0],[1,0,0]]);
  const v=pointPreview(canvas);v.update(s.S,s.n);
  assert.deepEqual(snap(v.scene(false),290,100),[1,0,0]);
  canvas.onwheel({preventDefault(){},deltaY:-Math.log(2)*1000});
  assert.deepEqual(snap(v.scene(false),380,100),[1,0,0]);
  canvas.onpointerdown({clientX:0,clientY:0});
  canvas.onpointermove({clientX:Math.PI*100,clientY:0});
  assert.deepEqual(snap(v.scene(false),20,100),[1,0,0]);
  v.close();
});

import {measurePanel} from '../js/measurePanel.js';
test('panel ignores drags, supports taps, calibration, undo and close',t=>{
  const controls=new Map();
  const element=()=>({classList:{add(){},remove(){}},append(){},replaceChildren(){},prepend(b){controls.set('start',b);},
    setAttribute(){},removeAttribute(){},querySelector(q){
      if(!controls.has(q))controls.set(q,element());
      return controls.get(q);
    }});
  globalThis.document={createElement:element,createElementNS:element};
  t.after(()=>delete globalThis.document);
  const root=element(), handlers={};
  root.addEventListener=(key,fn)=>handlers[key]=fn;
  const canvas={getBoundingClientRect:()=>({left:0,top:0})};
  const s={...scene([[0,0,0],[50,0,0]]),canvas,project(x,y,z,out){out.splice(0,3,x,y,z);return true;}};
  const panel=measurePanel(root,()=>s);
  const el=q=>controls.get(q);
  panel.draw();
  el('select').value='scale';
  el('start').onclick();
  function tap(x,drag=false){
    const e={isPrimary:true,pointerId:1,button:0,target:canvas,clientX:x,clientY:0};
    handlers.pointerdown(e);
    if(drag)handlers.pointermove({...e,clientY:20});
    handlers.pointerup(e);
  }
  tap(0,true);
  assert.equal(el('[data-undo]').disabled,true);
  tap(0);tap(50);
  el('input').valueAsNumber=5;el('[data-apply]').onclick();
  assert.match(el('output').textContent,/3D 5 m/);
  assert.equal(el('[data-export]').disabled,false);
  el('[data-undo]').onclick();
  assert.equal(el('[data-export]').disabled,true);
  el('[data-close]').onclick();
  assert.equal(panel.active(),false);
});
