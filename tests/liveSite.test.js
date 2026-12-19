import test from 'node:test';
import assert from 'node:assert/strict';
import {sunVector} from '../js/liveEnvironment.js';
import {detectSurfaces,outline,terrain,obj} from '../js/siteGeometry.js';
import {regionCloud,quadrant,gather,combine,owned} from '../js/regions.js';
import {encodeGroups,decodeGroups} from '../js/objects.js';
import {writeDotSplat,readDotSplat} from '../js/splatfile.js';

function grid(fn){
  const a=[];
  for(let i=0;i<60;i++)for(let j=0;j<60;j++){
    a.push(...fn(i/5,j/5),1,-2,-2,-3,0,1,0,0,0,.4,.6,.5,0);
  }
  return {S:Float32Array.from(a),n:a.length/16,visible:()=>true};
}
test('planes separate by height and groups round-trip without touching samples',async()=>{
  const s=grid((x,y)=>[x,y,x>6?4:0]),copy=s.S.slice();
  const state=detectSurfaces(s);
  assert.equal(state.groups.length,3);
  assert.notEqual(state.labels[600],state.labels[3000]);
  assert.deepEqual((await decodeGroups(encodeGroups(s.S,state),s.S,s.n)).labels,state.labels);
  assert.deepEqual(copy,s.S);
});
test('vertical patches and tilted planes report pitch and approximate area',()=>{
  for(const fn of [(x,y)=>[x,0,y],(x,y)=>[x,x,y*.8],(x,y)=>[x,y,x*.5]]){
    const s=grid(fn),{groups,labels}=detectSurfaces(s);
    assert.match(groups[1].name,/90°|27°/);
    assert.ok(outline(s.S,labels,1).area>110);
  }
});
test('surface mesh preserves missing strips and rejects outliers and hidden faces',async()=>{
  const s=grid((x,y)=>[x,y,x<6?3:15]);
  s.visible=i=>i%60<45;
  const m=terrain(s);
  assert.ok(m.faces.length>100);
  assert.ok(m.vertices.every(p=>p[1]<10));
  assert.ok(m.faces.every(f=>new Set(f.map(i=>m.vertices[i][2])).size===1));
  assert.match(await obj(m,1).text(),/\nf 1 /);
});
test('upper and lower meshes use independent height quantiles',()=>{
  const s=grid((x,y)=>[Math.floor(x),Math.floor(y),(x*5)%2?2:0]);
  assert.ok(terrain(s,false).vertices[0][2]>terrain(s,true).vertices[0][2]);
});
test('regional overlap includes neighbouring points but assigns every output once',async()=>{
  const s=grid((x,y)=>[x,y,0]),centre=[6,6],parts=[];
  const xyz=new Float32Array(s.n*3);
  for(let i=0;i<s.n;i++)xyz.set(s.S.subarray(i*16,i*16+3),i*3);
  for(let id=0;id<4;id++){
    const ids=owned(s.S,s.n,centre,id);
    assert.equal(ids.length,900);
    const cloud=regionCloud({n:s.n,xyz},{centre,span:12,id});
    assert.ok(cloud.n>ids.length);
    const data=gather(s.S,ids);
    const joined=combine(s,data,centre,id);
    assert.equal(joined.n,s.n);
    assert.equal(owned(joined.S,joined.n,centre,id).length,900);
    parts.push(writeDotSplat(data,ids.length));
  }
  assert.equal(readDotSplat(await new Blob(parts).arrayBuffer()).n,s.n);
  assert.equal(quadrant(6,6,centre),3);
});
test('solar direction in ENU is normalised and follows local solar time',()=>{
  for(const lat of [-38,0,49]){
    for(const h of [0,6,12,18])assert.ok(Math.abs(Math.hypot(...sunVector(h,lat,81))-1)<1e-6);
    assert.ok(sunVector(6,lat,81)[0]>.99);
    assert.ok(sunVector(0,lat,81)[2]<0);
  }
  assert.ok(sunVector(12,-38,355)[2]>sunVector(12,-38,172)[2]);
});

import {pointPreview} from '../js/pointPreview.js';
test('software fallback draws and selects the nearest visible point',t=>{
  const prev=globalThis.document,ro=globalThis.ResizeObserver;
  t.after(()=>{globalThis.document=prev;globalThis.ResizeObserver=ro;});
  let pixels;
  const ctx={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
    putImageData:image=>pixels=image.data,fillRect(){},drawImage(){}};
  const canvas={clientWidth:80,clientHeight:40,getContext:type=>type==='2d'?ctx:null,remove(){}};
  globalThis.document={createElement:()=>({...canvas})};
  globalThis.ResizeObserver=class{observe(){}disconnect(){}};
  const v=pointPreview(canvas),S=new Float32Array(32);
  S[12]=1;S[29]=1;S[18]=.1;
  v.update(S,2);
  assert.ok(pixels.some(Boolean));
  v.scene(false).paint(()=>false);
  assert.ok(!pixels.some(Boolean));
  v.close();
});
