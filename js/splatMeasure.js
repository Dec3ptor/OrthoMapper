// Measurements use upright model coordinates. Camera transforms only enter picking.
import {polygonArea, perimeter, insidePolygon} from './measure.js';

export function segment(a,b,k=1) {
  const horizontal=Math.hypot(b[0]-a[0],b[1]-a[1])*k;
  const rise=(b[2]-a[2])*k;
  return {horizontal,rise,length:Math.hypot(horizontal,rise),
    grade:horizontal ? 100*rise/horizontal : null, degrees:Math.atan2(rise,horizontal)*180/Math.PI};
}

export function calibrate(a,b,metres) {
  const k=metres/segment(a,b).length;
  if (!(k>0 && Number.isFinite(k))) throw Error('Choose two different points and a positive distance.');
  return k;
}

// Reuse one projection buffer across the scan. Prefer the front layer inside
// the central 3 pixels, expanding to a nearby visible centre for sparse files.
export function snapIndex({S,n,visible,project,stride=1},x,y,radius=12) {
  let best=-1, depth=Infinity, band=Infinity;
  const p=[0,0,0];
  for(let i=0;i<n;i+=stride) {
    const j=i*16;
    if(S[j+3]<-2 || !visible(i) || !project(S[j],S[j+1],S[j+2],p)) continue;
    const d=(x-p[0])**2+(y-p[1])**2;
    if(!(d<=radius*radius))continue;
    const ring=Math.floor(Math.sqrt(d)/3);
    if(ring<band || (ring===band && p[2]<depth)) {
      best=j; depth=p[2]; band=ring;
    }
  }
  return best<0 ? -1 : best/16;
}

export function snap(scene,x,y,radius) {
  const j=snapIndex(scene,x,y,radius)*16, S=scene.S;
  return j<0 ? null : [S[j],S[j+1],S[j+2]];
}

function checkPolygon(points) {
  const turn=([x,y],b,c)=>(b[0]-x)*(c[1]-y)-(b[1]-y)*(c[0]-x);
  const next=i=>points[(i+1)%points.length];
  for(let i=0;i<points.length;i++) {
    const a=points[i],b=next(i);
    if(!segment(a,b).horizontal)throw Error('Remove duplicate corners.');
    for(let j=i+2;j<points.length;j++) {
      if(!i && j===points.length-1)continue;
      const c=points[j],d=next(j);
      const overlap=[0,1].every(t=>Math.max(Math.min(a[t],b[t]),Math.min(c[t],d[t]))<=
        Math.min(Math.max(a[t],b[t]),Math.max(c[t],d[t])));
      if(overlap && turn(a,b,c)*turn(a,b,d)<=0 && turn(c,d,a)*turn(c,d,b)<=0)
        throw Error('Outline crosses itself. Undo a corner.');
    }
  }
  if(!polygonArea(points))throw Error('Select a wider outline.');
}

export function footprint(points,k=1) {
  checkPolygon(points);
  return {area:polygonArea(points)*k*k,perimeter:perimeter(points)*k};
}

// Keep a bounded, deterministic sample per bin even for multi-million-splat scenes.
// Median centre heights describe visible material, never a hidden ground surface.
function samples({S,n,visible},size,bin) {
  const counts=new Uint32Array(size), pool=new Float64Array(size*31);
  let seed=123;
  for(let i=0;i<n;i++) {
    const j=16*i, x=S[j], y=S[j+1], z=S[j+2];
    if(S[j+3]<-2 || !visible(i) || !Number.isFinite(x+y+z)) continue;
    const b=bin(x,y);
    if(b<0 || b>=size)continue;
    const count=++counts[b];
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    const slot=count<=31 ? count-1 : Math.floor(seed/4294967296*count);
    if(slot<31)pool[b*31+slot]=z;
  }
  return Array.from(counts,(count,i)=>{
    if(count<3)return null;
    const v=pool.subarray(i*31,i*31+Math.min(count,31)).sort();
    return (v[(v.length-1)>>1]+v[v.length>>1])/2;
  });
}

export function section(scene,[a,b],k=1) {
  const dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy);
  if(!len)throw Error('Choose a line with horizontal length.');
  const heights=samples(scene,64,(x,y)=>{
    const u=x-a[0],v=y-a[1];
    if(Math.abs(u*dy-v*dx)>len*len/64)return -1;
    return Math.floor(64*(u*dx+v*dy)/(len*len));
  });
  return {length:len*k,width:len*k/32,relativeHeights:heights.map(z=>z===null?null:(z-a[2])*k)};
}

export function volume(scene,points,k=1,offset=0,resolution=32) {
  const stats=footprint(points,k);
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const x0=Math.min(...xs),y0=Math.min(...ys);
  const dx=(Math.max(...xs)-x0)/resolution,dy=(Math.max(...ys)-y0)/resolution;
  const heights=samples(scene,resolution**2,(x,y)=>{
    const a=Math.floor((x-x0)/dx),b=Math.floor((y-y0)/dy);
    return a<0 || b<0 || a>=resolution || b>=resolution ? -1 : b*resolution+a;
  });
  let above=0,below=0,total=0,valid=0;
  for(let i=0;i<heights.length;i++) {
    if(!insidePolygon(points,x0+(i%resolution+.5)*dx,y0+(Math.floor(i/resolution)+.5)*dy))continue;
    total++;
    if(heights[i]===null)continue;
    valid++;
    const delta=(heights[i]-points[0][2])*k-offset;
    above+=Math.max(0,delta); below+=Math.max(0,-delta);
  }
  if(!total || !valid)throw Error('Insufficient surface samples. Trace a larger or more densely captured region.');
  const cellArea=stats.area/total;
  return {...stats,above:above*cellArea,below:below*cellArea,coverage:valid/total,
    sampledArea:valid*cellArea,offset,resolution};
}

// The splat shader subtracts the horizontal model origin before applying vp.
// Clip in WebGPU's [0,1] depth range, then return CSS pixels.
export function cameraProjection(m,[ox,oy],width,height) {
  return (east,north,z,out)=>{
    const x=east-ox, y=north-oy;
    const w=m[3]*x+m[7]*y+m[11]*z+m[15];
    if(!(w>=0.05))return false;
    const depth=(m[2]*x+m[6]*y+m[10]*z+m[14])/w;
    if(!(depth>=0 && depth<=1))return false;
    out[0]=(1+(m[0]*x+m[4]*y+m[8]*z+m[12])/w)*width/2;
    out[1]=(1-(m[1]*x+m[5]*y+m[9]*z+m[13])/w)*height/2;
    out[2]=w;
    return Number.isFinite(out[0]+out[1]);
  };
}
