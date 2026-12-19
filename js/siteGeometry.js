import {eigSym3} from './splat.js';

// Keep the grid insensitive to isolated floaters. All coordinates stay in the
// source model frame. Nothing interpolated by the viewer is passed in.
export function envelope(data,n,stride=16) {
  const axes=[[],[],[]];
  for(let i=0;i<n;i+=Math.max(1,Math.ceil(n/30000))){
    const o=i*stride;
    if((stride===16&&data[o+3]<-2)||!Number.isFinite(data[o]+data[o+1]+data[o+2]))continue;
    for(let a=0;a<3;a++)axes[a].push(data[o+a]);
  }
  if(!axes[0].length)throw Error('No usable points.');
  for(const a of axes)a.sort((x,y)=>x-y);
  const cut=Math.floor(axes[0].length*.005);
  const lo=axes.map(a=>a[cut]),hi=axes.map(a=>a[a.length-1-cut]);
  const span=Math.max(...hi.map((x,i)=>x-lo[i]));
  if(!span)throw Error('Insufficient spatial extent.');
  return {lo,hi,span};
}

function fit(c) {
  const E=new Float64Array(9),L=new Float64Array(3);
  eigSym3(c.cov,E,L);
  let m=L[0]<L[1]?0:1;
  if(L[2]<L[m])m=2;
  const mid=Math.min(L[(m+1)%3],L[(m+2)%3]);
  if(mid>0&&L[m]<.085*mid)c.normal=[E[m],E[m+3],E[m+6]];
}
const dot=(u,v)=>u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
const key=(x,y,z)=>(x*256+y)*256+z;
export function detectSurfaces({S,n,visible},detail=1) {
  const {lo,hi,span}=envelope(S,n);
  const step=span/Math.max(6,Math.min(76,Math.sqrt(n/24)*detail));
  const coord=(v,j)=>Math.floor((v-lo[j])/step+.5);
  const cells=new Map(),labels=new Uint16Array(n),groups=[{name:'Unassigned'}];
  function visit(callback){
    for(let i=0;i<n;i++){
      const o=i*16,x=S[o],y=S[o+1],z=S[o+2];
      if(S[o+3]<-2||!visible(i)||!Number.isFinite(x+y+z))continue;
      const a=coord(x,0),b=coord(y,1),d=coord(z,2);
      if(Math.min(a,b,d)<-1||Math.max(a,b,d)>80)continue;
      callback(key(a,b,d),x,y,z,i);
    }
  }
  visit((k,x,y,z)=>{
    let c=cells.get(k);
    if(!c){
      if(cells.size>=55000)return;
      c={p:[0,0,0],cov:[0,0,0,0,0,0],k,n:0};cells.set(k,c);
    }
    const p=c.p,v=c.cov,dx=x-p[0],dy=y-p[1],dz=z-p[2];
    ++c.n;p[0]+=dx/c.n;p[1]+=dy/c.n;p[2]+=dz/c.n;
    v[0]+=dx*(x-p[0]);v[1]+=dx*(y-p[1]);v[2]+=dx*(z-p[2]);
    v[3]+=dy*(y-p[1]);v[4]+=dy*(z-p[2]);v[5]+=dz*(z-p[2]);
  });
  for(const c of cells.values())if(c.n>=6)fit(c);
  const seeds=[...cells.values()].filter(c=>c.normal).sort((a,b)=>b.n-a.n);
  for(const seed of seeds){
    if(seed.used||groups.length>128)continue;
    const queue=[seed],u=seed.normal;
    seed.used=true;
    for(const c of queue)for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)for(let k=-1;k<=1;k++){
      const t=cells.get(c.k+key(i,j,k));
      if(!t?.normal||t.used||Math.abs(dot(t.normal,u))<.965)continue;
      if(Math.abs(dot(u,t.p)-dot(u,seed.p))>.32*step)continue;
      t.used=true;queue.push(t);
    }
    if(queue.length<3)continue;
    const pitch=Math.acos(Math.min(1,Math.abs(u[2])))*180/Math.PI;
    const kind=pitch>75?'Wall-like':pitch>10?'Slope':seed.p[2]<lo[2]+.25*(hi[2]-lo[2])?'Low flat':'Flat';
    for(const c of queue)c.id=groups.length;
    groups.push({name:kind+' '+groups.length+' · '+Math.round(pitch)+'°'});
  }
  visit((k,x,y,z,i)=>{labels[i]=cells.get(k)?.id||0;});
  return {labels,groups};
}

// Project to the dominant plane and trace a convex outline. The estimate
// includes holes and concavities, so label it explicitly as a hull.
export function outline(S,labels,id) {
  const ids=[];
  for(let i=0;i<labels.length;i++)if(labels[i]===id)ids.push(i*16);
  if(ids.length<3)return null;
  // Drop the axis most parallel to the plane normal. This also handles
  // diagonal walls whose two widest world axes are collinear in plan.
  const c={cov:[0,0,0,0,0,0]},p=[0,0,0];
  for(const o of ids)for(let a=0;a<3;a++)p[a]+=S[o+a]/ids.length;
  for(const o of ids){
    let k=0;
    for(let a=0;a<3;a++)for(let b=a;b<3;b++)c.cov[k++]+=(S[o+a]-p[a])*(S[o+b]-p[b]);
  }
  fit(c);
  if(!c.normal)return null;
  const [x,y]=[0,1,2].sort((a,b)=>Math.abs(c.normal[a])-Math.abs(c.normal[b]));
  ids.sort((a,b)=>S[a+x]-S[b+x]||S[a+y]-S[b+y]);
  function half(list){
    const h=[];
    for(const o of list){
      while(h.length>1){
        const a=h[h.length-2],b=h[h.length-1];
        if((S[b+x]-S[a+x])*(S[o+y]-S[a+y])>(S[b+y]-S[a+y])*(S[o+x]-S[a+x]))break;
        h.pop();
      }
      h.push(o);
    }
    h.pop();return h;
  }
  const points=half(ids).concat(half(ids.reverse())).map(o=>[S[o],S[o+1],S[o+2]]);
  let area=[0,0,0];
  for(let i=0;i<points.length;i++){
    const a=points[i],b=points[(i+1)%points.length];
    for(let j=0;j<3;j++)area[j]+=a[(j+1)%3]*b[(j+2)%3]-a[(j+2)%3]*b[(j+1)%3];
  }
  return {points,area:Math.hypot(...area)/2};
}

export function terrain({S,n,visible},low=true){
  const {lo,span}=envelope(S,n);
  const res=Math.max(4,Math.min(160,Math.floor(Math.sqrt(n/6)))),step=span/res;
  const bins=new Map(),vertices=[],faces=[],index=new Map();
  for(let i=0;i<n;i++){
    const o=i*16;
    if(S[o+3]<-2||!visible(i)||!Number.isFinite(S[o]+S[o+1]+S[o+2]))continue;
    const x=Math.round((S[o]-lo[0])/step),y=Math.round((S[o+1]-lo[1])/step);
    if(x<0||y<0||x>res||y>res)continue;
    const k=y*256+x;
    if(!bins.has(k))bins.set(k,[]);
    const bin=bins.get(k);
    if(bin.length<96)bin.push(S[o+2]);
  }
  for(const [k,b] of bins){
    b.sort((a,b)=>a-b);
    index.set(k,vertices.length);
    vertices.push([lo[0]+(k%256)*step,lo[1]+(k>>8)*step,b[Math.floor((b.length-1)*(low ? .15 : .85))]]);
  }
  function triangle(a,b,c){
    if(a==null||b==null||c==null)return;
    const z=[vertices[a][2],vertices[b][2],vertices[c][2]];
    if(Math.max(...z)-Math.min(...z)<2*step)faces.push([a,b,c]);
  }
  for(const [k,a] of index){
    const b=index.get(k+1),c=index.get(k+256),d=index.get(k+257);
    if(d!=null){triangle(a,b,d);triangle(a,d,c);}else triangle(a,b,c);
  }
  return {vertices,faces};
}
export function obj({vertices,faces},scale){
  return new Blob(['# OrthoMapper estimated surface, Z up\n',
    ...vertices.map(p=>'v '+p.map(x=>x*scale).join(' ')+'\n'),
    ...faces.map(f=>'f '+f.map(i=>i+1).join(' ')+'\n')],{type:'text/plain'});
}
