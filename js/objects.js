import {quatRot} from './splat.js';

// Dense labels require two bytes per trained Gaussian. Label zero is background.
export function newGroups(n) {
  return {labels:new Uint16Array(n), groups:[{name:'Unassigned'},{name:'Object 1'}]};
}

function thinAxis(S,o,R) {
  let a=S[o+4]<S[o+5]?0:1;
  if(S[o+6]<S[o+4+a])a=2;
  if(S[o+4+a]+0.4>Math.min(S[o+4+(a+1)%3],S[o+4+(a+2)%3]))return -1;
  quatRot(S[o+8],S[o+9],S[o+10],S[o+11],R);
  return a;
}

// Flood connected occupied cells. Compare against the seed, so colour drift
// cannot walk the selection across an entire scene. Visit each cell once.
export function grow({S,n,visible},seed,labels,id,tolerance=1) {
  const o=seed*16, x=S[o], y=S[o+1], z=S[o+2];
  const scales=[S[o+4],S[o+5],S[o+6]].sort((a,b)=>a-b);
  const step=Math.exp(scales[1])*1.25*tolerance;
  if(!(step>0 && Number.isFinite(step)))return;
  const R=new Float64Array(9),T=new Float64Array(9),a=thinAxis(S,o,R);
  const size=2**Math.ceil(Math.log2(Math.max(2,n))),mask=size-1;
  const heads=new Int32Array(size),next=new Int32Array(n),queue=new Int32Array(n);
  const hash=(u,v,w)=>(Math.imul(u,73856093)^Math.imul(v,19349663)^Math.imul(w,83492791))&mask;
  const cell=(i,j)=>Math.floor((S[i*16+j]-S[o+j])/step+.5);
  for(let i=0;i<n;i++){
    const p=i*16;
    if(!visible(i)||S[p+3]<-2||(labels[i]&&labels[i]!==id))continue;
    const dr=S[p+12]-S[o+12],dg=S[p+13]-S[o+13],db=S[p+14]-S[o+14];
    if(dr*dr+dg*dg+db*db>(.22*tolerance)**2)continue;
    if(a>=0){
      const b=thinAxis(S,p,T);
      if(b>=0 && Math.abs(R[a]*T[b]+R[a+3]*T[b+3]+R[a+6]*T[b+6])<.85)continue;
      if(Math.abs((S[p]-x)*R[a]+(S[p+1]-y)*R[a+3]+(S[p+2]-z)*R[a+6])>2*step)continue;
    }
    const h=hash(cell(i,0),cell(i,1),cell(i,2));
    next[i]=heads[h];heads[h]=i+1;
  }
  let end=0;
  function visit(u,v,w) {
    const h=hash(u,v,w);
    let prev=-1,found=false;
    for(let i=heads[h]-1;i>=0;i=next[i]-1) {
      if(cell(i,0)!==u||cell(i,1)!==v||cell(i,2)!==w){prev=i;continue;}
      if(prev<0)heads[h]=next[i];else next[prev]=next[i];
      labels[i]=id;
      if(!found){queue[end++]=i;found=true;}
    }
  }
  visit(0,0,0);
  for(let k=0;k<end;k++){
    const i=queue[k],u=cell(i,0),v=cell(i,1),w=cell(i,2);
    for(let l=-1;l<=1;l++)for(let m=-1;m<=1;m++)for(let r=-1;r<=1;r++)visit(u+l,v+m,w+r);
  }
}

export function bounds(S,labels,id,scale=1) {
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  let count=0;
  for(let i=0;i<labels.length;i++)if(labels[i]===id) {
    count++;
    for(let j=0;j<3;j++){
      const v=S[i*16+j];
      lo[j]=Math.min(lo[j],v); hi[j]=Math.max(hi[j],v);
    }
  }
  return {count,dimensions:lo.map((v,i)=>count?(hi[i]-v)*scale:0)};
}

export function objectStyle(state,id,isolate,highlight) {
  const colours=state.groups.map((g,i)=>{
    if(g.hidden || (isolate && i!==id))return false;
    if(i===id && highlight)return [0.08,1,.78];
    return g.colour ? [1,3,5].map(j=>parseInt(g.colour.slice(j,j+2),16)/255):null;
  });
  return i=>colours[state.labels[i]];
}

// Order-sensitive model check. Never apply labels by count alone.
export function fingerprint(S,n) {
  const bits=new Uint32Array(S.buffer,S.byteOffset,n*16);
  let a=2166136261,b=5381;
  for(let i=0;i<bits.length;i++){
    a=Math.imul(a^bits[i],16777619); b=(Math.imul(b,33)+bits[i])|0;
  }
  return [n,a,b].join('/');
}
export function encodeGroups(S,{groups,labels}) {
  const meta=JSON.stringify({format:'omsemantic-1',model:fingerprint(S,labels.length),groups});
  return new Blob([meta,'\n',labels],{type:'application/octet-stream'});
}
export async function decodeGroups(file,S,n) {
  const invalid=()=>{throw Error('Choose an .omsemantic saved for this exact model and orientation.');};
  const len=file.size-2*n;
  if(len<2||len>1048576)invalid();
  const meta=JSON.parse(await file.slice(0,len).text()),groups=meta.groups;
  if(meta.format!=='omsemantic-1'||meta.model!==fingerprint(S,n)||!Array.isArray(groups)||
     groups.length<2||groups.length>1024||groups.some(g=>typeof g?.name!=='string'||g.name.length>80||
       (g.colour!=null&&!/^#[0-9a-f]{6}$/i.test(g.colour))||
       (g.hidden!=null&&typeof g.hidden!=='boolean')))invalid();
  const labels=new Uint16Array(await file.slice(len).arrayBuffer());
  if(labels.some(id=>id>=groups.length))invalid();
  return {groups,labels};
}
