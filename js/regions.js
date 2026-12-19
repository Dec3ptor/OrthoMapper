// Four overlapping training windows, with disjoint output ownership.
// Numbered west to east then south to north, in the model's local XY frame.
export function quadrant(x,y,[cx,cy]){
  return +(x>=cx)+2*(y>=cy);
}
export function regionCloud(cloud,{centre,span,id}){
  const margin=.065*span;
  const inside=i=>(cloud.xyz[3*i]-centre[0])*(id&1?1:-1)>=-margin&&
    (cloud.xyz[3*i+1]-centre[1])*(id&2?1:-1)>=-margin;
  let n=0;
  for(let i=0;i<cloud.n;i++)if(inside(i))n++;
  if(n<64)throw Error('Too few source points in this region.');
  const out={n,spacing:cloud.spacing};
  for(const field of ['xyz','rgb','size','nrm']){
    const a=cloud[field];if(!a)continue;
    const stride=field==='size'?1:3;
    const b=out[field]=new a.constructor(stride*n);
    for(let i=0,j=0;i<cloud.n;i++)if(inside(i))for(let k=0;k<stride;k++)b[j++]=a[stride*i+k];
  }
  return out;
}
export function owned(S,n,centre,id,exclude=false){
  let end=0;
  const ids=new Uint32Array(n);
  for(let i=0;i<n;i++)if((quadrant(S[i*16],S[i*16+1],centre)===id)!==exclude)ids[end++]=i;
  return ids.subarray(0,end);
}
export function gather(S,ids){
  const out=new Float32Array(16*ids.length);
  for(let j=0;j<ids.length;j++)out.set(S.subarray(16*ids[j],16*ids[j]+16),16*j);
  return out;
}
export function combine(base,region,centre,id){
  const outside=owned(base.S,base.n,centre,id,true);
  const S=new Float32Array(outside.length*16+region.length);
  S.set(region);
  for(let i=0;i<outside.length;i++)S.set(base.S.subarray(outside[i]*16,outside[i]*16+16),region.length+i*16);
  return {S,n:S.length/16};
}
