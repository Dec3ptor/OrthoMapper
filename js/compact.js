import {readDotSplat, transformSplats} from './splatfile.js';

// Reverse the compact writer's Y-down rotation without centring the model again.
export async function located(file, origin, progress, signal) {
  if (!Array.isArray(origin) || origin.length!==3 || !origin.every(Number.isFinite) ||
      Math.abs(origin[0])>90 || Math.abs(origin[1])>180 || Math.abs(origin[2])>100000)
    throw Error('Invalid model origin');
  const [lat0,lon0,h0]=origin;
  const {S,n}=await streamCompact(file,progress,signal,[1,0,0,0,0,1,0,-1,0]);
  return {S,H:null,n,kind:'splats',frame:{lat0,lon0,h0},up:'z'};
}

// Stream records into their final array. Preserve incomplete records between chunks.
export async function streamCompact(blob, progress, signal, rotation=null) {
  const n=blob.size/32;
  if (!Number.isInteger(n)||!n||n>8e6) throw Error('Invalid or oversized compact model');
  const S=new Float32Array(n*16);
  let offset=0;
  for(let start=0;start<blob.size;start+=1048576) {
    signal?.throwIfAborted();
    const part=readDotSplat(await blob.slice(start,start+1048576).arrayBuffer());
    S.set(rotation ? transformSplats(part.S,part.n,null,rotation).S : part.S,offset); offset+=part.S.length;
    progress?.(S,offset/16,n);
  }
  return {S,n,kind:'splats',up:null};
}
