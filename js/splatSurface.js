// Local surface constraints for the splat worker. Coordinates are
// metres in the reconstruction frame. Unknown depth is never evidence of air.
import { SF, eigSym3, quatFromZ, quatRot, sigmoid, logit, depthPriors } from './splat.js';

const hash = (x,y,z) => Math.imul(x,73856093) ^ Math.imul(y,19349663) ^ Math.imul(z,83492791);

// One PCA fit per occupied cell, against the original points rather than the
// drifting splats. Reject lines, rough patches and intersections of planes.
function planes(xyz, n, step) {
  const size = 6 * step;
  const mask = (1 << Math.ceil(Math.log2(Math.max(2,n)))) - 1;
  const slots = new Int32Array(mask+1), next = new Int32Array(n);
  const cell = a => Math.floor(a/size + 0.5);
  const bucket = (x,y,z) => hash(cell(x),cell(y),cell(z)) & mask;
  for (let i=0; i<n; i++) {
    const p=3*i, h=bucket(xyz[p],xyz[p+1],xyz[p+2]);
    next[i]=slots[h]; slots[h]=i+1;
  }
  const fits = new Map(), E=new Float64Array(9), L=new Float64Array(3);
  const cov = new Float64Array(6);
  for (let h=0; h<slots.length; h++) {
    if (!slots[h]) continue;
    // Skip mixed hash buckets. No fit is safer than borrowing another surface.
    const p=3*(slots[h]-1), a=cell(xyz[p]), b=cell(xyz[p+1]), c=cell(xyz[p+2]);
    let k=0, x=0, y=0, z=0;
    cov.fill(0);
    for (let i=slots[h]-1; i>=0; i=next[i]-1) {
      const u=xyz[3*i],v=xyz[3*i+1],w=xyz[3*i+2];
      if (cell(u)!==a || cell(v)!==b || cell(w)!==c) { k=0; break; }
      k++;
      const dx=u-x, dy=v-y, dz=w-z;
      x+=dx/k; y+=dy/k; z+=dz/k;
      cov[0]+=dx*(u-x); cov[1]+=dx*(v-y); cov[2]+=dx*(w-z);
      cov[3]+=dy*(v-y); cov[4]+=dy*(w-z); cov[5]+=dz*(w-z);
    }
    if (k<7) continue;
    eigSym3(cov,E,L);
    let m=L[0]<L[1]?0:1;
    if (L[2]<L[m]) m=2;
    const middle=Math.min(L[(m+1)%3],L[(m+2)%3]);
    if (middle < 0.2*k*step*step || L[m]>0.035*middle || L[m]>k*(0.35*step)**2) continue;
    fits.set(h,{a,b,c,x,y,z,nx:E[m],ny:E[m+3],nz:E[m+6]});
  }
  return (x,y,z) => {
    const f=fits.get(bucket(x,y,z));
    return f && cell(x)===f.a && cell(y)===f.b && cell(z)===f.c ? f : null;
  };
}

// Rotate the short axis a small fraction toward an independently fitted plane.
// Take the nearer normal sign. A world-space rotation preserves in-plane detail.
export function alignThin(S,o,R,axis,p,score,A) {
  if(score<160 || S[o+4+axis]+0.4>Math.min(S[o+4+(axis+1)%3],S[o+4+(axis+2)%3]))return false;
  const u=R[axis],v=R[axis+3],t=R[axis+6];
  const dot=u*p.nx+v*p.ny+t*p.nz;
  if(Math.abs(dot)<.93 || Math.abs(dot)>.99999)return false;
  const k=Math.sign(dot)*.09*score/255;
  const a=k*(v*p.nz-t*p.ny),b=k*(t*p.nx-u*p.nz),c=k*(u*p.ny-v*p.nx);
  const w=S[o+8],x=S[o+9],y=S[o+10],z=S[o+11];
  const norm=Math.hypot(w,x,y,z)*Math.hypot(1,a,b,c);
  if(!(norm>0))return false;
  S[o+8]=(w-a*x-b*y-c*z)/norm;
  S[o+9]=(x+a*w+b*z-c*y)/norm;
  S[o+10]=(y+b*w+c*x-a*z)/norm;
  S[o+11]=(z+c*w+a*y-b*x)/norm;
  // GPU Adam stores paired first and second moments per vec4.
  if(A)A.fill(0,2*o+16,2*o+24);
  return true;
}

// Estimate continuity from adjacent PCA patches without a second point index.
// Only compare neighbours close to the tangent plane. A roof step or sharp
// change in normal vetoes the extra constraint. Normal signs are arbitrary.
const offsets=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
export function continuity(p,planeAt,step) {
  if (p.continuity !== undefined) return p.continuity;
  let votes=0;
  for (const [i,j,k] of offsets) {
    if (Math.abs(i*p.nx+j*p.ny+k*p.nz)>.72) continue;
    const q=planeAt((p.a+i)*6*step,(p.b+j)*6*step,(p.c+k)*6*step);
    if (!q) continue;
    const dx=q.x-p.x,dy=q.y-p.y,dz=q.z-p.z;
    const residual=Math.max(Math.abs(dx*p.nx+dy*p.ny+dz*p.nz),Math.abs(dx*q.nx+dy*q.ny+dz*q.nz));
    if (residual>.55*step || Math.abs(p.nx*q.nx+p.ny*q.ny+p.nz*q.nz)<.98) return p.continuity=-1;
    votes++;
  }
  return p.continuity=votes>=2 ? 1 : 0;
}

// Sample the flight evenly. Count independently supported and contradicted
// sight lines. A point behind the first surface is occluded, not contradicted.
export function surfaceGuide(cloud, cameras, {plus=false}={}) {
  const spacing=cloud.spacing || 0.05;
  const step=spacing*Math.min(3,Math.sqrt(Math.max(1,cloud.sampleRatio || 1)));
  const planeAt=planes(cloud.xyz,cloud.n,step);
  const cams=Array.from({length:Math.min(20,cameras.length)},(_,i)=>
    cameras[Math.round(i*(cameras.length-1)/Math.max(1,Math.min(20,cameras.length)-1))]);
  const grids=depthPriors(cloud.xyz,cloud.n,cams,{B:8,min:5,spacing,flat:0.8});
  // Sparse clouds often have too few points per small block. For those
  // views try a coarser grid, still requiring the same planarity tests.
  const coverage = g => g.d.reduce((n,v)=>n+(v>0),0)/g.d.length;
  const sparse = [];
  grids.forEach((g,i)=>{ if (coverage(g)<0.12) sparse.push(i); });
  if (sparse.length) {
    const coarse=depthPriors(cloud.xyz,cloud.n,sparse.map(i=>cams[i]),{B:16,min:5,spacing,flat:0.8});
    sparse.forEach((i,j)=>{ if (coverage(coarse[j])>coverage(grids[i])) grids[i]=coarse[j]; });
  }
  const evidence={};
  function observe(x,y,z) {
    let hits=0, air=0, wide=false, baseline=false, ax,ay,az,bx,by,bz;
    for (let j=0;j<cams.length;j++) {
      const {C,R,f,cx,cy,w,h}=cams[j], {d,gw,B}=grids[j];
      const u=x-C[0],v=y-C[1],wz=z-C[2], t=u*R[6]+v*R[7]+wz*R[8];
      if (t<=0.2) continue;
      const px=f*(u*R[0]+v*R[1]+wz*R[2])/t+cx+0.5;
      const py=f*(u*R[3]+v*R[4]+wz*R[5])/t+cy+0.5;
      if (px<0 || py<0 || px>=w || py>=h) continue;
      const target=d[Math.floor(py/B)*gw+Math.floor(px/B)];
      if (!target) continue;
      const tol=Math.max(2*spacing,0.01*t,0.7*B*t/f);
      const delta=target-t;
      if (delta < -tol || (delta>tol && delta<=2*tol)) continue;
      const inv=1/Math.sqrt(u*u+v*v+wz*wz);
      if (delta>2*tol) {
        if (!air++) { bx=u*inv; by=v*inv; bz=wz*inv; }
        else if ((bx*u+by*v+bz*wz)*inv<0.985) baseline=true;
      } else {
        if (!hits++) { ax=u*inv; ay=v*inv; az=wz*inv; }
        else if ((ax*u+ay*v+az*wz)*inv<0.985) wide=true;
      }
    }
    evidence.score=hits===0?0:Math.round(255*Math.min(1,hits/3)*(wide?1:0.55)*hits/(hits+air));
    evidence.free=!hits && air>=3 && baseline;
    evidence.air=air;
    return evidence;
  }

  const R=new Float64Array(9);
  const distance=(p,x,y,z)=>(x-p.x)*p.nx+(y-p.y)*p.ny+(z-p.z)*p.nz;
  function refine(S,n,mean,A) {
    const drop=new Uint8Array(n);
    let removed=0, flattened=0, clipped=0, reinforced=0, edges=0;
    for (let i=0;i<n;i++) {
      const o=i*SF,x=S[o],y=S[o+1],z=S[o+2];
      const p=planeAt(x,y,z), e=observe(x,y,z);
      const dist=p?distance(p,x,y,z):Infinity;
      const near=Math.abs(dist)<0.75*step;
      if (e.free && !near && sigmoid(S[o+3])<0.25 && removed<Math.floor(n*0.02)) {
        drop[i]=1; removed++; mean[i]=0; continue;
      }
      // Give well-observed residuals priority for the recycled slots.
      mean[i]*=e.free?0:1+0.4*e.score/255;
      // observe reuses its result. Preserve the centre before testing the ends.
      const {score,air}=e;
      const axisMax=S[o+4]>S[o+5]?0:1;
      const j=S[o+6]>S[o+4+axisMax]?2:axisMax;
      const radius=Math.exp(S[o+4+j]);
      if (score && !air && radius>2*spacing) {
        quatRot(S[o+8],S[o+9],S[o+10],S[o+11],R);
        const dx=2*radius*R[j],dy=2*radius*R[3+j],dz=2*radius*R[6+j];
        const plus=observe(x+dx,y+dy,z+dz);
        const free=plus.free, supported=plus.score>0 && !plus.air;
        const minus=observe(x-dx,y-dy,z-dz);
        // Trim one end only with independent free-space votes there and
        // a measured opposite end. Keep the supported 2-sigma endpoint fixed.
        const dir=free && minus.score && !minus.air ? -1 : minus.free && supported ? 1 : 0;
        if (dir) {
          const trim=Math.min(0.18,spacing/(2*radius));
          S[o]+=dir*trim*dx; S[o+1]+=dir*trim*dy; S[o+2]+=dir*trim*dz;
          S[o+4+j]+=Math.log1p(-trim);
          if (A) {
            A.fill(0,2*o,2*o+3); A.fill(0,2*o+4,2*o+7);
            A[2*o+8+j]=A[2*o+12+j]=0;
          }
          clipped++;
          continue;
        }
      }
      if (!near || !score || air) continue;
      quatRot(S[o+8],S[o+9],S[o+10],S[o+11],R);
      let axis=0, alignment=0;
      for (let j=0;j<3;j++) {
        const a=Math.abs(R[j]*p.nx+R[3+j]*p.ny+R[6+j]*p.nz);
        if (a>alignment) { alignment=a; axis=j; }
      }
      if (alignment<0.93) continue;
      const agreement=plus ? continuity(p,planeAt,step) : 0;
      if (agreement<0) { edges++; continue; }
      // Extra pressure only on supported, already thin splats, near the plane.
      const stable=agreement>0 && score>=160 && Math.abs(dist)<.45*step &&
        S[o+4+axis]+.4<Math.min(S[o+4+(axis+1)%3],S[o+4+(axis+2)%3]);
      if (stable) reinforced++;
      alignThin(S,o,R,axis,p,score,A);
      // Pull gently towards the plane and limit thickness along the normal.
      // Preserve tangent detail and let subsequent training correct the fit.
      const weight=(stable ? 0.5 : 0.35)*score/255;
      S[o]-=weight*dist*p.nx; S[o+1]-=weight*dist*p.ny; S[o+2]-=weight*dist*p.nz;
      const q=o+4+axis, excess=S[q]-Math.log((stable ? 0.25 : 0.35)*step);
      if (excess>0) {
        S[q]-=Math.min(0.5,weight*excess);
        if (A) A[2*o+8+axis]=A[2*o+12+axis]=0;
        flattened++;
      }
    }
    return {drop,removed,flattened,clipped,reinforced,edges};
  }

  function finish(S,n) {
    const confidence=new Uint8Array(n);
    const limit=Math.min(25000,Math.floor(n/20)), extra=new Float32Array(limit*SF);
    let count=0;
    // Display-only interpolation. One small gap per fitted patch, bounded by
    // two similar, independently supported samples. Veto any free-space vote.
    const pairs=new Map();
    for (let i=0;i<n;i++) {
      const o=i*SF,x=S[o],y=S[o+1],z=S[o+2];
      const e=observe(x,y,z);
      confidence[i]=e.score;
      if (count>=limit || e.score<160 || e.air || sigmoid(S[o+3])<0.25) continue;
      const p=planeAt(x,y,z);
      if (!p || Math.abs(distance(p,x,y,z))>0.4*step) continue;
      if (!pairs.has(p)) { pairs.set(p,{first:o,other:-1}); continue; }
      const pair=pairs.get(p), a=pair.first;
      if (pair.other>=0) continue;
      const dx=S[a]-x,dy=S[a+1]-y,dz=S[a+2]-z,d2=dx*dx+dy*dy+dz*dz;
      if (d2<4*step*step || d2>12*step*step || d2>0.25**2) continue;
      if (Math.max(Math.abs(S[o+12]-S[a+12]),Math.abs(S[o+13]-S[a+13]),Math.abs(S[o+14]-S[a+14]))>0.12) continue;
      const mx=x+dx/2,my=y+dy/2,mz=z+dz/2;
      if (observe(mx,my,mz).air) continue;
      pair.other=o; pair.mx=mx; pair.my=my; pair.mz=mz;
    }
    // Reject midpoints that are already occupied.
    for (let i=0;i<n;i++) {
      const o=i*SF,x=S[o],y=S[o+1],z=S[o+2],pair=pairs.get(planeAt(x,y,z));
      if (!pair || pair.other<0) continue;
      if ((x-pair.mx)**2+(y-pair.my)**2+(z-pair.mz)**2 < (0.72*step)**2) pair.other=-1;
    }
    for (const [p,{first:a,other:b,mx,my,mz}] of pairs) {
      if (b<0 || count>=limit) continue;
      const q=count++*SF;
      extra.set([mx,my,mz,logit(0.35),Math.log(step*0.7),Math.log(step*0.7),Math.log(step*0.15),0],q);
      extra.set(quatFromZ(p.nx,p.ny,p.nz),q+8);
      for (let j=12;j<15;j++) extra[q+j]=(S[a+j]+S[b+j])/2;
    }
    return {confidence,fill:extra.slice(0,count*SF)};
  }
  return {refine,finish};
}
