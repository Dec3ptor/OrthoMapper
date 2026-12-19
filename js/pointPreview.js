// A lightweight point view for browsers without WebGPU and partial downloads.
export function pointPreview(canvas) {
  const gl=canvas.getContext('webgl',{antialias:false});
  const ctx=gl?null:canvas.getContext('2d');
  if(!gl&&!ctx)return null;
  let program,buf;
  if(gl){
  program=gl.createProgram();
  function shader(type,source){
    const s=gl.createShader(type);
    gl.shaderSource(s,source); gl.compileShader(s); gl.attachShader(program,s); gl.deleteShader(s);
  }
  shader(gl.VERTEX_SHADER,`attribute vec3 p,c; uniform vec4 view; varying vec3 rgb;
    void main(){float a=view.x,b=view.y;
      vec2 q=mat2(cos(a),sin(a),-sin(a),cos(a))*p.xy;
      vec2 h=mat2(cos(b),sin(b),-sin(b),cos(b))*vec2(q.y,p.z);
      gl_Position=vec4(q.x*view.z,h.x*view.w,-h.y*.4,1.); gl_PointSize=3.;rgb=c;}`);
  shader(gl.FRAGMENT_SHADER,'precision mediump float;varying vec3 rgb;void main(){gl_FragColor=vec4(rgb,1.);}');
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))return null;
  gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
  buf=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  for(const [name,off] of [['p',0],['c',12]]){
    const i=gl.getAttribLocation(program,name); gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,24,off);
  }
  }
  // No graphics acceleration. Reuse the same camera and visibility rules
  // as picking. Bound image memory even on a large desktop monitor.
  function software(){
    if(!model)return;
    const w=canvas.width,h=canvas.height,r=Math.min(1,1400/Math.max(w,h));
    const W=Math.ceil(w*r),H=Math.ceil(h*r);
    const target=document.createElement('canvas');
    target.width=W;target.height=H;
    const g=target.getContext('2d'),image=g.createImageData(W,H),pixels=image.data;
    const depth=new Float32Array(W*H).fill(Infinity);
    const {S,n,stride,style}=model,scene=api.scene(false),p=[];
    for(let i=0;i<n;i+=stride){
      const o=16*i,tint=style?.(i);
      if(S[o+3]<-2||tint===false||!scene.project(S[o],S[o+1],S[o+2],p))continue;
      const x=Math.floor(p[0]*r),y=Math.floor(p[1]*r);
      if(x<0||y<0||x>=W-1||y>=H-1)continue;
      for(let a=0;a<4;a++){
        const j=x+y*W+(a&1)+(a>>1)*W;
        if(p[2]>=depth[j])continue;
        depth[j]=p[2];
        for(let k=0;k<3;k++)pixels[4*j+k]=255*(tint?tint[k]:S[o+12+k]);
        pixels[4*j+3]=255;
      }
    }
    g.putImageData(image,0,0);
    ctx.fillStyle='#111c20';ctx.fillRect(0,0,w,h);ctx.drawImage(target,0,0,w,h);
    target.width=target.height=1;
  }
  let yaw=0,pitch=-.55,zoom=1,count=0,drag;
  let model;
  function draw(){
    canvas.width=canvas.clientWidth||320; canvas.height=canvas.clientHeight||200;
    const w=canvas.width,h=canvas.height,k=Math.min(w,h)*zoom;
    if(!gl){software();api.onDraw?.();return;}
    gl.viewport(0,0,w,h);gl.clearColor(.06,.1,.11,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform4f(gl.getUniformLocation(program,'view'),yaw,pitch,k/w,k/h); gl.drawArrays(gl.POINTS,0,count);
    api.onDraw?.();
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
  canvas.onpointermove=e=>{if(drag){yaw+=(e.clientX-drag[0])*.01; pitch+=(e.clientY-drag[1])*.01;drag=[e.clientX,e.clientY];draw()}};
  canvas.onlostpointercapture=()=>drag=null;
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(30,Math.max(.1,zoom*Math.exp(-e.deltaY*.001)));draw()};
  const obs=new ResizeObserver(draw);obs.observe(canvas);
  function upload(){
    if(!gl){draw();return;}
    const {S,n,stride,centre,scale,style,data}=model;
    count=0;
    for(let i=0;i<n;i+=stride){
      const tint=style?.(i);
      if(S[i*16+3]<-2||tint===false)continue;
      for(let j=0;j<3;j++){
        data[count*6+j]=(S[i*16+j]-centre[j])*scale;
        data[count*6+j+3]=tint?tint[j]:S[i*16+12+j];
      }
      count++;
    }
    gl.bufferData(gl.ARRAY_BUFFER,data.subarray(0,count*6),gl.STATIC_DRAW);draw();
  }
  const api={scene(metric){
    if(!model)return null;
    const {S,n,stride,centre,scale}=model;
    const a=Math.cos(yaw), b=Math.sin(yaw), c=Math.cos(pitch), d=Math.sin(pitch);
    const w=canvas.width,h=canvas.height,k=Math.min(w,h)*zoom*scale/2;
    return {canvas,S,n,stride,metric,visible:i=>model.style?.(i)!==false,
      paint(style){model.style=style;upload();},project(x,y,z,out){
      x-=centre[0]; y-=centre[1]; z-=centre[2];
      const v=b*x+a*y;
      out[0]=w/2+k*(a*x-b*y); out[1]=h/2-k*(c*v-d*z); out[2]=-(d*v+c*z);
      return Number.isFinite(out[0]+out[1]+out[2]);
    }};
  },update(S,n){
    const stride=Math.ceil(n/200000), data=gl?new Float32Array(6*Math.ceil(n/stride)):null;
    let lo=[Infinity,Infinity,Infinity],hi=lo.map(()=>-Infinity);count=0;
    for(let i=0;i<n;i+=stride){
      if(S[i*16+3]<-2)continue;
      for(let j=0;j<3;j++){
        const x=S[16*i+j];lo[j]=Math.min(lo[j],x);hi[j]=Math.max(hi[j],x);
      }
    }
    const scale=1.8/Math.max(.001,...hi.map((x,j)=>x-lo[j]));
    model={S,n,stride,centre:lo.map((x,i)=>(x+hi[i])/2),scale,data};
    upload();
  },close(){api.onDraw=null;model=null;obs.disconnect();gl?.deleteBuffer(buf);gl?.deleteProgram(program);canvas.remove()}};
  return api;
}
