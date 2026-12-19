import {LocalFrame} from './geo.js';
import {loadTiles,tileZoom,SURROUNDINGS} from './scene3d.js';

// Local solar hours, contemporary day of year, east/north/up coordinates.
export function sunVector(hour,latitude,day) {
  const h=(hour-12)*Math.PI/12,lat=latitude*Math.PI/180;
  const dec=.4091*Math.sin(2*Math.PI*(day-81)/365.25);
  const c=Math.cos(dec)*Math.cos(h),s=Math.sin(dec);
  return [-Math.cos(dec)*Math.sin(h),Math.cos(lat)*s-Math.sin(lat)*c,Math.sin(lat)*s+Math.cos(lat)*c];
}

const shader=`
struct Sky { camera:vec4f, eye:vec4f, sun:vec4f, map:vec4f, weather:vec4f };
@group(0) @binding(0) var<uniform> u:Sky;
@group(0) @binding(1) var imagery:texture_2d<f32>;
@group(0) @binding(2) var linearSampler:sampler;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
  let xy=vec2f(f32((i<<1u)&2u),f32(i&2u));
  return vec4f(xy*2.0-1.0,0.99,1.0);
}
fn hash(p:vec2f)->f32{
  var q=fract(p.xyx*.1031);
  q+=vec3f(dot(q,q.yzx+vec3f(33.33)));
  return fract((q.x+q.y)*q.z);
}
fn noise(p:vec2f)->f32{
  let a=floor(p);let b=fract(p);let f=b*b*(3.-2.*b);
  return mix(mix(hash(a),hash(a+vec2f(1,0)),f.x),
    mix(hash(a+vec2f(0,1)),hash(a+vec2f(1)),f.x),f.y);
}
fn field(p:vec2f)->f32{
  return .54*noise(p)+.27*noise(p*2.17)+.13*noise(p*4.43)+.06*noise(p*9.21);
}
@fragment fn fs(@builtin(position) pos:vec4f)->@location(0) vec4f{
  let xy=(pos.xy-u.camera.xy*.5)*vec2f(1,-1)/u.camera.z;
  let az=u.camera.w;let a=vec2f(sin(az),cos(az));
  let c=cos(u.eye.w);let s=sin(u.eye.w);
  let ray=normalize(vec3f(a*(c+s*xy.y)+vec2f(a.y,-a.x)*xy.x,c*xy.y-s));
  let t=u.sun.w;let light=u.sun.xyz;
  let day=smoothstep(-.16,.19,light.z);
  let gold=1.-smoothstep(.0,.32,abs(light.z));
  let storm=u.weather.x;
  let horizon=mix(mix(vec3f(.07,.11,.2),vec3f(.81,.91,.96),day),vec3f(1.,.58,.31),gold*.85);
  let top=mix(vec3f(.008,.019,.068),vec3f(.13,.44,.75),day);
  var sky=mix(horizon,top,sqrt(clamp(ray.z,0.,1.)));
  let glow=max(0.,dot(ray,light));
  sky+=vec3f(1.,.79,.48)*(pow(glow,65.)*.45+smoothstep(.9998,.99994,glow));
  let star=hash(floor(ray.xy*420.));
  sky+=vec3f(smoothstep(.998,.9999,star)*(1.-day)*smoothstep(.02,.3,ray.z));
  if(ray.z>.005){
    var opacity=0.;var cloud=vec3f(0.);
    // Sample a thin bank at successive heights. Drift is continuous in world space.
    for(var i=0;i<4;i++){
      let f=f32(i);
      let p=ray.xy*(1.85+.105*f)/(ray.z+.055)+vec2f(t*.027,.04*f);
      let density=smoothstep(.50-.27*storm,.73-.19*storm,field(p))*.62;
      let weight=density*(1.-opacity);
      cloud+=weight*mix(vec3f(.10,.13,.22),vec3f(.70+.1*f,.76+.08*f,.83+.055*f),day)*(1.-.45*storm);
      opacity+=weight;
    }
    sky=mix(sky,sky*(1.-opacity)+cloud,smoothstep(.0,.15,ray.z));
    if(u.weather.y>.5){
      for(var i=0;i<6;i++){
        let k=f32(i);let theta=t*.105+k*.037;
        let dir=vec2f(sin(theta),cos(theta));
        let x=dot(ray.xy,vec2f(dir.y,-dir.x));
        let y=ray.z-.135-.055*sin(k*4.+t*.33);
        let wing=abs(x)*(.38+.53*sin(t*6.+k));
        if(dot(ray.xy,dir)>.8 && abs(x)<.012 && abs(y-wing+.002*sin(abs(x)*260.))<.0016){sky=vec3f(.08,.11,.14);}
      }
    }
  }
  if(ray.z<0. && u.eye.z>0.){
    let ground=u.eye.xy+ray.xy*(u.eye.z/max(.0001,-ray.z));
    let uv=u.map.xy+ground*u.map.zw;
    var land=mix(vec3f(.19,.28,.24),vec3f(.43,.49,.33),field(ground*7.));
    if(u.map.z>0.){
      let border=min(uv,1.-uv);
      let imageryColour=textureSampleLevel(imagery,linearSampler,uv,1.15).rgb;
      land=mix(land,imageryColour,smoothstep(0.,.115,min(border.x,border.y)));
    }
    sky=mix(horizon,land*(.18+.82*day),exp(-.115*length(ground))*smoothstep(.0,.09,-ray.z));
  }
  return vec4f(mix(sky,vec3f(.27,.33,.39)*(.32+.68*day),storm*.45),1.);
}
`;

export function liveEnvironment(root,get,draw,upload) {
  const start=document.createElement('button'),panel=document.createElement('section');
  const credit=document.createElement('small'),rain=document.createElement('canvas');
  start.hidden=true;start.className='btn small sm-start';start.textContent='Live environment';
  root.querySelector('.v3-bar').prepend(start);
  panel.className='sm-panel om-objects om-live';
  panel.innerHTML=`<div class="sm-row"><strong>Live environment</strong><select aria-label="Weather"><option>Daylight</option><option>Golden hour</option><option>Overcast</option><option>Rain</option><option>Snow</option><option>Night</option></select><button data-done>Done</button></div>
    <div class="sm-row"><label>Solar time <output></output></label><input aria-label="Solar hour" type="range" min="0" max="23.99" step=".01" value="14"></div>
    <div class="sm-row"><button data-cycle>Day cycle</button><button data-birds>Birds</button><button data-wind>Wind</button><button data-pause>Pause</button><button data-off>Off</button></div>
    <div class="sm-row"><button data-map>Satellite backdrop</button><small data-info></small></div>
    <small>Simulation only · Captured shadows remain. Wind moves elevated green splats. Effects stay out of measurements and video exports.</small>`;
  credit.className='om-credit';rain.className='om-weather';
  rain.hidden=credit.hidden=panel.hidden=true;
  root.append(rain,credit,panel);
  const $=k=>panel.querySelector('[data-'+k+']'),preset=panel.querySelector('select'),hour=panel.querySelector('input');
  let enabled=false,birds=true,wind=false,cycle=false,paused=matchMedia('(prefers-reduced-motion: reduce)').matches;
  let time=0,last=0,timer,gpu,map,request,owner;
  const active=()=>!panel.hidden;
  const frame=()=>get().frame;
  function labels(){
    for(const [key,value] of Object.entries({cycle,birds,wind,pause:paused}))$(key).setAttribute('aria-pressed',String(value));
    $('pause').textContent=paused?'Play':'Pause';
    const m=Math.floor(+hour.value*60);
    panel.querySelector('output').textContent=String(Math.floor(m/60)).padStart(2,'0')+':'+String(m%60).padStart(2,'0');
  }
  function close(){if(active()){panel.hidden=true;root.classList.remove('sm-open');draw();}}
  function clearMap(){
    request?.abort();request=null;map=null;credit.hidden=true;
    gpu?.tiles?.destroy();if(gpu){gpu.tiles=null;gpu.groups.clear();}
    $('map').textContent='Satellite backdrop';
  }
  function off(){
    close();enabled=false;clearTimeout(timer);clearMap();rain.hidden=true;
    start.classList.remove('on');start.textContent='Live environment';
    gpu?.dummy.destroy();gpu?.buffer.destroy();gpu=null;owner=null;draw();
  }
  start.onclick=()=>{
    const c=get();if(!c.model)return;
    owner=c.model;enabled=true;last=performance.now();panel.hidden=false;
    root.classList.add('sm-open');start.classList.add('on');start.textContent='Live · Settings';
    $('map').disabled=!frame();
    $('info').textContent=frame()?'Optional Esri tiles share the site location.':'No map coordinates · simulated ground and sky.';
    labels();draw();
  };
  $('off').onclick=off;$('done').onclick=close;
  $('birds').onclick=()=>{birds=!birds;labels();draw();};
  $('wind').onclick=()=>{wind=!wind;labels();draw();};
  $('cycle').onclick=()=>{cycle=!cycle;paused=false;labels();draw();};
  $('pause').onclick=()=>{paused=!paused;labels();draw();};
  hour.oninput=()=>{cycle=false;labels();draw();};
  preset.onchange=()=>{hour.value=[14,17.6,13,15,11,22][preset.selectedIndex];cycle=false;labels();draw();};
  $('map').onclick=async()=>{
    if(request||map){clearMap();$('info').textContent='Backdrop off';draw();return;}
    const f=frame(),m=owner;if(!f||!m)return;
    const ctl=request=new AbortController();
    try{
      const F=new LocalFrame(f.lat0,f.lon0,f.h0??0),[x,y]=m.origin,r=m.span*3;
      const sw=F.toGeodetic(x-r,y-r,0),ne=F.toGeodetic(x+r,y+r,0);
      if(!(r>0&&r<50000&&Math.abs(sw[0])<84&&Math.abs(ne[0])<84&&ne[1]>sw[1]&&ne[1]-sw[1]<10))throw Error('Unsupported imagery extent.');
      $('info').textContent='Loading imagery…';$('map').textContent='Cancel tiles';
      const z=tileZoom(f.lat0,2*r,1280);
      const tiles=await loadTiles(SURROUNDINGS.satellite,[sw,ne],z,{signal:ctl.signal});
      if(ctl.signal.aborted)return;
      if(!tiles.ok||tiles.failed)throw Error('Imagery unavailable or incomplete.');
      const [u,v]=tiles.uv(...F.toGeodetic(x,y,0).slice(0,2));
      const [a,b]=tiles.uv(...F.toGeodetic(x+m.span,y+m.span,0).slice(0,2));
      map={canvas:tiles.canvas,uv:[u,v,a-u,b-v]};
      credit.hidden=false;credit.textContent=SURROUNDINGS.satellite.credit;
      $('info').textContent='Flat context only';$('map').textContent='Remove imagery';draw();
    }catch(e){if(!ctl.signal.aborted){clearMap();$('info').textContent=e.message;}}
  };
  function paint(pass,dev,format,samples,V,e,w,h,focal){
    clearTimeout(timer);
    if(!enabled)return null;
    const {model:m,editing}=get();
    if(m!==owner){off();return null;}
    if(editing){rain.hidden=credit.hidden=true;return null;}
    const now=performance.now(),dt=Math.min(.15,(now-last)/1000);last=now;
    if(!paused&&!document.hidden){
      time+=dt;
      if(cycle){hour.value=(+hour.value+dt*.3)%24;labels();}
      timer=setTimeout(draw,50);
    }
    if(gpu?.dev!==dev){
      gpu={dev,module:dev.createShaderModule({code:shader}),pipes:new Map(),groups:new Map(),
        buffer:dev.createBuffer({size:80,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),
        sampler:dev.createSampler({magFilter:'linear',minFilter:'linear',mipmapFilter:'linear'}),
        dummy:dev.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING})};
    }
    if(!gpu.pipes.has(samples)){
      const module=gpu.module;
      gpu.pipes.set(samples,dev.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'vs'},
        fragment:{module,entryPoint:'fs',targets:[{format}]},multisample:{count:samples},
        ...(samples===1?{}:{depthStencil:{format:'depth24plus',depthWriteEnabled:false,depthCompare:'always'}})}));
    }
    if(map&&!gpu.tiles){gpu.tiles=upload(map.canvas);gpu.groups.clear();}
    credit.hidden=!map;
    const pipe=gpu.pipes.get(samples);
    if(!gpu.groups.has(samples))gpu.groups.set(samples,dev.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:gpu.buffer}},{binding:1,resource:(gpu.tiles||gpu.dummy).createView()},{binding:2,resource:gpu.sampler}]}));
    const year=new Date().getUTCFullYear(),day=(Date.now()-Date.UTC(year,0,0))/86400000;
    const sun=sunVector(+hour.value,frame()?.lat0??-30,day);
    const mode=preset.selectedIndex,storm=[0,0,.8,1,.7,0][mode];
    const data=new Float32Array([w,h,focal,V.yaw,e[0]/m.span,e[1]/m.span,(e[2]-m.zBase)/m.span,V.pitch,
      ...sun,time,...(map?.uv||[0,0,0,0]),storm,+birds,0,0]);
    dev.queue.writeBuffer(gpu.buffer,0,data);
    pass.setPipeline(pipe);pass.setBindGroup(0,gpu.groups.get(samples));pass.draw(3);
    rain.hidden=mode!==3&&mode!==4;
    if(!rain.hidden)precipitation(rain,time,mode===4);
    return {sun,light:(.22+.78*Math.min(1,Math.max(0,(sun[2]+.15)*3)))*(1-.28*storm),wind:wind?1:0,time};
  }
  return {paint,active,close,off,visibility:v=>{start.hidden=!v;}};
}

function precipitation(canvas,t,snow){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,w,h);
  ctx.strokeStyle=snow?'#ffffffba':'#cce9ff88';ctx.beginPath();
  for(let i=0;i<Math.min(850,w*h/1100);i++){
    const speed=.55+(i%19)/24;
    const x=(i*173.23+t*speed*54+24*Math.sin(i+t)+w)%w;
    const y=(i*309.13+t*speed*(snow?60:660))%h;
    ctx.moveTo(x,y);
    if(snow)ctx.arc(x,y,speed*1.45,0,Math.PI*2);else ctx.lineTo(x+2,y+14*speed);
  }
  ctx.stroke();
}
