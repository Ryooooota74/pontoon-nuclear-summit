'use strict';
/* ===== gfx ===== */
const $gfx=(()=>{
/* ============================================================
   GFX — small WebGL2 toolkit: math, programs, buffers, HDR post
   ============================================================ */
const TAU=Math.PI*2, RAD=Math.PI/180;
const clamp=(v,a=0,b=1)=>v<a?a:v>b?b:v;
const mix=(a,b,t)=>a+(b-a)*t;
const ss=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t);};
const ease={in:t=>t*t*t,out:t=>1-Math.pow(1-t,3),io:t=>t<.5?4*t*t*t:1-Math.pow(-2*t+2,3)/2,outExpo:t=>t>=1?1:1-Math.pow(2,-10*t),inExpo:t=>t<=0?0:Math.pow(2,10*t-10),
  outBack:t=>{const c=1.70158;return 1+(c+1)*Math.pow(t-1,3)+c*Math.pow(t-1,2);}};
const v3={
  add:(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]],sub:(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],
  mul:(a,s)=>[a[0]*s,a[1]*s,a[2]*s],mad:(a,b,s)=>[a[0]+b[0]*s,a[1]+b[1]*s,a[2]+b[2]*s],
  dot:(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],len:a=>Math.hypot(a[0],a[1],a[2]),
  cross:(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],
  norm:a=>{const l=Math.hypot(a[0],a[1],a[2])||1;return [a[0]/l,a[1]/l,a[2]/l];},
  lerp:(a,b,t)=>[mix(a[0],b[0],t),mix(a[1],b[1],t),mix(a[2],b[2],t)],
  slerp:(a,b,t)=>{const d=clamp(a[0]*b[0]+a[1]*b[1]+a[2]*b[2],-1,1),o=Math.acos(d);if(o<1e-4)return a.slice();
    const s=Math.sin(o),p=Math.sin((1-t)*o)/s,q=Math.sin(t*o)/s;return [a[0]*p+b[0]*q,a[1]*p+b[1]*q,a[2]*p+b[2]*q];},
};
const geo=(lat,lon)=>{const p=lat*RAD,l=lon*RAD;return [Math.cos(p)*Math.sin(l),Math.sin(p),Math.cos(p)*Math.cos(l)];};
const m4={
  id:()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),
  mul:(a,b)=>{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o;},
  persp:(fy,asp,n,f)=>{const t=1/Math.tan(fy/2),d=1/(n-f);return new Float32Array([t/asp,0,0,0,0,t,0,0,0,0,(n+f)*d,-1,0,0,2*n*f*d,0]);},
  trs:(p=[0,0,0],r=[0,0,0],s=1)=>{ // rotation order Y·X·Z
    const [sx,sy,sz]=Array.isArray(s)?s:[s,s,s],cx=Math.cos(r[0]),x=Math.sin(r[0]),cy=Math.cos(r[1]),y=Math.sin(r[1]),cz=Math.cos(r[2]),z=Math.sin(r[2]);
    return new Float32Array([(cy*cz+y*x*z)*sx,cx*z*sx,(-y*cz+cy*x*z)*sx,0,(-cy*z+y*x*cz)*sy,cx*cz*sy,(y*z+cy*x*cz)*sy,0,y*cx*sz,-x*sz,cy*cx*sz,0,p[0],p[1],p[2],1]);},
  basis:(p,x,y,z,s=1)=>new Float32Array([x[0]*s,x[1]*s,x[2]*s,0,y[0]*s,y[1]*s,y[2]*s,0,z[0]*s,z[1]*s,z[2]*s,0,p[0],p[1],p[2],1]),
  pt:(m,p)=>[m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12],m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13],m[2]*p[0]+m[6]*p[1]+m[10]*p[2]+m[14]],
};
/* camera: `fov` is the angle across the SHORT side of the screen, so portrait
   phones and wide monitors both frame the subject the same way */
function camera(pos,at,{up=[0,1,0],fov=40,roll=0,aspect=1,near=.1,far=4000}={}){
  const f=v3.norm(v3.sub(at,pos));let r=v3.norm(v3.cross(f,up)),u=v3.cross(r,f);
  if(roll){const c=Math.cos(roll),s=Math.sin(roll);[r,u]=[v3.add(v3.mul(r,c),v3.mul(u,s)),v3.sub(v3.mul(u,c),v3.mul(r,s))];}
  const t=Math.tan(fov*RAD/2),ty=aspect<1?t/aspect:t,tx=ty*aspect;
  const view=new Float32Array([r[0],u[0],-f[0],0,r[1],u[1],-f[1],0,r[2],u[2],-f[2],0,-v3.dot(r,pos),-v3.dot(u,pos),v3.dot(f,pos),1]);
  const proj=m4.persp(2*Math.atan(ty),aspect,near,far);
  return {pos,f,r,u,rt:v3.mul(r,tx),up:v3.mul(u,ty),view,proj,vp:m4.mul(proj,view),tx,ty,aspect,near,far};
}
function project(cam,p){const m=cam.vp,w=m[3]*p[0]+m[7]*p[1]+m[11]*p[2]+m[15];
  return {x:(m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12])/w*.5+.5,y:.5-(m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13])/w*.5,w};}

/* image with retries — phones on poor signal drop a request now and then */
async function pic(src,cors,tries=3){for(let k=1;;k++){try{const i=new Image();if(cors)i.crossOrigin='anonymous';
    await new Promise((a,b)=>{i.onload=a;i.onerror=()=>b(new Error('image '+src));i.src=src;});if(i.decode)await i.decode().catch(()=>{});return i;}
  catch(e){if(k>=tries)throw e;await new Promise(r=>setTimeout(r,250*k));}}}

async function get(url,kind,tries=4){for(let k=1;;k++){try{const r=await fetch(url);if(!r.ok)throw new Error(url+' '+r.status);return await r[kind]();}catch(e){if(k>=tries)throw e;await new Promise(r=>setTimeout(r,250*k));}}}

const HEAD=`#version 300 es
precision highp float;precision highp int;precision highp sampler3D;
#define PI 3.14159265
float h11(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
float h21(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float h31(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
vec3 h13(float p){vec3 q=fract(vec3(p)*vec3(.1031,.1030,.0973));q+=dot(q,q.yzx+33.33);return fract((q.xxy+q.yzz)*q.zyx);}
float vn(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*vn(p);p=mat2(1.6,1.2,-1.2,1.6)*p;a*=.5;}return s;}
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
`;
const FSQ=`#version 300 es
out vec2 vUv;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);vUv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;

class Gfx{
  constructor(canvas){
    this.cv=canvas;
    const gl=this.gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false,stencil:false,powerPreference:'high-performance',preserveDrawingBuffer:!!window.__PDB});
    if(!gl)throw new Error('webgl2 unavailable');
    this.hdr=!!(gl.getExtension('EXT_color_buffer_float')||gl.getExtension('EXT_color_buffer_half_float'));
    gl.getExtension('OES_texture_float_linear');
    this.aniso=gl.getExtension('EXT_texture_filter_anisotropic');
    this.maxTex=gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.empty=gl.createVertexArray();
    this.white=this.tex2D(null,1,1,{data:new Uint8Array([255,255,255,255])});
    this.black=this.tex2D(null,1,1,{data:new Uint8Array([0,0,0,255])});
    this.W=this.H=0;this.progs=new Map();
  }
  prog(vs,fs){
    const hit=this.progs.get(vs+fs);if(hit)return hit;
    const gl=this.gl,mk=(t,s)=>{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;};
    const p=gl.createProgram(),a=mk(gl.VERTEX_SHADER,vs),b=mk(gl.FRAGMENT_SHADER,fs);
    gl.attachShader(p,a);gl.attachShader(p,b);
    ['aP','aN','aT'].forEach((n,i)=>gl.bindAttribLocation(p,i,n));
    gl.linkProgram(p);
    if(!gl.getProgramParameter(p,gl.LINK_STATUS)){
      const e=(gl.getShaderInfoLog(a)||'')+(gl.getShaderInfoLog(b)||'')+(gl.getProgramInfoLog(p)||'');
      console.error('shader: '+e);throw new Error(e);}
    const u={},n=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);let unit=0;
    for(let i=0;i<n;i++){const f=gl.getActiveUniform(p,i),nm=f.name.replace(/\[0\]$/,'');
      const sam=f.type===gl.SAMPLER_2D||f.type===gl.SAMPLER_3D;
      u[nm]={l:gl.getUniformLocation(p,f.name),t:f.type,unit:sam?unit++:-1,d3:f.type===gl.SAMPLER_3D};}
    const r={p,u};this.progs.set(vs+fs,r);return r;
  }
  use(pr,vals){const gl=this.gl;if(this._cur!==pr){gl.useProgram(pr.p);this._cur=pr;}if(vals)this.set(pr,vals);return pr;}
  set(pr,vals){
    const gl=this.gl;
    for(const k in vals){const u=pr.u[k];if(!u)continue;const v=vals[k];
      if(u.unit>=0){gl.activeTexture(gl.TEXTURE0+u.unit);gl.bindTexture(u.d3?gl.TEXTURE_3D:gl.TEXTURE_2D,v||(u.d3?null:this.black));gl.uniform1i(u.l,u.unit);continue;}
      switch(u.t){
        case gl.FLOAT:v.length!==undefined?gl.uniform1fv(u.l,v):gl.uniform1f(u.l,v);break;
        case gl.FLOAT_VEC2:gl.uniform2fv(u.l,v);break;case gl.FLOAT_VEC3:gl.uniform3fv(u.l,v);break;case gl.FLOAT_VEC4:gl.uniform4fv(u.l,v);break;
        case gl.INT:case gl.BOOL:gl.uniform1i(u.l,v);break;case gl.FLOAT_MAT4:gl.uniformMatrix4fv(u.l,false,v);break;case gl.FLOAT_MAT3:gl.uniformMatrix3fv(u.l,false,v);break;
      }}
  }
  tex2D(img,w,h,{ifmt,fmt,type,data=null,mip=false,wrapS,wrapT,filter,aniso=0,flip=false}={}){
    const gl=this.gl,t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,flip);
    ifmt=ifmt||gl.RGBA8;fmt=fmt||gl.RGBA;type=type||gl.UNSIGNED_BYTE;
    if(img)gl.texImage2D(gl.TEXTURE_2D,0,ifmt,fmt,type,img);else gl.texImage2D(gl.TEXTURE_2D,0,ifmt,w,h,0,fmt,type,data);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
    if(mip)gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,mip?gl.LINEAR_MIPMAP_LINEAR:(filter||gl.LINEAR));
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,filter||gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,wrapS||gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,wrapT||gl.CLAMP_TO_EDGE);
    if(aniso&&this.aniso)gl.texParameterf(gl.TEXTURE_2D,this.aniso.TEXTURE_MAX_ANISOTROPY_EXT,aniso);
    return t;
  }
  target(w,h,{msaa=0,depth=false}={}){
    const gl=this.gl,ifmt=this.hdr?gl.RGBA16F:gl.RGBA8,type=this.hdr?gl.HALF_FLOAT:gl.UNSIGNED_BYTE;
    w=Math.max(1,w|0);h=Math.max(1,h|0);
    const tex=this.tex2D(null,w,h,{ifmt,type}),fb=gl.createFramebuffer(),o={w,h,tex,fb,rb:[]};
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);
    if(depth){
      const mk=(fmt,at,s)=>{const r=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,r);
        s?gl.renderbufferStorageMultisample(gl.RENDERBUFFER,s,fmt,w,h):gl.renderbufferStorage(gl.RENDERBUFFER,fmt,w,h);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER,at,gl.RENDERBUFFER,r);o.rb.push(r);};
      let s=0;
      if(msaa){const m=gl.getInternalformatParameter(gl.RENDERBUFFER,ifmt,gl.SAMPLES);s=Math.min(msaa,m&&m.length?m[0]:0);}
      if(s>1){o.ms=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,o.ms);mk(ifmt,gl.COLOR_ATTACHMENT0,s);mk(gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT,s);
        if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE){gl.deleteFramebuffer(o.ms);o.ms=null;gl.bindFramebuffer(gl.FRAMEBUFFER,fb);mk(gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT,0);}
      }else mk(gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT,0);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);return o;
  }
  free(o){if(!o)return;const gl=this.gl;gl.deleteTexture(o.tex);gl.deleteFramebuffer(o.fb);if(o.ms)gl.deleteFramebuffer(o.ms);o.rb.forEach(r=>gl.deleteRenderbuffer(r));}
  bind(o,ms=false){const gl=this.gl;gl.bindFramebuffer(gl.FRAMEBUFFER,o?(ms&&o.ms?o.ms:o.fb):null);
    o?gl.viewport(0,0,o.w,o.h):gl.viewport(0,0,this.cv.width,this.cv.height);}
  resolve(o){if(!o.ms)return;const gl=this.gl;gl.bindFramebuffer(gl.READ_FRAMEBUFFER,o.ms);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,o.fb);
    gl.blitFramebuffer(0,0,o.w,o.h,0,0,o.w,o.h,gl.COLOR_BUFFER_BIT,gl.NEAREST);gl.bindFramebuffer(gl.FRAMEBUFFER,o.fb);}
  /* continue drawing 3-D objects over what is already in the scene buffer */
  over(blur=0){const gl=this.gl;this.bind(this.scene,true);gl.disable(gl.DEPTH_TEST);this.blend(null);
    if(this.scene.ms&&blur>0){this.use(this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;uniform vec2 uR;void main(){vec4 c=texture(t,vUv);vec3 s=vec3(0.);float w=0.,a=ign(gl_FragCoord.xy)*6.283;for(int i=0;i<30;i++){float f=float(i),r=sqrt((f+.5)/30.);vec3 q=min(texture(t,vUv+vec2(cos(a+f*2.39996),sin(a+f*2.39996))*r*uR).rgb,vec3(12.));float k=1.+dot(q,vec3(.4))*2.;s+=q*k;w+=k;}o=vec4(s/w,c.a);}`),{t:this.scene.tex,uR:[blur/this.aspect,blur]});this.quad();}
    else if(this.scene.ms){this.use(this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;void main(){o=texture(t,vUv);}`),{t:this.scene.tex});this.quad();}
    gl.clear(gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);}
  done(){this.resolve(this.scene);this.gl.disable(this.gl.DEPTH_TEST);this.blend(null);}
  quad(){const gl=this.gl;gl.bindVertexArray(this.empty);gl.drawArrays(gl.TRIANGLES,0,3);}
  mesh(m){ // {v:[px,py,pz,nx,ny,nz,u,v…], i:[…]}
    const gl=this.gl,vao=gl.createVertexArray();gl.bindVertexArray(vao);
    const vb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,vb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(m.v),gl.STATIC_DRAW);
    [[0,3,0],[1,3,12],[2,2,24]].forEach(([l,s,o])=>{gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,s,gl.FLOAT,false,32,o);});
    const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(m.i),gl.STATIC_DRAW);
    gl.bindVertexArray(null);return {vao,n:m.i.length,bufs:[vb,ib]};
  }
  draw(m,inst=0){const gl=this.gl;gl.bindVertexArray(m.vao);inst?gl.drawElementsInstanced(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0,inst):gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0);}
  sprites(n){const gl=this.gl;gl.bindVertexArray(this.empty);gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,n);}
  blend(mode){const gl=this.gl;if(!mode){gl.disable(gl.BLEND);return;}gl.enable(gl.BLEND);
    if(mode==='add')gl.blendFuncSeparate(gl.ONE,gl.ONE,gl.ZERO,gl.ONE);
    else if(mode==='pre')gl.blendFuncSeparate(gl.ONE,gl.ONE_MINUS_SRC_ALPHA,gl.ZERO,gl.ONE);   // premultiplied, keeps stored distance
    else if(mode==='vol')gl.blendFuncSeparate(gl.ONE,gl.SRC_ALPHA,gl.ZERO,gl.ONE);}              // alpha = transmittance

  /* ---------- frame buffers ---------- */
  resize(cssW,cssH,dpr,scale,volDiv){
    const w=Math.round(cssW*dpr),h=Math.round(cssH*dpr);
    if(this.cv.width!==w||this.cv.height!==h){this.cv.width=w;this.cv.height=h;}
    const W=Math.max(16,Math.round(w*scale)),H=Math.max(16,Math.round(h*scale));
    if(W===this.W&&H===this.H&&volDiv===this.vd)return;
    [this.scene,this.aux,this.vol,...(this.chain||[]),...(this.stk||[])].forEach(o=>this.free(o));
    this.W=W;this.H=H;this.vd=volDiv;this.aspect=W/H;
    this.scene=this.target(W,H,{msaa:4,depth:true});
    this.aux=this.target(W>>1,H>>1,{depth:true});
    this.vol=this.target(Math.ceil(W/volDiv),Math.ceil(H/volDiv));
    this.stk=[0,1].map(()=>this.target(Math.max(32,W>>3),H>>2));
    this.chain=[];let a=W,b=H;for(let i=0;i<6;i++){a=Math.max(2,a>>1);b=Math.max(2,b>>1);this.chain.push(this.target(a,b));}
  }
  post(p){
    const gl=this.gl,C=this.chain;this.blend(null);gl.disable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);
    const dn=this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;uniform vec2 px;uniform float k;
      void main(){vec3 a=texture(t,vUv).rgb*4.;a+=texture(t,vUv+px*vec2(-1,-1)).rgb+texture(t,vUv+px*vec2(1,-1)).rgb+texture(t,vUv+px*vec2(-1,1)).rgb+texture(t,vUv+px).rgb;a/=8.;
      if(k>0.){a=min(a,vec3(60.));float l=max(a.r,max(a.g,a.b));a*=max(0.,l-k)/max(l,1e-4);}o=vec4(a,1.);}`);
    let src=this.scene;
    for(let i=0;i<6;i++){this.bind(C[i]);this.use(dn,{t:src.tex,px:[1/src.w,1/src.h],k:i?0:(p.threshold??.9)});this.quad();src=C[i];}
    const up=this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;uniform vec2 px;uniform float g;
      void main(){vec3 a=texture(t,vUv+px*vec2(-1,0)).rgb+texture(t,vUv+px*vec2(1,0)).rgb+texture(t,vUv+px*vec2(0,-1)).rgb+texture(t,vUv+px*vec2(0,1)).rgb;a*=2.;
      a+=texture(t,vUv+px*vec2(-1,-1)).rgb+texture(t,vUv+px*vec2(1,-1)).rgb+texture(t,vUv+px*vec2(-1,1)).rgb+texture(t,vUv+px).rgb;o=vec4(a/12.*g,1.);}`);
    this.blend('add');
    for(let i=5;i>0;i--){this.bind(C[i-1]);this.use(up,{t:C[i].tex,px:[1/C[i].w,1/C[i].h],g:.92});this.quad();}
    this.blend(null);
    if(p.streak>0){const hb=this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;uniform float d,th;void main(){vec3 a=vec3(0.);float w=0.;for(int i=-6;i<=6;i++){float f=float(i),k=exp(-f*f*.075);a+=max(texture(t,vUv+vec2(f*d,0.)).rgb-th,0.)*k;w+=k;}o=vec4(a/w,1.);}`);
      const [a,b]=this.stk,asp=Math.max(this.aspect,.6);this.bind(a);this.use(hb,{t:C[1].tex,d:.007/asp,th:2.2});this.quad();this.bind(b);this.use(hb,{t:a.tex,d:.045/asp,th:0});this.quad();}
    this.bind(null);
    const fin=this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t,b,s;uniform vec2 res;uniform float uT,uExp,uBloom,uStreak,uCA,uVig,uGrain,uSat,uFade;
      uniform vec3 uFlash,uLift,uGain;uniform vec4 uRing;uniform float uRingW,uHeat;uniform vec2 uHeatC;
      vec3 aces(vec3 x){x*=.62;return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
      void main(){vec2 uv=vUv,c=uv-.5;float asp=res.x/res.y;
        if(uRing.w>0.){vec2 d=(uv-uRing.xy)*vec2(asp,1.);float r=length(d),e=(r-uRing.z)/uRingW;uv-=d/max(r,1e-3)*exp(-e*e)*uRing.w/vec2(asp,1.);}
        if(uHeat>0.){float m=smoothstep(.35,.0,length((uv-uHeatC)*vec2(asp*1.6,1.)));uv+=vec2(vn(uv*vec2(60.,34.)+vec2(0.,-uT*9.))-.5,vn(uv*vec2(52.,30.)+vec2(7.,-uT*8.))-.5)*uHeat*m;}
        float r2=dot(c,c);vec2 ca=c*r2*uCA;
        vec3 a=vec3(texture(t,uv+ca).r,texture(t,uv).g,texture(t,uv-ca).b);
        vec3 bl=texture(b,uv).rgb;
        vec3 st=vec3(0.);if(uStreak>0.)st=texture(s,uv).rgb*vec3(.35,.6,1.)*uStreak*.5;
        a=a+bl*uBloom*.16+st;
        a*=uExp;a*=mix(1.,smoothstep(1.05,.22,length(c*vec2(mix(1.,asp,.35),1.))),uVig);
        a+=uFlash;a=aces(a*uGain)+uLift*(1.-a)*.0;
        a=mix(uLift,vec3(1.),a);
        float l=dot(a,vec3(.2126,.7152,.0722));a=mix(vec3(l),a,uSat);
        a=pow(max(a,0.),vec3(1./2.2));
        float g=h21(gl_FragCoord.xy+fract(uT*7.13)*vec2(417.,289.))-.5;a+=g*uGrain*(1.-.6*l);
        o=vec4(a*uFade,1.);}`);
    this.use(fin,{t:this.scene.tex,b:C[0].tex,s:this.stk[1].tex,res:[this.cv.width,this.cv.height],uT:p.time||0,uExp:p.exposure??1,uBloom:p.bloom??1,uStreak:p.streak??0,uCA:p.ca??.009,uVig:p.vignette??.8,
      uGrain:p.grain??.05,uSat:p.sat??1.05,uFade:p.fade??1,uFlash:p.flash||[0,0,0],uLift:p.lift||[0,0,0],uGain:p.gain||[1,1,1],uRing:p.ring||[0,0,0,0],uRingW:p.ringW||.05,uHeat:p.heat||0,uHeatC:p.heatC||[.5,.5]});
    this.quad();
  }
  /* 64³ tiling Perlin-Worley noise, rendered on the GPU once at boot */
  noise3D(N=64){
    const gl=this.gl,t=gl.createTexture();gl.bindTexture(gl.TEXTURE_3D,t);gl.texStorage3D(gl.TEXTURE_3D,Math.log2(N)|0,gl.RGBA8,N,N,N);
    const pr=this.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform float z,N;
      vec3 hh(vec3 p,float m){p=mod(p,m);return fract(sin(vec3(dot(p,vec3(127.1,311.7,74.7)),dot(p,vec3(269.5,183.3,246.1)),dot(p,vec3(113.5,271.9,124.6))))*43758.5453);}
      float w(vec3 p,float m){p*=m;vec3 i=floor(p),f=fract(p);float d=9.;for(int x=-1;x<2;x++)for(int y=-1;y<2;y++)for(int k=-1;k<2;k++){vec3 g=vec3(x,y,k),q=g+hh(i+g,m)-f;d=min(d,dot(q,q));}return 1.-clamp(sqrt(d),0.,1.);}
      float pn(vec3 p,float m){p*=m;vec3 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);
        #define G(a) dot(hh(i+a,m)*2.-1.,f-a)
        return mix(mix(mix(G(vec3(0)),G(vec3(1,0,0)),u.x),mix(G(vec3(0,1,0)),G(vec3(1,1,0)),u.x),u.y),mix(mix(G(vec3(0,0,1)),G(vec3(1,0,1)),u.x),mix(G(vec3(0,1,1)),G(vec3(1)),u.x),u.y),u.z);}
      void main(){vec3 p=vec3(gl_FragCoord.xy/N,z);
        float pf=pn(p,4.)*.6+pn(p,8.)*.3+pn(p,16.)*.15;pf=clamp(pf*.9+.5,0.,1.);
        float w1=w(p,4.)*.625+w(p,8.)*.25+w(p,16.)*.125,w2=w(p,8.)*.625+w(p,16.)*.25+w(p,24.)*.125;
        float pw=clamp((pf-(1.-w1)*.55)/(1.-(1.-w1)*.55),0.,1.);
        o=vec4(mix(pw,w1,.45),w1,w2,pf);}`);
    const fb=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.viewport(0,0,N,N);this.blend(null);gl.disable(gl.DEPTH_TEST);
    for(let i=0;i<N;i++){gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,t,0,i);this.use(pr,{z:(i+.5)/N,N});this.quad();}
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.deleteFramebuffer(fb);
    gl.bindTexture(gl.TEXTURE_3D,t);gl.generateMipmap(gl.TEXTURE_3D);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    return t;
  }
}
/* ============================================================
   MESH BUILDERS
   ============================================================ */
const Mesh={
  make:()=>({v:[],i:[]}),
  grid(nu,nv,fn,{closeN=false}={}){ // fn(u,v) → [x,y,z]; normals from differences
    const m={v:[],i:[]},e=1e-3;
    for(let j=0;j<=nv;j++)for(let i=0;i<=nu;i++){const u=i/nu,v=j/nv,p=fn(u,v);
      const a=fn(Math.min(1,u+e),v),b=fn(Math.max(0,u-e),v),c=fn(u,Math.min(1,v+e)),d=fn(u,Math.max(0,v-e));
      let n=v3.cross(v3.sub(a,b),v3.sub(c,d));if(v3.len(n)<1e-12)n=v3.cross(v3.sub(fn(Math.min(1,u+.02),clamp(v,.02,.98)),fn(Math.max(0,u-.02),clamp(v,.02,.98))),v3.sub(fn(u,clamp(v+.02)),fn(u,clamp(v-.02))));
      n=v3.norm(n);m.v.push(...p,...n,u,v);}
    for(let j=0;j<nv;j++)for(let i=0;i<nu;i++){const a=j*(nu+1)+i,b=a+nu+1;m.i.push(a,a+1,b,b,a+1,b+1);}
    return m;
  },
  lathe(prof,seg=48,a0=0,a1=TAU){ // prof: [[r,y],…] bottom→top, outward normals
    const L=[0];for(let k=1;k<prof.length;k++)L.push(L[k-1]+Math.hypot(prof[k][0]-prof[k-1][0],prof[k][1]-prof[k-1][1]));
    const m={v:[],i:[]};
    for(let k=0;k<prof.length-1;k++){const [r0,y0]=prof[k],[r1,y1]=prof[k+1];
      const nrm=(a,b)=>{const dx=b[0]-a[0],dy=b[1]-a[1],l=Math.hypot(dx,dy)||1;return [dy/l,-dx/l];};
      const n=nrm(prof[k],prof[k+1]),pn=k?nrm(prof[k-1],prof[k]):n,nn=k<prof.length-2?nrm(prof[k+1],prof[k+2]):n;
      const sm=(a,b)=>a[0]*b[0]+a[1]*b[1]>.8?(()=>{const x=a[0]+b[0],y=a[1]+b[1],l=Math.hypot(x,y);return [x/l,y/l];})():a;
      const na=sm(n,pn),nb=sm(n,nn),base=m.v.length/8;
      for(let s=0;s<=seg;s++){const a=a0+(a1-a0)*s/seg,c=Math.cos(a),d=Math.sin(a);
        const uu=-a/TAU;m.v.push(r0*c,y0,r0*d,na[0]*c,na[1],na[0]*d,uu,L[k]/L[L.length-1],r1*c,y1,r1*d,nb[0]*c,nb[1],nb[0]*d,uu,L[k+1]/L[L.length-1]);}
      for(let s=0;s<seg;s++){const a=base+s*2;m.i.push(a,a+1,a+2,a+2,a+1,a+3);}}
    return m;
  },
  box(x,y,z,w,h,d,seed=0){ // centre x,z · base y
    const m={v:[],i:[]},f=(o,a,b,n,su,sv)=>{const k=m.v.length/8;[[0,0],[1,0],[0,1],[1,1]].forEach(([p,q])=>m.v.push(...v3.add(o,v3.add(v3.mul(a,p),v3.mul(b,q))),...n,p*su+seed,q*sv));m.i.push(k,k+1,k+2,k+2,k+1,k+3);};
    const X=x-w/2,Z=z-d/2;
    f([X,y,Z+d],[w,0,0],[0,h,0],[0,0,1],w,h);f([X+w,y,Z],[-w,0,0],[0,h,0],[0,0,-1],w,h);
    f([X+w,y,Z+d],[0,0,-d],[0,h,0],[1,0,0],d,h);f([X,y,Z],[0,0,d],[0,h,0],[-1,0,0],d,h);
    f([X,y+h,Z+d],[w,0,0],[0,0,-d],[0,1,0],.01,.01);return m;
  },
  prism(poly,y0,y1){ // convex outline [[x,z]…] counter-clockwise from above
    const m={v:[],i:[]},n=poly.length,b=0;poly.forEach(p=>m.v.push(p[0],y1,p[1],0,1,0,p[0],p[1]));for(let k=1;k<n-1;k++)m.i.push(0,k,k+1);
    for(let k=0;k<n;k++){const p=poly[k],q=poly[(k+1)%n],dx=q[0]-p[0],dz=q[1]-p[1],l=Math.hypot(dx,dz)||1,N=[-dz/l,0,dx/l],o=m.v.length/8;
      m.v.push(p[0],y0,p[1],...N,0,0,q[0],y0,q[1],...N,l,0,p[0],y1,p[1],...N,0,1,q[0],y1,q[1],...N,l,1);m.i.push(o,o+1,o+2,o+2,o+1,o+3);}
    return m;
  },
  xf(m,mat){const o={v:m.v.slice(),i:m.i.slice()};for(let k=0;k<o.v.length;k+=8){const p=m4.pt(mat,[o.v[k],o.v[k+1],o.v[k+2]]);
    const n=v3.norm([mat[0]*o.v[k+3]+mat[4]*o.v[k+4]+mat[8]*o.v[k+5],mat[1]*o.v[k+3]+mat[5]*o.v[k+4]+mat[9]*o.v[k+5],mat[2]*o.v[k+3]+mat[6]*o.v[k+4]+mat[10]*o.v[k+5]]);
    o.v[k]=p[0];o.v[k+1]=p[1];o.v[k+2]=p[2];o.v[k+3]=n[0];o.v[k+4]=n[1];o.v[k+5]=n[2];}return o;},
  join(...ms){const o={v:[],i:[]};for(const m of ms.flat()){const b=o.v.length/8;for(const x of m.v)o.v.push(x);for(const x of m.i)o.i.push(x+b);}return o;},
};

return {TAU,RAD,clamp,mix,ss,ease,v3,geo,m4,HEAD,FSQ,Mesh,camera,project,pic,get,Gfx};
})();
/* ===== globe ===== */
const $globe=(()=>{
/* ============================================================
   GLOBE — photographic earth (NASA imagery), scattering, clouds
   ============================================================ */
const {HEAD,FSQ,v3,geo,clamp,RAD,pic}=$gfx;

const SKY=`
vec3 starField(vec3 d){vec3 c=vec3(0.);
  for(int k=0;k<2;k++){float s=k==0?90.:210.;vec3 p=d*s,i=floor(p),f=fract(p)-.5;float r=h31(i+float(k)*17.);
    if(r>.985){vec3 j=(h13(r*913.7)-.5)*.6;float b=pow(h11(r*511.),6.)*(k==0?5.:1.5)+.16;float q=length(f-j);
      c+=b*smoothstep(k==0?.16:.22,0.,q)*mix(vec3(1.,.8,.62),vec3(.68,.82,1.),h11(r*77.));}}
  float g=dot(d,normalize(vec3(.35,.62,-.7)));float band=exp(-g*g*22.);
  band=max(0.,band-.03);if(band>0.){vec3 w=d*d;float n=fbm(d.xy*5.+3.)*w.z+fbm(d.yz*5.+9.)*w.x+fbm(d.zx*5.+17.)*w.y,m=fbm(d.xy*11.)*w.z+fbm(d.yz*11.+5.)*w.x+fbm(d.zx*11.+4.)*w.y;c+=band*(vec3(.035,.034,.05)*n*n*3.+vec3(.05,.035,.03)*m*m*m*2.)*smoothstep(.1,.7,n);}
  return c;}`;

const FS=HEAD+`in vec2 vUv;out vec4 o;
uniform vec3 uPos,uRt,uUp,uFw,uSun;uniform sampler2D tDay,tLights,tClouds,tP0,tP1,tMark;
uniform vec4 uB0,uB1,uBM;uniform vec2 uK0,uK1;            // patch bounds (lon0,lat0,lon1,lat1) and (night amount, day amount)
uniform float uMarkA,uCloud,uTime,uStars,uSunDisk,uNight,uAtm,uAmb;
uniform vec4 uRet;uniform vec4 uRet2;uniform vec3 uRetC;                     // reticle dir + radius ; (alpha, spin, pulse, 0)
uniform vec4 uHot;uniform vec3 uHotC;                      // glow on the ground: dir + radius
uniform sampler2D tState;uniform float uStateA;
${SKY}
const float H=.0042,TOP=.036,RC=1.0035;const vec3 T0=vec3(.058,.135,.331);
float chap(float X,float h,float c){float k=sqrt(X+h);if(c>=0.)return k/(k*c+1.)*exp(-h);
  float x0=sqrt(1.-c*c)*(X+h),c0=sqrt(x0);return max(0.,2.*c0*exp(min(X-x0,60.))-k/(1.-k*c)*exp(-h));}
vec2 sph(vec3 p,vec3 d,float r){float b=dot(p,d),c=dot(p,p)-r*r,h=b*b-c;if(h<0.)return vec2(1e9,-1e9);h=sqrt(h);return vec2(-b-h,-b+h);}
vec2 ll(vec3 n){return vec2(atan(n.x,n.z),asin(clamp(n.y,-1.,1.)))/PI*180.;}
vec2 uvOf(vec2 l){return vec2((l.x+180.)/360.,(90.-l.y)/180.);}
vec3 sunT(float mu){return exp(-T0*1.15*chap(1./H,0.,mu));}
float patchW(vec2 p){vec2 e=smoothstep(vec2(0.),vec2(.09),p)*smoothstep(vec2(0.),vec2(.09),1.-p);return e.x*e.y;}
float cloudN(vec2 l,float cv){vec2 k=l*vec2(cos(l.y*.0174),1.);vec2 w=vec2(fbm(k*.9+3.),fbm(k*.9+11.))-.5;float f=fbm(k*1.7+w*1.7)*.62+fbm(k*9.+w*5.)*.26+vn(k*70.+w*9.)*.12;return clamp((f-mix(.66,.34,cv))*3.4,0.,1.);}
void main(){
  vec2 q=vUv*2.-1.;vec3 rd=normalize(uFw+uRt*q.x+uUp*q.y),ro=uPos;
  float muS=dot(rd,uSun);
  vec2 g=sph(ro,rd,1.),a=sph(ro,rd,1.+TOP),cl=sph(ro,rd,RC);
  vec3 col=vec3(0.);bool hit=g.x<1e8&&g.x>0.;float alt=length(ro)-1.;
  // uv derivatives for every pixel (continuous across the seam)
  vec3 nG=normalize(ro+rd*(hit?g.x:max(-dot(ro,rd),0.)));vec2 lon=ll(nG),uv=uvOf(lon);
  vec2 dx=dFdx(uv),dy=dFdy(uv);dx.x-=floor(dx.x+.5);dy.x-=floor(dy.x+.5);dx=clamp(dx,-.02,.02);dy=clamp(dy,-.02,.02);
  if(hit){
    vec3 n=nG;float mu=dot(n,uSun);
    vec3 al=textureGrad(tDay,uv,dx,dy).rgb;float li=textureGrad(tLights,uv,dx,dy).r;
    vec2 p0=(lon-uB0.xy)/(uB0.zw-uB0.xy),p1=(lon-uB1.xy)/(uB1.zw-uB1.xy);p0.y=1.-p0.y;p1.y=1.-p1.y;
    vec2 p0x=dFdx(p0),p0y=dFdy(p0),p1x=dFdx(p1),p1y=dFdy(p1);
    float w0=patchW(p0),w1=patchW(p1);
    if(uK0.y>0.)al=mix(al,textureGrad(tP0,p0,p0x,p0y).rgb,w0*uK0.y);
    if(uK1.y>0.)al=mix(al,textureGrad(tP1,p1,p1x,p1y).rgb,w1*uK1.y);
    if(uK0.x>0.)li=mix(li,textureGrad(tP0,p0,p0x,p0y).r,w0*uK0.x);
    if(uK1.x>0.)li=mix(li,textureGrad(tP1,p1,p1x,p1y).r,w1*uK1.x);
    al=pow(al,vec3(2.2));
    float sea=smoothstep(.0,.045,al.b-max(al.r,al.g*.92))*smoothstep(.3,.12,al.r);
    al=mix(al*1.25,vec3(.004,.012,.028)+al*vec3(.16,.32,.42),sea);
    // clouds between the ground and the sun
    vec3 sh=normalize(n+uSun*.0065);float cs=texture(tClouds,uvOf(ll(sh)),1.5).r*uCloud;
    vec3 T=sunT(mu)*smoothstep(-.12,.06,mu);float dif=max(mu,0.);
    vec3 lit=al*(T*dif*(1.-cs*.62)*2.5+vec3(.03,.055,.11)*smoothstep(-.12,.35,mu)+vec3(.010,.016,.030)*uAmb);
    // sun glint on water
    vec3 hv=normalize(uSun-rd);float nh=max(dot(n,hv),0.),fr=pow(1.-max(dot(n,-rd),0.),5.);
    float gl=sea*(pow(nh,190.)*3.2+pow(nh,26.)*.16)*(1.-cs);lit+=T*gl*(.35+fr*2.)*step(0.,mu);
    // cities
    float ng=1.-smoothstep(-.10,.05,mu);li=max(li-.02,0.);
    vec3 warm=mix(vec3(1.,.50,.17),vec3(1.,.83,.58),smoothstep(.25,.95,li));
    lit+=warm*(li*li*2.7+li*.16)*ng*uNight;
    if(uStateA>0.){vec4 s=textureGrad(tState,uv,dx,dy);float L=dot(lit,vec3(.25,.6,.15));lit=mix(lit,s.r>.45?L*vec3(1.55,.86,.20)*(.55+.75*s.g)+vec3(.020,.010,.002):lit*.24,s.a*uStateA);}
    if(uMarkA>0.){vec2 pm=(lon-uBM.xy)/(uBM.zw-uBM.xy);pm.y=1.-pm.y;if(all(greaterThan(pm,vec2(0.)))&&all(lessThan(pm,vec2(1.))))
      {vec4 m=textureLod(tMark,pm,0.);lit+=uRetC*(m.r*1.6+m.g*(.10+.05*sin(uTime*9.)))*uMarkA;}}
    if(uHot.w>0.){float d=acos(clamp(dot(n,uHot.xyz),-1.,1.));lit+=uHotC*exp(-pow(d/uHot.w,2.));}
    if(uRet2.x>0.){float d=acos(clamp(dot(n,uRet.xyz),-1.,1.)),R=uRet.w,px=max(fwidth(d),1e-5);
      vec3 e=normalize(cross(vec3(0.,1.,0.),uRet.xyz)),f=cross(uRet.xyz,e);vec2 k=vec2(dot(n,e),dot(n,f));float an=atan(k.y,k.x);
      float w=px*1.6;float ring=smoothstep(w,0.,abs(d-R)-px*.7);
      float dash=smoothstep(w,0.,abs(d-R*1.38)-px*.5)*step(.5,fract((an/6.2831853+uRet2.y)*6.));
      float tick=smoothstep(w,0.,min(abs(k.x),abs(k.y))-px*.5)*step(R*.72,d)*step(d,R*1.7);
      float dot_=smoothstep(w,0.,d-R*.10);
      float pr=R*(1.+uRet2.z*4.);float pulse=smoothstep(w*2.,0.,abs(d-pr)-px)*(1.-uRet2.z);
      lit+=uRetC*(ring+dash*.8+tick+dot_*1.4+pulse+smoothstep(R*1.6,0.,d)*.10)*uRet2.x*1.5;}
    col=lit;
  }else{
    col=starField(rd)*uStars;
    float sd=max(muS,0.);col+=uSunDisk*(vec3(1.,.93,.82)*(smoothstep(.99988,.99995,sd)*220.+pow(sd,2200.)*7.+pow(sd,160.)*.22));
  }
  // cloud shell
  if(uCloud>0.&&cl.x<1e8&&(alt>RC-1.?cl.x>0.:false)){
    vec3 n=normalize(ro+rd*cl.x);vec2 u=uvOf(ll(n));float mu=dot(n,uSun);
    float c=textureGrad(tClouds,u,dx,dy).r;
    vec3 sn=normalize(n+uSun*.0032);float c2=textureGrad(tClouds,uvOf(ll(sn)),dx,dy).r;
    // finer break-up when the camera is close
    float nr=smoothstep(.30,.13,alt);if(nr>0.){float cv=textureLod(tClouds,u,3.5).r;float a=cloudN(ll(n),cv),b=cloudN(ll(sn),cv);c=mix(c,a,nr);c2=mix(c2,b,nr);}
    float rel=clamp(.92+(c-c2)*1.5,.35,1.5);
    vec3 T=sunT(mu+.02)*smoothstep(-.14,.05,mu);
    vec3 cc=T*(max(mu,0.)*.85+.13*smoothstep(-.1,.2,mu))*rel*1.95+vec3(.035,.055,.10)*smoothstep(-.12,.3,mu)+vec3(.0055,.0075,.013)*uAmb*(.6+.6*rel);
    float al=smoothstep(.03,.85,c)*.96*uCloud*mix(.6,1.,smoothstep(-.12,.02,mu));if(hit){float cg=textureLod(tLights,u,3.).r;cc+=vec3(1.,.62,.3)*cg*cg*1.3*uNight*(1.-smoothstep(-.10,.05,mu));}al*=hit?1.:smoothstep(0.,1.,-dot(n,rd)*8.);
    col=mix(col,cc,al);
  }
  // atmosphere: single scattering, 10 taps
  if(a.y>0.&&a.x<1e8&&uAtm>0.){
    float t0=max(a.x,0.),t1=hit?g.x:a.y;float ds=(t1-t0)/10.;vec3 sR=vec3(0.),sM=vec3(0.);float od=0.;float j=ign(gl_FragCoord.xy);
    for(int i=0;i<10;i++){vec3 p=ro+rd*(t0+(float(i)+.25+.5*j)*ds);float r=length(p),h=max(r-1.,0.)/H,d=exp(-h);
      float m=dot(p/r,uSun);od+=d*ds/H*.5;vec3 T=exp(-T0*(chap(1./H,h,m)+od)*1.0-.02*od);
      T*=smoothstep(-.30,-.02,m+sqrt(2.*h*H)*.9);sR+=T*d*ds/H;sM+=T*exp(-h*2.6)*ds/H;od+=d*ds/H*.5;}
    float pR=.0597*(1.+muS*muS),gg=.78,pM=.0796*(1.-gg*gg)/pow(1.+gg*gg-2.*gg*muS,1.5);
    vec3 ins=sR*T0*pR*11.+sM*.026*pM*11.;
    col=col*exp(-T0*od*.85)+ins*uAtm;
    if(!hit){float b=-dot(ro,rd);if(b>0.){float ta=length(ro+rd*b)-1.;col+=vec3(.10,.42,.20)*exp(-pow((ta-.0165)/.0026,2.))*.10*uAtm+vec3(.35,.10,.07)*exp(-pow((ta-.027)/.005,2.))*.035;}}
  }
  o=vec4(max(col,0.),1e4);
}`;

class Globe{
  constructor(G){this.G=G;this.p=G.prog(FSQ,FS);this.t={};this.ready=false;}
  async load(base,big){
    const G=this.G,gl=G.gl,s=G.maxTex>=4096?'4k':'2k',cs=big?s:'2k';
    const img=n=>pic(base+n);
    const R8={ifmt:gl.R8,fmt:gl.RED},wrap={wrapS:gl.REPEAT,mip:true,aniso:4};
    const jobs=[['day',`earth-day-${s}.webp`,{ifmt:gl.RGB8,fmt:gl.RGB,...wrap}],['lights',`earth-lights-${s}.webp`,{...R8,...wrap}],['clouds',`earth-clouds-${cs}.webp`,{...R8,...wrap}],
      ['eu','lights-europe.webp',{...R8,mip:true,aniso:4}],['ldn','lights-london.webp',{...R8,mip:true,aniso:4}]];
    await Promise.all(jobs.map(async([k,n,o])=>{const i=await img(n);this.t[k]=G.tex2D(i,0,0,o);}));
    this.ready=true;
  }
  /* yesterday's real clouds: a NASA satellite mosaic, turned into a cloud map on the GPU.
     the polar night (no daylight, no picture) keeps the built-in clouds */
  async live(big,quiet){
    const G=this.G,gl=G.gl,w=big&&G.maxTex>=4096?4096:2048,h=w/2;
    for(let k=0;k<2;k++){const d=new Date(Date.now()-(30+k*24)*36e5),day=d.toISOString().slice(0,10);let i;
      try{i=await pic(`https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&STYLES=&FORMAT=image/jpeg&SRS=EPSG:4326&LAYERS=VIIRS_NOAA20_CorrectedReflectance_TrueColor&BBOX=-180,-90,180,90&WIDTH=${w}&HEIGHT=${h}&TIME=${day}`,true,2);
        const c=document.createElement('canvas');c.width=72;c.height=36;const x=c.getContext('2d',{willReadFrequently:true});x.drawImage(i,0,0,72,36);const p=x.getImageData(0,9,72,18).data;let dark=0;for(let q=0;q<p.length;q+=4)if(p[q]+p[q+1]+p[q+2]<14)dark++;if(dark>72*18*.05)continue;
      }catch(e){continue;}
      if(quiet)await quiet();
      const src=G.tex2D(i,0,0,{ifmt:gl.RGB8,fmt:gl.RGB}),t=G.tex2D(null,w,h,{ifmt:gl.R8,fmt:gl.RED,wrapS:gl.REPEAT}),fb=gl.createFramebuffer(),doy=(d-Date.UTC(d.getUTCFullYear(),0,0))/864e5;
      gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);gl.viewport(0,0,w,h);gl.disable(gl.DEPTH_TEST);G.blend(null);
      G.use(G.prog(FSQ,HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D tL,tS;uniform float uDec;void main(){vec3 c=texture(tL,vUv).rgb;float m=min(c.r,min(c.g,c.b)),v=smoothstep(.34,.92,m)*.62+smoothstep(.55,1.,m)*.38,la=90.-180.*vUv.y;
        v*=clamp((la+72.)/9.,0.,1.);o=vec4(mix(texture(tS,vUv).r,v,smoothstep(10.,18.,90.-abs(la-uDec))));}`),{tL:src,tS:this.t.clouds,uDec:23.44*Math.sin(2*Math.PI*(doy-80)/365.25)});G.quad();
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.deleteFramebuffer(fb);gl.deleteTexture(src);gl.bindTexture(gl.TEXTURE_2D,t);gl.generateMipmap(gl.TEXTURE_2D);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
      if(G.aniso)gl.texParameterf(gl.TEXTURE_2D,G.aniso.TEXTURE_MAX_ANISOTROPY_EXT,4);return {day:d,swap:()=>{gl.deleteTexture(this.t.clouds);this.t.clouds=t;}};}
    return null;
  }
  draw(cam,o={}){
    const G=this.G,t=this.t;G.blend(null);G.gl.disable(G.gl.DEPTH_TEST);
    G.use(this.p,{uPos:cam.pos,uRt:cam.rt,uUp:cam.up,uFw:cam.f,uSun:o.sun||[0,0,1],tDay:t.day,tLights:t.lights,tClouds:t.clouds,
      tP0:o.p0||G.black,uB0:o.b0||[0,0,1,1],uK0:o.k0||[0,0],tP1:o.p1||G.black,uB1:o.b1||[0,0,1,1],uK1:o.k1||[0,0],
      tMark:o.mark||G.black,uBM:o.bm||[0,0,1,1],uMarkA:o.markA||0,uCloud:o.cloud??1,uTime:o.time||0,uStars:o.stars??1,uSunDisk:o.disk??1,uNight:o.night??1,uAtm:o.atm??1,uAmb:o.amb??1,
      uRet:o.ret||[0,1,0,.05],uRet2:o.ret2||[0,0,0,0],uRetC:o.retC||[1,.55,.12],uHot:o.hot||[0,1,0,0],uHotC:o.hotC||[1,.5,.2],tState:o.state||G.black,uStateA:o.stateA||0});
    G.quad();
  }
}
const EU=[-13,43,17,59],LDN=[-2.6,49.8,2.7,53.2];
/* true position of the sun over the ground right now */
function realSun(d=new Date()){const h=d.getUTCHours()+d.getUTCMinutes()/60,doy=(d-Date.UTC(d.getUTCFullYear(),0,0))/864e5;
  return geo(23.44*Math.sin(2*Math.PI*(doy-80)/365.25),180-h*15);}

return {SKY,EU,LDN,Globe,realSun};
})();
/* ===== place ===== */
const $place=(()=>{
/* ============================================================
   PLACE — the real lie of the land around the park
   metres east / north of the launch pad: [e,n,width,depth,angle,height]
   ============================================================ */
const CANARY=[[-3731,547,59,63,80,235],[-3422,252,44,44,92,205],[-3625,445,75,61,170,200],[-3587,602,60,60,170,200],[-3373,569,75,70,79,156],[-3724,281,57,42,170,153],[-3821,320,79,85,170,153],[-3551,284,79,110,170,151],[-3457,-257,32,31,79,150],[-4091,219,40,21,86,140],[-3404,414,48,67,170,130],[-3850,791,64,23,170,111],[-2698,754,46,19,124,104],[-4138,249,41,20,175,98],[-3662,619,68,64,80,88],[-3772,632,68,59,80,80],[-3526,430,85,58,170,71]];
const EAST=[[-1794,71,64,20,50,102],[-1823,109,67,20,58,96],[-1853,148,70,21,67,84],[-1519,-269,27,27,128,80],[-1882,188,74,22,72,78],[-1942,277,95,19,80,73],[-1465,-345,33,18,42,61],[-1902,79,80,16,39,54],[-2396,364,50,95,89,52],[-1433,-394,58,16,45,50],[-462,584,51,25,178,64],[-277,567,110,61,1,36],[-630,-114,23,43,169,55],[-483,-103,72,18,87,36],[-612,-71,46,23,172,39],[-357,-7,120,45,144,27],[-568,203,50,18,80,39],[-531,197,49,18,84,39],[-589,89,17,71,169,30],[-401,-91,74,17,90,27],[-570,-101,81,18,82,24],[-366,137,44,18,90,30],[-530,-130,44,18,1,27],[262,81,191,58,95,27],[-3,217,51,22,123,48],[155,69,47,33,175,42],[-40,212,16,41,30,48],[151,165,48,56,93,27],[149,228,51,59,89,27],[154,109,48,54,92,27],[371,240,22,59,178,30],[57,223,89,53,8,21],[-80,208,41,17,120,39],[290,239,84,54,179,21]];
const SOUTH=[[-62,-869,134,74,15,9],[574,-585,93,112,176,9],[478,-912,95,85,121,11],[159,-767,77,59,21,9],[29,-645,68,68,99,9],[-122,-705,74,37,104,9],[74,-640,51,57,100,9],[428,-682,101,61,179,18],[-226,-701,61,39,107,9],[-170,-702,60,31,104,9],[190,-834,62,28,111,9],[657,-619,80,27,176,11],[-224,-747,61,28,17,9],[386,-605,43,45,176,9]];
const LAND=[{"p":[[-6988,-1303],[-2684,-1303],[-2597,-1091],[-2603,-884],[-2708,-608],[-2797,-479],[-2860,-186],[-2914,87],[-2907,166],[-2834,396],[-2688,638],[-2288,788],[-1985,798],[-1712,783],[-1588,648],[-1425,438],[-1238,178],[-988,-42],[-838,-127],[-628,-152],[-318,-127],[-193,-99],[-133,-87],[-8,-59],[127,-32],[202,-17],[282,-2],[342,10],[652,-2],[949,-40],[1676,-182],[2024,-145],[2381,-108],[2726,41],[2837,251],[3028,570],[3183,934],[3412,1248],[6012,2198],[6012,6998],[-6988,6998]],"i":[40,0,1,40,1,2,40,2,3,3,4,5,40,3,5,40,5,6,40,6,7,40,7,8,40,8,9,40,9,10,40,10,11,40,11,12,40,12,13,40,13,14,15,16,17,14,15,17,40,14,17,40,17,18,40,18,19,40,19,20,40,20,21,40,21,22,40,22,23,40,23,24,40,24,25,40,25,26,40,26,27,40,27,28,40,28,29,40,29,30,40,30,31,40,31,32,40,32,33,40,33,34,40,34,35,40,35,36,40,36,37,40,37,38,38,39,40]},{"p":[[-2420,-1503],[-2244,-1285],[-2190,-898],[-2293,-560],[-2455,-286],[-2529,-39],[-2523,237],[-2474,363],[-2380,467],[-2244,536],[-2089,534],[-2021,486],[-1586,-138],[-1490,-259],[-1394,-373],[-1144,-551],[-1038,-574],[-872,-621],[-843,-641],[-694,-691],[-412,-704],[-333,-694],[86,-577],[152,-591],[194,-558],[414,-510],[946,-555],[1476,-620],[1711,-642],[1945,-602],[2512,-539],[2883,-437],[3327,-118],[3712,498],[6012,998],[6512,-6502],[-2420,-6502]],"i":[0,36,35,35,34,33,35,33,32,35,32,31,35,31,30,0,35,30,0,30,29,0,29,28,0,28,27,0,27,26,0,26,25,25,24,23,0,25,23,0,23,22,0,22,21,0,21,20,0,20,19,0,19,18,0,18,17,0,17,16,0,16,15,0,15,14,12,11,10,12,10,9,13,12,9,14,13,9,14,9,8,14,8,7,14,7,6,14,6,5,14,5,4,14,4,3,14,3,2,14,2,1,14,1,0]}];
/* hills to the south: bearing, distance, height */
const RIDGE=[[[84,800,3],[87,800,3],[90,800,3],[93,800,3],[96,800,3],[99,800,3],[102,800,3],[105,800,3],[108,800,3],[111,800,3],[114,800,3],[117,1520,6],[120,1640,13],[123,1640,13],[126,1580,15],[129,1640,21],[132,1640,22],[135,1640,17],[138,1400,10],[141,1460,15],[144,1220,18],[147,1640,29],[150,1640,33],[153,1520,32],[156,1280,30],[159,1280,20],[162,1580,20],[165,1580,31],[168,1640,29],[171,1640,20],[174,1640,14],[177,1640,9],[180,1640,8],[183,1640,19],[186,1640,15],[189,1640,10],[192,1640,10],[195,1640,11],[198,1640,9],[201,1640,8],[204,1160,6],[207,1100,7],[210,1100,7],[213,1160,8],[216,1100,8],[219,1160,8],[222,1220,8],[225,1100,8],[228,1100,10],[231,1160,9],[234,1160,6],[237,1280,7],[240,1460,7],[243,1520,7],[246,1580,6],[249,800,3],[252,800,3],[255,800,3],[258,800,3],[261,800,3]],[[84,1700,3],[87,1700,3],[90,1700,3],[93,1700,3],[96,1700,3],[99,1700,3],[102,1700,3],[105,2600,6],[108,2300,10],[111,2420,11],[114,1940,18],[117,2000,21],[120,2180,25],[123,2240,30],[126,2360,37],[129,1820,33],[132,1880,35],[135,2060,37],[138,2600,46],[141,2660,48],[144,2300,44],[147,2600,50],[150,1700,36],[153,2540,52],[156,1880,40],[159,2840,59],[162,2480,52],[165,2420,51],[168,2420,51],[171,1880,41],[174,2120,46],[177,2060,44],[180,2360,50],[183,2300,48],[186,2240,46],[189,2420,46],[192,2420,44],[195,2420,43],[198,2420,41],[201,2600,39],[204,2720,40],[207,2780,40],[210,2720,40],[213,2420,39],[216,2420,40],[219,2840,41],[222,2840,40],[225,2840,14],[228,2600,6],[231,2840,4],[234,2840,4],[237,1700,5],[240,1700,5],[243,1760,5],[246,2120,5],[249,2840,5],[252,2780,6],[255,2840,5],[258,1700,3],[261,1700,3]],[[84,2900,3],[87,2900,3],[90,2900,3],[93,2900,3],[96,2900,3],[99,2900,3],[102,3200,5],[105,3200,6],[108,3560,8],[111,3560,20],[114,4340,39],[117,4160,48],[120,3920,53],[123,3860,56],[126,3620,56],[129,4040,90],[132,4040,102],[135,3920,113],[138,3920,119],[141,4040,125],[144,4100,129],[147,4100,127],[150,4100,126],[153,4100,125],[156,4100,103],[159,3140,69],[162,3200,65],[165,3140,61],[168,3020,55],[171,2900,51],[174,3200,54],[177,3320,56],[180,3320,51],[183,2900,43],[186,2900,43],[189,2900,44],[192,2900,44],[195,2900,45],[198,2900,43],[201,2900,41],[204,2900,41],[207,2900,40],[210,2900,40],[213,2900,42],[216,2900,42],[219,2900,42],[222,2900,41],[225,3500,45],[228,4280,27],[231,3560,11],[234,3380,8],[237,3500,6],[240,4100,5],[243,4220,6],[246,2900,6],[249,3920,5],[252,3260,6],[255,3260,10],[258,3500,6],[261,4160,5]],[[84,4400,3],[87,4400,3],[90,4400,3],[93,4400,3],[96,4400,3],[99,4640,6],[102,6080,10],[105,5900,21],[108,6080,57],[111,5720,63],[114,4880,54],[117,4460,52],[120,4400,54],[123,4760,61],[126,4460,71],[129,4400,72],[132,4400,82],[135,4400,86],[138,4400,88],[141,4400,88],[144,4400,114],[147,4400,110],[150,4400,96],[153,4400,93],[156,4400,84],[159,4400,63],[162,5480,70],[165,5480,64],[168,5960,63],[171,6080,60],[174,6140,48],[177,6140,45],[180,4460,31],[183,4400,28],[186,6140,46],[189,6140,44],[192,4400,28],[195,4400,26],[198,4400,28],[201,4400,31],[204,4400,34],[207,4520,34],[210,4700,33],[213,4460,28],[216,4400,39],[219,4400,47],[222,4400,46],[225,6140,49],[228,6140,36],[231,5840,29],[234,6080,25],[237,6140,41],[240,5660,19],[243,5900,8],[246,5840,8],[249,5900,8],[252,5900,6],[255,4640,4],[258,4700,5],[261,5120,5]]];

return {CANARY,EAST,SOUTH,LAND,RIDGE};
})();
/* ===== pad ===== */
const $pad=(()=>{
/* ============================================================
   PAD — Thames Barrier Park at blue hour: river, barrier, skyline
   ============================================================ */
const {HEAD,FSQ,Mesh,m4,v3,TAU,RAD,mix,ss,clamp}=$gfx;
const {CANARY,EAST,SOUTH,LAND,RIDGE}=$place;

/* the scene looks down the Green Dock: -z is a bearing of 150 degrees, the pad is the origin.
   the sun has just set at a bearing of 262, behind Canary Wharf */
const B0=150*RAD,CB=Math.cos(B0),SB=Math.sin(B0);
const at=(e,n)=>[e*CB-n*SB,-(e*SB+n*CB)];            // metres east / north of the pad → x, z
const brg=b=>[Math.sin(b*RAD-B0),-Math.cos(b*RAD-B0)];
const SUN='vec3(.927,0.,.375)';

const MVS=`#version 300 es
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec2 aT;
uniform mat4 uVP,uM;out vec3 vP,vN,vO;out vec2 vT;
void main(){vec4 w=uM*vec4(aP,1.);vP=w.xyz;vO=aP;vN=mat3(uM)*aN;vT=aT;gl_Position=uVP*w;}`;

const SKYFN='#define SUN '+SUN+`
uniform float uTime;
vec3 skyFull(vec3 d){float y=max(d.y,0.);
  float ca=dot(normalize(vec3(d.x,.0001,d.z)),SUN)*.5+.5,az=pow(ca,3.2);
  vec3 zen=vec3(.010,.022,.060),mid=mix(vec3(.022,.045,.105),vec3(.10,.085,.15),az),hor=mix(vec3(.060,.080,.150),vec3(1.05,.34,.10),az);
  vec3 c=mix(mid,zen,smoothstep(.10,.62,y));c=mix(hor,c,smoothstep(-.02,.24,y));c+=vec3(1.3,.40,.08)*az*exp(-y*15.)*.62;c+=vec3(.30,.115,.125)*(1.-az)*exp(-pow((y-.105)/.075,2.))*.62;
  if(d.y>.015){vec2 p=d.xz/(d.y+.09);float n=fbm(p*vec2(.55,1.5)+uTime*.006+3.),m=fbm(p*vec2(1.6,4.2)-uTime*.004);
    float k=smoothstep(.50,.82,n*.72+m*.33);vec3 lit=mix(vec3(.030,.040,.075),vec3(1.25,.40,.18),az*exp(-y*3.2));c=mix(c,lit,k*.75*smoothstep(.015,.12,d.y));}
  return c;}
`;
const DUSK='#define SUN '+SUN+`
uniform float uDusk,uTime;uniform sampler2D tSky;
vec3 sky(vec3 d){return textureLod(tSky,vec2(atan(d.x,-d.z)/6.2831853+.5,asin(clamp(d.y,-1.,1.))/PI+.5),0.).rgb*uDusk;}
`;
const FBAKE=HEAD+SKYFN+`in vec2 vUv;out vec4 o;void main(){float a=(vUv.x-.5)*6.2831853,b=(vUv.y-.5)*PI;o=vec4(skyFull(vec3(sin(a)*cos(b),sin(b),-cos(a)*cos(b))),1.);}`;
const FS=HEAD+DUSK+`in vec3 vP,vN,vO;in vec2 vT;out vec4 o;
uniform vec3 uCam,uCol,uL,uLc,uEm;uniform vec4 uMat;uniform int uId;uniform sampler2D tA,tR;uniform vec2 uRes;uniform float uClip,uDoor,uGlow;
// env with roughness: blend toward the hemisphere average
vec3 env(vec3 d,float r){vec3 s=sky(normalize(vec3(d.x,abs(d.y)*.9+.06*r,d.z)));vec3 g=vec3(.012,.016,.020)*uDusk;vec3 h=mix(vec3(.05,.055,.085)*uDusk,s,1.-r*.75);return mix(g,h,smoothstep(-.25-.4*r,.12+.3*r,d.y));}
vec3 lamp(vec3 p,vec3 n,vec3 v,vec3 al,float me,float ro){vec3 l=uL-p;float d2=dot(l,l);l/=sqrt(d2);vec3 E=uLc/(1.+d2/46.)+uLc*.55/(1.+d2/900.);
  float nl=max(dot(n,l)*.85+.15,0.);vec3 h=normalize(l+v);float a=ro*ro+.002,nh=max(dot(n,h),0.),q=nh*nh*(a*a-1.)+1.;float D=a*a/(PI*q*q);
  vec3 f0=mix(vec3(.04),al,me);return E*nl*(al*(1.-me)*.32+f0*min(D,40.)*.22);}
vec3 shade(vec3 p,vec3 n,vec3 v,vec3 al,float me,float ro){vec3 f0=mix(vec3(.04),al,me);float fr=pow(1.-max(dot(n,v),0.),5.);
  vec3 amb=env(n,1.)*al*(1.-me)*1.35;vec3 r=reflect(-v,n);vec3 sl=vec3(1.,.36,.12)*uDusk*max(dot(n,SUN)*.96+.04,0.);
  return amb+al*(1.-me)*sl*.75+env(r,ro)*(f0+(max(vec3(1.-ro),f0)-f0)*fr)+lamp(p,n,v,al,me,ro);}
vec3 haze(vec3 c,vec3 v,float d,float k){return mix(c,sky(normalize(vec3(-v.x,.03,-v.z))),1.-exp(-d*k));}
float seg(float d,float w){float f=fwidth(d);return smoothstep(w+f,w-f,abs(d));}
void main(){
  if(vP.y<uClip)discard;
  vec3 n=normalize(vN),v=normalize(uCam-vP);if(!gl_FrontFacing)n=-n;float dist=length(uCam-vP);
  vec3 al=uCol,em=uEm;float me=uMat.x,ro=uMat.y;vec3 c;
  if(uId==1){al=pow(texture(tA,vT).rgb,vec3(2.2));ro=.32;me=0.;c=shade(vP,n,v,al,me,ro)*1.15;float rim=pow(1.-max(dot(n,v),0.),3.);c+=sky(normalize(SUN+vec3(0.,.08,0.)))*(rim*.75+.16)*max(0.,dot(n,SUN)*.8+.2);}
  else if(uId==2){ // buildings: id in the thousands of u; 1-19 are white render
    float s=floor(vT.x/1000.);vec2 uv=vec2(vT.x-s*1000.,vT.y);bool white=s<20.;vec2 cell=white?vec2(3.2,2.95):vec2(3.4,3.6),g=uv/cell,id=floor(g),f=fract(g);
    float on=step(white?.70:.64,h21(id+s*7.1)),br=h21(id*1.7+3.)*.8+.2;float w=step(.14,f.x)*step(f.x,white?.62:.86)*step(.26,f.y)*step(f.y,.84);
    float px=fwidth(g.y),fade=clamp(1.5-px*1.7,0.,1.);vec3 wc=mix(vec3(1.,.60,.27),vec3(.70,.84,1.),step(.80,h21(id*.37+s)));
    float vert=step(abs(n.y),.5);vec3 wall=white?vec3(.50,.49,.46):mix(vec3(.10,.095,.09),vec3(.20,.13,.095),h11(s*3.7));
    if(white){wall*=mix(1.,step(.16,f.y)*.45+.62,fade);wall+=vec3(.05,.055,.07);}c=shade(vP,n,v,mix(wall,vec3(.03,.035,.045),w*fade*.8*vert),0.,.5);
    c=haze(c,v,dist,.00013);c+=vert*wc*mix(.085,on*w*br*1.15,fade)*.85*exp(-dist*.00010);}
  else if(uId==3){ // park: mown grass, path down to the river, launch apron
    if(abs(vP.x)<17.&&vP.z>25.&&vP.z<222.)discard;
    float r=length(vP.xz);float nz=fbm(vP.xz*2.3),b=fbm(vP.xz*.21+9.),fine=vn(vP.xz*24.);
    vec3 grass=mix(vec3(.014,.036,.012),vec3(.045,.085,.022),nz*.7+b*.5-.2)*(.65+.7*fine);grass*=mix(.78,1.12,smoothstep(-.12,.12,sin(vP.x*.9)));
    vec3 stone=vec3(.125,.112,.100)*(.75+.35*vn(vP.xz*vec2(3.,6.)));
    float path=max(smoothstep(.15,-.15,abs(abs(vP.x)-19.4)-1.5)*step(20.,vP.z),smoothstep(.2,-.2,max(abs(vP.x+2.)-9.,abs(vP.z+18.)-36.)));
    al=mix(grass,stone,path);ro=mix(.95,.62,path);
    float pad=smoothstep(8.6,8.45,r);vec3 conc=vec3(.135,.135,.138)*(.7+.35*fbm(vP.xz*1.6))*(1.-.35*fbm(vP.xz*.7+4.));
    float a=atan(vP.z,vP.x);float hz=smoothstep(4.55,4.6,r)*smoothstep(5.55,5.5,r);float st=smoothstep(-.06,.06,sin(a*28.+r*2.2));
    conc=mix(conc,mix(vec3(.018),vec3(.62,.38,.035),st)*(.6+.5*nz),hz);
    conc*=1.-.7*seg(r-7.4,.035);al=mix(al,conc,pad);ro=mix(ro,.62-.25*b,pad);
    if(r<4.02)discard;
    n=normalize(n+vec3(nz-.5,0.,fine-.5)*mix(.55,.10,max(pad,path)));c=shade(vP,n,v,al,0.,ro);c+=al*vec3(.30,.30,.42)*uDusk;
    {float zc=(floor(vP.z/9.)+.5)*9.;vec2 lp=vec2(sign(vP.x)*19.4,zc);float ok=step(12.,zc)*step(zc,220.);vec2 e=vP.xz-lp;float dd=dot(e,e);c+=ok*(al*vec3(3.6,2.1,1.0)*1.6/(1.+dd*.30)+vec3(6.,3.7,1.8)*smoothstep(.16,.10,length(e)));}
    c+=vec3(1.4,.10,.03)*uGlow*uDoor*exp(-max(r-4.,0.)*.55)*.7;}
  else if(uId==8){ // the hills of Charlton, Woolwich and Eltham, houses alight
    vec2 g=vT/vec2(17.,5.5),id=floor(g),f=fract(g)-.5;float px=max(fwidth(g.x),fwidth(g.y));float h=h21(id+3.),town=smoothstep(.40,.62,fbm(vT*.0042+7.));
    c=vec3(.016,.026,.022)*uDusk*(.6+.8*vn(vT*vec2(.05,.12)));c+=vec3(1.,.36,.12)*.012*uDusk;c=haze(c,v,dist,.00034);
    float lit=step(.52,h)*town*smoothstep(.0,.25,1.-vN.x);float sz=.16+.10*h11(h*91.);c+=lit*mix(vec3(1.,.55,.20),vec3(1.,.85,.66),h11(h*37.))*mix(smoothstep(sz,sz*.3,length(f*vec2(1.,.6)))*2.6,.16,clamp(px*.9-.25,0.,1.))*exp(-dist*.00013);}
  else if(uId==9){ // the rest of the ground: roofs and roads too far to matter, lamps that do
    if(abs(vP.x)<17.&&vP.z>25.&&vP.z<222.)discard;
    vec2 g=vP.xz/31.,id=floor(g),f=fract(g)-.5;f+=(h13(id.x*7.1+id.y*131.).xy-.5)*.7;al=vec3(.030,.034,.030)*(.6+.8*vn(vP.xz*.05));c=shade(vP,n,v,al,0.,.9);c=haze(c,v,dist,.0003);
    float px=length(fwidth(vP.xz));c+=step(.45,h21(id+11.))*vec3(1.,.55,.22)*(exp(-dot(f,f)*160.)*3.2+exp(-dot(f,f)*14.)*.10)*exp(-dist*.0002)/(1.+px*px*.02);}
  else if(uId==4){ // hedges
    float k=vn(vP.xz*9.+vP.y*7.)*.6+vn(vP.xy*21.+vP.z*17.)*.4;al=mix(vec3(.008,.024,.010),vec3(.050,.098,.030),k)*(.35+.65*smoothstep(0.,1.2,vO.y));
    n=normalize(n+(vec3(k,vn(vP.zy*13.),vn(vP.xz*15.))-.5)*1.1);c=shade(vP,n,v,al,0.,.9)*1.35+al*vec3(.50,.54,.74)*uDusk*(.35+.65*max(n.y,0.));
    float e=abs(abs(vP.x)-19.4),lz=.5+.5*cos(vP.z*6.2832/9.+3.1416);c+=al*vec3(3.6,2.0,.95)*exp(-e*.24)*(.25+.75*lz)*step(12.,vP.z);}
  else if(uId==5){ // river: long smears of whatever stands above it
    if(abs(vP.x)<17.4&&vP.z>24.&&vP.z<223.)discard;
    vec2 q=vP.xz;float t=uTime;vec2 g=vec2(0.);float A=1.;mat2 R=mat2(.8,.6,-.6,.8);vec2 s=q*.10;float px=length(fwidth(q));
    for(int i=0;i<5;i++){float a=vn(s+t*.5),bx=vn(s+vec2(.12,0.)+t*.5),bz=vn(s+vec2(0.,.12)+t*.5);g+=vec2(bx-a,bz-a)*A*smoothstep(9.,1.,px*exp2(float(i))*.10);s=R*s*2.15+vec2(t*.13,0.);A*=.66;}
    vec3 N=normalize(vec3(-g.x*1.6,1.,-g.y*1.6));vec2 uv=gl_FragCoord.xy/uRes;float near=1./(1.+dist*.020);
    vec3 rf=vec3(0.);float W=0.;for(int i=0;i<7;i++){float k=float(i)/6.,w=1.-.65*k;vec2 o=vec2(g.x*(.05+.10*k)*(.3+near),(g.y*.16-k*.085)*(.35+near)+g.y*.05);rf+=texture(tR,clamp(uv+vec2(o.x,o.y),.002,.998)).rgb*w;W+=w;}rf/=W;
    float cs=max(dot(N,v),0.),fr=.03+.97*pow(1.-cs,4.6);c=mix(vec3(.010,.020,.030)*uDusk,rf,clamp(fr*1.08,0.,1.));c*=.82+.36*clamp(.5+g.y*2.4,0.,1.);
    c+=lamp(vP,N,v,vec3(.02,.03,.035),0.,.16)*.6;{vec3 rl=normalize(uL-vP),H=normalize(rl+v);c+=uLc*pow(max(dot(H,N),0.),110.)*.016/(1.+dot(uL-vP,uL-vP)*1e-5);}
    c=haze(c,v,dist,.00016);}
  else if(uId==6){ // barrier hoods: ribbed stainless steel outside, lamplight inside
    vec3 g0=normalize(vN);bool ins=dot(g0,v)<0.;n=ins?-g0:g0;float rib=abs(fract(vT.x*15.)-.5),e=smoothstep(.5,.43,rib),str=vn(vec2(vT.y*44.,floor(vT.x*15.)*7.3))*.6+.4*vn(vec2(vT.y*160.,floor(vT.x*15.)*3.1));
    if(ins){c=mix(vec3(1.5,.62,.10),vec3(3.4,1.75,.42),smoothstep(.15,.75,vT.x)*(1.-.45*abs(vT.y*2.-1.)))*(.70+.30*e)*(.8+.3*str)*uDusk;}
    else{n=normalize(n+vec3(.5,0.,.5)*(1.-e)*.22);c=shade(vP,n,v,vec3(.66,.67,.70)*(.86+.18*str),1.,.16+.10*str)*mix(.42,1.,e)*1.25;
      c+=vec3(.60,.70,.92)*mix(.45,1.,e)*.045*(.6+.4*n.y);c+=vec3(1.,.36,.12)*pow(max(dot(n,normalize(SUN+vec3(0.,.25,.15))),0.),1.6)*(.65+.35*str)*mix(.35,1.,e)*.85*uDusk;}
    c=haze(c,v,dist,.00014);}
  else if(uId==10){ // garden floor: white gravel paths between bands of planting
    float ax=abs(vP.x),gr=smoothstep(.12,.0,abs(ax-2.9)-.42),k=vn(vP.xz*7.)*.6+.4*vn(vP.xz*23.);bool up=n.y>.5;
    al=up?mix(mix(vec3(.030,.040,.018),vec3(.085,.060,.105),smoothstep(1.9,1.2,ax))*(.5+k),vec3(.30,.28,.25)*(.8+.3*k),gr):vec3(.105,.10,.094)*(.75+.4*vn(vec2(vP.x*.5,vP.y*4.)))*(1.-.45*seg(fract(vP.x*.25)-.5,.012));
    c=shade(vP,n,v,al,0.,.9)*(up?1.5:.45);float lz=.5+.5*cos(vP.z*6.2832/9.+3.1416);c+=al*vec3(3.6,2.0,.95)*(.05+.05*lz);}
  else if(uId==7){ // inside the silo
    float d=-vP.y;float a=atan(vP.z,vP.x);al=vec3(.12)*(.6+.5*vn(vec2(a*9.,d*3.)));c=lamp(vP,n,v,al,.2,.5);
    float st=smoothstep(.10,.06,abs(fract(a/6.2832*8.)-.5))*step(.25,fract(d*.42));c+=vec3(3.6,.22,.06)*st*uGlow*smoothstep(-.3,.6,d)+vec3(.35,.02,.01)*uGlow*exp(-d*.12);}
  else c=shade(vP,n,v,al,me,ro)+em;
  o=vec4(max(c,0.),dist);}`;
const FSKY=HEAD+DUSK+`in vec2 vUv;out vec4 o;uniform vec3 uRt,uUp,uFw;
void main(){vec2 q=vUv*2.-1.;vec3 d=normalize(uFw+uRt*q.x+uUp*q.y);vec3 c=sky(d);
  if(d.y>.05){vec3 p=d*150.,i=floor(p);float r=h31(i);if(r>.988){float q2=length(fract(p)-.5-(h13(r*913.)-.5)*.6);c+=smoothstep(.2,0.,q2)*pow(h11(r*511.),4.)*vec3(.8,.9,1.)*1.6*smoothstep(.12,.5,d.y);}}
  o=vec4(c,1e4);}`;
/* exhaust plume: a camera-facing sheet along an axis */
const PVS=HEAD+`uniform mat4 uVP;uniform vec3 uA,uDir,uCam;uniform vec2 uSz;out vec2 vT;
void main(){vec2 k=vec2(gl_VertexID&1,gl_VertexID>>1);vec3 s=normalize(cross(uDir,uCam-uA));vT=vec2(k.x*2.-1.,k.y);gl_Position=uVP*vec4(uA+uDir*(k.y*uSz.y-uSz.x*.25)+s*vT.x*uSz.x,1.);}`;
const PFS=HEAD+`in vec2 vT;out vec4 o;uniform float uTime,uI,uVac;uniform vec3 uTint;
void main(){float y=clamp(vT.y,1e-3,.999),x=vT.x;float n=vn(vec2(x*4.,y*7.-uTime*21.)),m=vn(vec2(x*9.+5.,y*17.-uTime*37.));
  float w=mix(.16+.34*smoothstep(0.,.30,y)*(1.-.35*y),.10+.9*pow(y,.65),uVac);w*=.86+.30*(n-.5)*smoothstep(.05,.4,y);
  float r=abs(x)/w;float core=exp(-r*r*mix(3.2,4.5,uVac));float len=pow(1.-y,mix(1.5,2.6,uVac));
  float sh=1.+.55*(1.-uVac)*sin(y*46.)*exp(-y*7.);float hot=exp(-r*r*9.)*exp(-y*mix(3.4,7.,uVac));
  vec3 c=mix(vec3(1.,.24,.045),vec3(1.,.66,.28),clamp(core*len*1.3,0.,1.));c=mix(c,uTint,uVac);
  c=c*core*len*(.6+.8*m)*sh*mix(5.,.9,uVac)+vec3(1.,.93,.82)*hot*mix(26.,9.,uVac)*sh;c*=smoothstep(1.,.75,abs(x))*smoothstep(0.,.03,y);
  o=vec4(c*uI,1.);}`;
/* sparks & embers: position is a pure function of time */
const SVS=HEAD+`uniform mat4 uVP;uniform float uT,uN,uGrav,uSize,uSpd,uAsp,uLife,uSpread,uFloor;uniform vec3 uO;out vec2 vT;out float vA;out float vH;
void main(){float i=float(gl_InstanceID);vec3 r=h13(i+1.7),q=h13(i*3.1+9.);float born=r.x*uSpread,a=uT-born;float life=uLife*(.5+r.y);float k=a/life;
  float th=q.x*6.2832,el=mix(.05,1.25,q.y*q.y);vec3 d=vec3(cos(th)*cos(el),sin(el),sin(th)*cos(el));float sp=uSpd*(.35+q.z);float dr=1.6;float e=(1.-exp(-a*dr))/dr;
  vec3 p=uO+d*sp*e+vec3(0.,-uGrav*a*a*.5,0.);float e2=exp(-a*dr);vec3 vel=d*sp*e2+vec3(0.,-uGrav*a,0.);if(p.y<uFloor){p.y=uFloor+.02;vel.y=0.;}
  vec4 c=uVP*vec4(p,1.),c2=uVP*vec4(p-vel*.035,1.);vec2 s=c.xy/c.w,t=c2.xy/c2.w;vec2 dv=(s-t)*vec2(uAsp,1.);float L=length(dv);dv=L>1e-5?dv/L:vec2(1.,0.);
  vec2 cr=vec2(gl_VertexID&1,gl_VertexID>>1);vT=cr*2.-1.;float w=uSize*(.5+r.z)/c.w;vec2 pr=vec2(-dv.y,dv.x)*vT.x*w;vec2 al=mix(t,s,cr.y)*vec2(uAsp,1.)+dv*vT.y*w;
  vA=(a>0.&&k<1.&&c.w>.1)?(1.-k)*(1.-k):0.;vH=1.-k;gl_Position=vA>0.?vec4((al+pr)/vec2(uAsp,1.),c.z/c.w,1.):vec4(2.,2.,2.,1.);}`;
const SFS=HEAD+`in vec2 vT;in float vA,vH;out vec4 o;uniform vec3 uC;void main(){float d=exp(-vT.x*vT.x*4.)*smoothstep(1.,.6,abs(vT.y));o=vec4(mix(vec3(1.,.18,.03),uC,vH)*d*vA*9.,1.);}`;
/* smoke volume */
const VFS=HEAD+DUSK+`in vec2 vUv;out vec4 o;uniform vec3 uPos,uRt,uUp,uFw,uL,uLc;uniform sampler3D tN;uniform sampler2D tS;uniform float uTL,uMy,uSteam,uJ;uniform int uSteps;
float dens(vec3 p){
  float t=uTL,r=length(p.xz);float D=0.;vec3 q=p;
  if(t>0.){float Rf=5.+58.*(1.-exp(-t*.62)),h=2.2+10.*(1.-exp(-t*.55));
    float an=atan(p.z,p.x);float lob=.78+.38*texture(tN,vec3(an*.35,.3,t*.02)).r;Rf*=lob;
    h*=.55+.95*texture(tN,vec3(p.xz*.011,.6+t*.015)).r;
    float x=(r-Rf*.66)/(Rf*.42),y=(p.y-h*.36)/(h*.72);float ring=1.-(x*x+y*y);
    float inner=(1.-smoothstep(Rf*.3,Rf*.75,r))*(1.-smoothstep(0.,h*.55,p.y));D=max(ring,inner*.85);
    float top=uMy-1.;if(top>2.){float cw=2.0+min(7.,(top-p.y)*.085)*(1.-exp(-t*.9));float c=1.-r/cw;c*=smoothstep(top+1.,top-6.,p.y);D=max(D,c*1.15);}
    q.xz*=1.-.28*(1.-exp(-t*.5));q.y-=t*2.6*smoothstep(0.,30.,p.y);q+=vec3(0.,-t*1.1,0.);}
  if(uSteam>0.){float s=(1.-smoothstep(2.6,6.+p.y*.9,r))*exp(-p.y*.40)*uSteam;D=max(D,s*.62);if(t<=0.)q=p*2.2+vec3(uTime*.5,-uTime*2.4,0.);}
  if(D<=0.)return 0.;vec4 n=texture(tN,q*.019);vec4 m=texture(tN,q*.061+n.x*.13);vec4 k=textureLod(tN,q*.21+m.x*.08,0.);
  float f=n.r*.46+m.r*.34+k.g*.20;D=min(D,1.);float e=D*1.25-(1.-f)*1.42;return clamp(e*3.4,0.,1.);}
void main(){vec2 u=vUv*2.-1.;vec3 rd=normalize(uFw+uRt*u.x+uUp*u.y),ro=uPos;float far=texture(tS,vUv).a;
  // slab · cylinder bounds
  float top=max(20.,uMy+3.),t0=0.,t1=min(far,3000.);if(abs(rd.y)>1e-4){float a=(-3.8-ro.y)/rd.y,b=(top-ro.y)/rd.y;t0=max(t0,min(a,b));t1=min(t1,max(a,b));}
  float Rb=uTL>0.?75.:16.;float A=dot(rd.xz,rd.xz),B=dot(ro.xz,rd.xz),C=dot(ro.xz,ro.xz)-Rb*Rb,h=B*B-A*C;
  if(h<0.||t1<=t0){o=vec4(0.,0.,0.,1.);return;}h=sqrt(h);t0=max(t0,(-B-h)/A);t1=min(t1,(-B+h)/A);if(t1<=t0){o=vec4(0.,0.,0.,1.);return;}
  float ds=(t1-t0)/float(uSteps);float tr=1.;vec3 S=vec3(0.);float t=t0+ds*fract(ign(gl_FragCoord.xy)+uJ);vec3 ambT=env0(vec3(0.,1.,0.)),ambH=sky(normalize(SUN+vec3(0.,.08,0.)));
  for(int i=0;i<uSteps;i++){vec3 p=ro+rd*t;float d=dens(p);
    if(d>.01){vec3 l=uL-p;float d2=dot(l,l),ld=sqrt(d2);l/=ld;float od=dens(p+l*1.8)*1.8+dens(p+l*5.)*3.6;
      vec3 E=uLc/(1.+d2/88.)*(exp(-od*.55)*.85+.15*exp(-od*.12));float up=dens(p+vec3(2.2,2.2,.9))+dens(p+vec3(5.4,5.2,2.2))*1.3;
      vec3 col=E*.46*vec3(1.,.84,.70)+ambT*(.35+1.3*exp(-up*1.1))+ambH*exp(-up*1.7)*.62;
      float a=1.-exp(-d*ds*.95);S+=tr*a*col;tr*=1.-a;if(tr<.02)break;}
    t+=ds;}
  o=vec4(S,tr);}`.replace('float dens(','vec3 env0(vec3 d){return sky(d)+vec3(.012,.016,.028)*uDusk;}\nfloat dens(');
/* 3x3 filter: exactly the footprint over which the ray-start noise averages out */
const VCOMP=HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;uniform vec2 px;void main(){vec4 a=texture(t,vUv)*.16;for(int i=-1;i<2;i+=2){float f=float(i);a+=(texture(t,vUv+px*vec2(f,0.))+texture(t,vUv+px*vec2(0.,f)))*.12+(texture(t,vUv+px*vec2(f,1.))+texture(t,vUv+px*vec2(f,-1.)))*.09;}o=a;}`;

class Pad{
  constructor(G,noise,rocket){this.G=G;this.noise=noise;this.R=rocket;
    this.p=G.prog(MVS,FS);this.ps=G.prog(FSQ,FSKY);this.pp=G.prog(PVS,PFS);this.pk=G.prog(SVS,SFS);this.pv=G.prog(FSQ,VFS);this.pc=G.prog(FSQ,VCOMP);
    {const gl=G.gl,k=this.sky=G.target(2048,1024);gl.bindTexture(gl.TEXTURE_2D,k.tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);gl.disable(gl.DEPTH_TEST);G.blend(null);G.bind(k);G.use(G.prog(FSQ,FBAKE),{uTime:0});G.quad();}
    const g=m=>G.mesh(m),quad=(x0,z0,x1,z1,y)=>({v:[x0,y,z1,0,1,0,0,0,x1,y,z1,0,1,0,1,0,x0,y,z0,0,1,0,0,1,x1,y,z0,0,1,0,1,1],i:[0,1,2,2,1,3]});
    const flat=(P,I,y)=>({v:P.flatMap(([e,n])=>{const [x,z]=at(e,n);return [x,y,z,0,1,0,x,z];}),i:I||P.slice(2).flatMap((_,k)=>[0,k+1,k+2])});
    // a box given as the survey gives it: centre, size, angle of its long side from east
    const survey=([e,n,w,d,a,h],id,y=-1)=>{const [x,z]=at(e,n),[cx,cz]=at(Math.cos(a*RAD),Math.sin(a*RAD));return Mesh.xf(Mesh.box(0,y,0,w,h-y,d,1000*id),m4.trs([x,0,z],[0,Math.atan2(-cz,cx),0]));};
    const reuv=(m,su,sv,id)=>{for(let k=0;k<m.v.length;k+=8){m.v[k+6]=Math.abs(m.v[k+6])*su+1000*id;m.v[k+7]*=sv;}return m;};
    let sd=7;const rnd=()=>(sd=sd*16807%2147483647)/2147483647;
    // land and river
    this.river=g(quad(-7500,-7500,7500,7500,-4));
    this.land=g(Mesh.join(LAND.map(l=>flat(l.p,l.i,-.3))));
    const wall=[];for(const l of LAND)l.p.forEach((p,k)=>{const q=l.p[(k+1)%l.p.length];if(Math.max(Math.abs(p[0]),Math.abs(q[0]))>3400)return;const L=Math.hypot(q[0]-p[0],q[1]-p[1]);wall.push(survey([(p[0]+q[0])/2,(p[1]+q[1])/2,L+1,1.2,Math.atan2(q[1]-p[1],q[0]-p[0])/RAD,.75],0,-8));});
    this.wall=g(Mesh.join(wall));
    const PK=[[-133,-86],[-8,-58],[127,-31],[108,190],[-122,232],[-140,190]];this.ground=g(flat(PK,null,0));
    // the Green Dock: a sunken garden of clipped yew waves, 200 m long, aimed at the Barrier
    const bank=sdv=>Mesh.grid(90,6,(u,v)=>{const z=mix(25,222,sdv>0?u:1-u),x=mix(17.2,11.2,v);return [sdv*x,mix(.05,-4.2,v)+.35*Math.sin(v*Math.PI)*(1+.6*Math.sin(z*.31+sdv)),z];});
    const hed=[bank(1),bank(-1)];
    const row=(x0,z0,z1,w,h0,h1,f,ph,y)=>Mesh.grid(Math.ceil((z1-z0)*.85),7,(u,v)=>{const z=mix(z0,z1,u),a=v*Math.PI,k=Math.min(1,Math.min(u,1-u)*(z1-z0)*1.4+.02),q=.5+.5*Math.sin(z*f+ph),hh=mix(h0,h1,q*q*(3-2*q));
      return [x0+Math.sign(Math.cos(a))*Math.pow(Math.abs(Math.cos(a)),.45)*w*Math.min(1,k+.1),y+Math.pow(Math.sin(a),.4)*hh*k,z];});
    [-9.4,-6.9,-4.5,4.5,6.9,9.4].forEach((x,k)=>{let z=33+k%3*3;while(z<205){const L=11+rnd()*13;hed.push(row(x,z,z+L,.98,1.0,3.1,.30+.05*(k%2),k*1.7,-4.2));z+=L+1.6;}});
    hed.push(row(-1.2,34,206,.5,.35,.6,1.9,0,-4.2),row(1.3,34,206,.55,.4,.7,1.5,2,-4.2));
    [[-22.6,14,205],[22.6,14,205]].forEach(([x,a,b],k)=>hed.push(row(x,a,b,.7,1.0,1.15,.4,k,0)));
    // pines and planes along the edges of the lawns
    const blob=(x,y,z,r,q)=>Mesh.grid(9,6,(u,v)=>{const a=-u*TAU,b=(v-.5)*Math.PI,k=r*(1+.20*Math.sin(a*3+q)*Math.cos(b*4+q*2)+.12*Math.sin(a*5-b*3+q*3));return [x+Math.cos(a)*Math.cos(b)*k,y+Math.sin(b)*k*.72,z+Math.sin(a)*Math.cos(b)*k];});
    const trunk=[],tree=(x,z,h)=>{trunk.push(Mesh.box(x,-.3,z,.34,h*.55,.34));for(let k=0;k<6;k++){const a=rnd()*TAU,r=h*(.10+.17*rnd());hed.push(blob(x+Math.cos(a)*r,h*(.48+.42*rnd()),z+Math.sin(a)*r,h*(.19+.10*rnd()),rnd()*9));}};
    for(const sdv of [-1,1])for(let z=52;z<215;z+=8.5+rnd()*5)tree(sdv*(27+rnd()*8),z,6.5+rnd()*3.5);
    for(let k=0;k<34;k++){const e=mix(-125,118,rnd()),n=mix(150,186,rnd()),[x,z]=at(e,n);if(Math.abs(x)>26)tree(x,z,7+rnd()*4);}
    for(let k=0;k<22;k++){const n=mix(-40,170,k/21),[x,z]=at(-130+rnd()*4,n),[x2,z2]=at(112+rnd()*4,n);tree(x,z,6+rnd()*3);if(n>-20)tree(x2,z2,6+rnd()*3);}
    this.hedge=g(Mesh.join(hed));this.trunk=g(Mesh.join(trunk));
    this.dockM=g(Mesh.join(quad(-17.2,25,17.2,222,-4.15),Mesh.box(0,-4.3,24.7,35,4.4,.6),Mesh.box(0,-4.3,222.3,35,4.4,.6)));
    this.lampsM=g(Mesh.join([...Array(23)].flatMap((_,k)=>[-1,1].map(q=>Mesh.box(q*19.4,0,13.5+k*9,.13,.85,.13)))));
    // Pavilion of Remembrance: a thin timber roof on a scatter of steel columns
    {const [x,z]=at(22.5,-30),col=[];for(let k=0;k<23;k++)col.push(Mesh.box(x+(rnd()-.5)*11,-.2,z+(k/22-.5)*21,.17,7.3,.17));this.pav=g(Mesh.join(col));this.roof=g(Mesh.box(x,7.05,z,14,.38,25));this.soffit=g(quad(x-6.8,z-12.3,x+6.8,z+12.3,7.03));}
    // the Barrier: nine piers; the seven with rising gates carry a tall hood and a short one, both open to the east
    const hood=[],pier=[],mach=[],deck=[],red=[];
    [[164,-77,36,0],[164,-114,36,0],[165,-153,50,.74],[172,-194,64,1],[180,-265,65,1],[186,-337,65,1],[192,-405,64,1],[199,-479,65,1],[199,-522,50,.74]].forEach(([e0,n0,L,s],k)=>{
      const ang=7*RAD,ca=Math.cos(ang),sa=Math.sin(ang),W=5.4,q=(a,b)=>at(e0+a*ca-b*sa,n0+a*sa+b*ca),P=(a,y,b)=>{const [x,z]=q(a,b);return [x,y,z];};
      const hull=[];for(let i=0;i<=8;i++){const t=(i/8-.5)*Math.PI;hull.push(q(L/2-W+Math.cos(t)*W*1.0,Math.sin(t)*W));}hull.push(q(-L/2+W*1.4,W),q(-L/2,W*.35),q(-L/2,-W*.35),q(-L/2+W*1.4,-W));
      const dk=s?3.2:.8;pier.push(Mesh.prism(hull,-9,dk));const box=(a,b,y,w,h,d,M)=>M.push(Mesh.xf(Mesh.box(0,y,0,w,h,d),m4.trs([...[q(a,b)[0]],0,q(a,b)[1]],[0,Math.atan2(-at(ca,sa)[1],at(ca,sa)[0]),0])));
      for(let i=0;i<5;i++)for(const sdv of [-1,1])box(L*(.10+.085*i),sdv*(W+.05),dk-1.3,1.5,.5,.16,deck);
      if(!s)return;
      const fix=(m,ax)=>{for(let i=0;i<m.v.length;i+=8){const p=m.v.slice(i,i+3),c=P(ax,1,0);if(m.v[i+3]*(p[0]-c[0])+m.v[i+4]*(p[1]-c[1])+m.v[i+5]*(p[2]-c[2])<0)for(let j=3;j<6;j++)m.v[i+j]*=-1;}return m;};
      // pointed arch: two arcs meeting at the ridge
      const cowl=(a0,len,w,h,y0,pow,lean,round)=>{const c=(h*h-w*w)/(2*w),R=w+c,tm=Math.asin(Math.min(1,h/R));
        return fix(Mesh.grid(26,28,(u,v)=>{const sdv=v<.5?1:-1,t=(1-Math.abs(v*2-1))*tm;let b=sdv*(R*Math.cos(t)-c),y=R*Math.sin(t);if(round){const f=v*Math.PI;b=Math.cos(f)*w;y=Math.pow(Math.sin(f),.78)*h;}
          const k=Math.pow(1-Math.pow(1-u,2.3),.56),kw=.30+.70*Math.sqrt(Math.max(0,1-Math.pow(1-u,2.4)));y*=k;return P(a0+len*u+lean*(y/h)*(y/h)*u,y0+y,b*kw);}),a0+len*.6);};
      hood.push(cowl(-L*.47,19*s,7.6*s,25.5*s,-.8,1,2.2*s),cowl(L*.13,9.5*s,5.7*s,15.5*s,dk-.2,1,4.4*s,true));
      box(-L*.47+13*s,0,dk,7*s,10*s,6.4*s,mach);box(-L*.47+15*s,0,dk+10*s,5*s,4*s,5*s,mach);box(L*.02,0,dk,L*.13,3.4*s,7*s,mach);
      box(-L*.47+21*s,2.6*s,dk+4.6*s,14*s,.8*s,.8*s,red);box(-L*.47+21*s,-2.6*s,dk+4.6*s,14*s,.8*s,.8*s,red);box(L*.0,0,dk+6.6*s,13*s,.9*s,.9*s,red);box(L*.06,0,dk+3*s,1*s,4*s,1*s,red);});
    this.hood=g(Mesh.join(hood));this.pier=g(Mesh.join(pier));this.mach=g(Mesh.join(mach));this.boom=g(Mesh.join(red));this.deck=g(Mesh.join(deck));
    // buildings, all where they stand. first the neighbours: Barrier Point, white slabs stepping up to a round tower
    const B=[];let id=1;[172,137,102,66,32,-3].forEach((n,k)=>B.push(survey([-170,n-2,46,11,2,26],id++)));B.push(survey([-191,80,12,210,2,29],id++),survey([-176,-44,26,14,130,41],id++));
    {const [x,z]=at(-156,-64);B.push(reuv(Mesh.xf(Mesh.lathe([[10.8,-1],[10.8,57],[8,57.05],[8,60.5],[.1,60.6]],40),m4.trs([x,0,z])),66,61,id++));}
    id=20;for(const b of [...EAST,...SOUTH,...CANARY])B.push(survey(b,id++));
    // low roofs in between, wherever there is land and nothing taller is known
    const inside=(p,e,n)=>{let c=false;for(let i=0,j=p.length-1;i<p.length;j=i++){const a=p[i],b=p[j];if((a[1]>n)!==(b[1]>n)&&e<(b[0]-a[0])*(n-a[1])/(b[1]-a[1])+a[0])c=!c;}return c;};
    for(let k=0;k<900&&id<420;k++){const a=rnd()*TAU,d=360+rnd()*rnd()*4200,e=Math.sin(a)*d,n=Math.cos(a)*d;if((e>-150&&e<330&&n>-60&&n<340)||!LAND.some(l=>inside(l.p,e,n)&&inside(l.p,e+40,n+30)&&inside(l.p,e-40,n-30)))continue;B.push(survey([e,n,18+rnd()*46,12+rnd()*16,Math.floor(rnd()*3)*30+5,5+rnd()*8],id++));}
    this.city=g(Mesh.join(B));
    const cone={v:[],i:[]};{const [px,pz]=at(-3731,546),w=29,y=235,t=42;[[1,0],[0,1],[-1,0],[0,-1]].forEach(([a,b])=>{const o=cone.v.length/8,n=v3.norm([a*t,w,b*t]);const p=[px+a*w-b*w,y,pz+b*w+a*w],q=[px+a*w+b*w,y,pz+b*w-a*w];cone.v.push(...p,...n,0,0,...q,...n,0,0,px,y+t,pz,...n,0,0);cone.i.push(o,o+1,o+2);});}
    this.pyr=g(cone);
    const [ox,oz]=at(-2158,324);this.dome=g(Mesh.xf(Mesh.lathe([[182,-1],[168,15],[140,29],[104,41],[58,49],[.1,52]],48),m4.trs([ox,0,oz])));
    const ma=[];for(let k=0;k<12;k++){const a=k/12*TAU,c=Math.cos(a)*108+ox,s=Math.sin(a)*108+oz;ma.push(Mesh.xf(Mesh.lathe([[1.7,0],[2.6,40],[.8,82]],6),m4.trs([c,20,s],[Math.sin(a)*.30,0,-Math.cos(a)*.30])));}
    this.masts=g(Mesh.join(ma));
    // the cable car over the river
    const cab=[],py=[],st=[[-1791,-14,8],[-1686,125,62],[-1425,469,88],[-1312,618,66],[-1134,853,10]];st.slice(1,4).forEach(([e,n,h])=>{const [x,z]=at(e,n);py.push(Mesh.xf(Mesh.lathe([[4,-4],[1.4,h*.5],[3.4,h]],8),m4.trs([x,0,z])));});
    for(let k=0;k<4;k++)for(let j=0;j<8;j++){const t=(j+.5)/8,a=st[k],b=st[k+1],[x,z]=at(mix(a[0],b[0],t),mix(a[1],b[1],t));cab.push(Mesh.box(x,mix(a[2],b[2],t)-22*t*(1-t)*2,z,3,3,3));}
    this.pylon=g(Mesh.join(py));this.cabins=g(Mesh.join(cab));
    // hills along the southern horizon, from survey heights
    const hill={v:[],i:[]};RIDGE.forEach((r0,q)=>{const r=r0.filter(p=>p[0]>98&&p[0]<228).map((p,i,l)=>[p[0],p[1],p[2]*Math.min(1,Math.min(i,l.length-1-i)/3)-6*(1-Math.min(1,Math.min(i,l.length-1-i)/3))]),fine=[];for(let i=0;i<r.length-1;i++)for(let j=0;j<6;j++){const t=j/6,b=mix(r[i][0],r[i+1][0],t),d=mix(r[i][1],r[i+1][1],t),h=mix(r[i][2],r[i+1][2],t);fine.push([b,d,h+5+5*Math.abs(Math.sin(b*7.3+q*2)*Math.sin(b*3.1+q))]);}
      fine.forEach(([b,d,h],i)=>{const [x,z]=brg(b),o=hill.v.length/8,s=b*RAD*d;hill.v.push(x*d*.86,-1,z*d*.86,0,0,0,s,0,x*d,h,z*d,1,0,0,s,h);if(i)hill.i.push(o-2,o,o-1,o-1,o,o+1);});});
    this.hill=g(hill);
    const poly=[];for(let k=0;k<=24;k++){const a=-Math.PI/2+k/24*Math.PI;poly.push([Math.cos(a)*4.05,-Math.sin(a)*4.05]);}
    this.doorR=g(Mesh.prism(poly,.02,.55));this.doorL=g(Mesh.prism(poly.map(p=>[-p[0],-p[1]]),.02,.55));
    this.silo=g(Mesh.lathe([[4.02,-26],[4.02,.02],[4.5,.06]],64));
  }
  rocketDraw(pr,M,o={}){const G=this.G,R=this.R;const f=(m,id,u)=>{G.set(pr,{uM:M,uId:id,...u});G.draw(m);};
    f(R.S1,1,{tA:R.livery});f(R.S2,1,{});f(R.FA,1,{});f(R.FB,1,{});f(R.N1,0,{uCol:[.20,.17,.15],uMat:[1,.32,0,0],uEm:[o.nz*2.4||0,o.nz*.7||0,o.nz*.12||0]});}
  meshes(pr,s,mir){const G=this.G,f=(m,id,u={})=>{G.set(pr,{uM:m4.id(),uId:id,uEm:[0,0,0],...u});G.draw(m);},pt=(m,c,e=[0,0,0],me=0,ro=.7)=>f(m,0,{uCol:c,uMat:[me,ro,0,0],uEm:e});
    if(!s.far)f(this.hill,8);f(this.land,9);f(this.city,2);const bk=.5+.5*Math.sin(s.time*4.2);
    pt(this.pyr,[.45,.48,.52],[.10+.55*bk*bk,.10+.5*bk*bk,.10+.42*bk*bk],1,.35);
    pt(this.dome,[.72,.74,.78],[.30,.27,.20]);pt(this.masts,[.80,.46,.05],[.34,.17,.012]);pt(this.pylon,[.5,.5,.52],[.04,.04,.05]);pt(this.cabins,[.3,.3,.3],[.9,.75,.5]);
    f(this.hood,6);pt(this.pier,[.17,.16,.145],[0,0,0],0,.85);pt(this.mach,[.20,.14,.07],[.16,.085,.018]);pt(this.boom,[.75,.42,.03],[.55,.27,.012]);pt(this.deck,[.6,.6,.6],[2.6,2.5,1.9]);
    pt(this.wall,[.10,.10,.105],[0,0,0],0,.85);pt(this.pav,[.10,.10,.11],[.012,.008,.004],0,.6);pt(this.roof,[.07,.05,.035]);pt(this.soffit,[.20,.11,.05],[.34,.175,.06]);
    this.rocketDraw(pr,m4.trs([0,s.my,0],[0,s.spin??-.55,0]),{nz:s.fire});
    if(mir)return;
    f(this.ground,3);f(this.hedge,4);pt(this.trunk,[.03,.022,.016]);f(this.dockM,10);pt(this.lampsM,[.05,.05,.06],[0,0,0],1,.4);f(this.silo,7);
    const dx=s.door*4.6;f(this.doorR,0,{uM:m4.trs([dx,0,0]),uCol:[.10,.105,.115],uMat:[.8,.42,0,0]});f(this.doorL,0,{uM:m4.trs([-dx,0,0]),uCol:[.10,.105,.115],uMat:[.8,.42,0,0]});
  }
  draw(cam,s,q){ // s:{time,my,door,glow,fire,tl,steam,dusk,spark}
    const G=this.G,gl=G.gl,fl=.9+.1*Math.sin(s.time*61)+.08*Math.sin(s.time*37.3);
    const L=[0,s.my-3.6,0],pw=s.fire*fl;const Lc=[62*pw+(s.my<0?0:0),30*pw,10.5*pw];const gR=s.fire<.05&&s.door>0?s.glow*s.door:0;
    const com={tSky:this.sky.tex,uTime:s.time,uDusk:s.dusk??1,uL:gR?[0,-1.5,0]:L,uLc:gR?[5*gR,.35*gR,.1*gR]:Lc,uDoor:s.door,uGlow:s.glow};
    const sky=(c)=>{gl.disable(gl.DEPTH_TEST);G.blend(null);G.use(this.ps,{...com,uRt:c.rt,uUp:c.up,uFw:c.f});G.quad();gl.enable(gl.DEPTH_TEST);};
    const flame=(vp,cp)=>{if(s.fire<=0)return;gl.depthMask(false);G.blend('add');G.use(this.pp,{uVP:vp,uA:[0,s.my-1.1,0],uDir:[0,-1,0],uCam:cp,uSz:s.far?[6.5,46+6*Math.sin(s.time*17)]:[3.0,(s.my<3?8:20+4*Math.sin(s.time*17))],uTime:s.time,uI:s.fire*fl,uVac:0,uTint:[1,.6,.3]});G.sprites(1);G.blend(null);gl.depthMask(true);};
    // mirrored view for the river
    const mc={...cam};const refl=m4.id();refl[5]=-1;refl[13]=-8;mc.vp=m4.mul(cam.vp,refl);const mp=[cam.pos[0],-8-cam.pos[1],cam.pos[2]];
    G.bind(G.aux);sky({rt:[cam.rt[0],-cam.rt[1],cam.rt[2]],up:[cam.up[0],-cam.up[1],cam.up[2]],f:[cam.f[0],-cam.f[1],cam.f[2]]});
    gl.clear(gl.DEPTH_BUFFER_BIT);gl.disable(gl.CULL_FACE);
    G.use(this.p,{...com,uVP:mc.vp,uCam:mp,uClip:-3.98});this.meshes(this.p,s,true);flame(mc.vp,mp);
    // main view
    G.bind(G.scene,true);sky(cam);gl.clear(gl.DEPTH_BUFFER_BIT);
    G.use(this.p,{...com,uVP:cam.vp,uCam:cam.pos,uClip:-99,uRes:[G.W,G.H],tR:G.aux.tex});this.meshes(this.p,s,false);
    G.set(this.p,{uM:m4.id(),uId:5});G.draw(this.river);flame(cam.vp,cam.pos);
    if(s.spark>0){gl.depthMask(false);G.blend('add');G.use(this.pk,{uVP:cam.vp,uT:s.spark,uGrav:9,uSize:.05,uSpd:42,uAsp:G.aspect,uLife:1.5,uSpread:2.6,uFloor:.0,uO:[0,.6,0],uC:[1,.72,.34]});G.sprites(q.sparks);gl.depthMask(true);G.blend(null);}
    G.resolve(G.scene);gl.disable(gl.DEPTH_TEST);
    if(s.tl>0||s.steam>0){G.bind(G.vol);G.use(this.pv,{...com,uL:s.fire>.05?[0,Math.max(s.my-6,1.5),0]:[0,-1,0],uPos:cam.pos,uRt:cam.rt,uUp:cam.up,uFw:cam.f,tN:this.noise,tS:G.scene.tex,uTL:s.tl,uMy:s.my,uSteam:s.steam,uJ:(q.frame||0)*.61803%1,uSteps:q.steps});G.quad();
      G.bind(G.scene);G.blend('vol');G.use(this.pc,{t:G.vol.tex,px:[1/G.vol.w,1/G.vol.h]});G.quad();G.blend(null);}
  }
}

return {at,MVS,DUSK,PVS,PFS,SVS,SFS,VCOMP,Pad};
})();
/* ===== rocket ===== */
const $rocket=(()=>{
/* ============================================================
   THE BIRD — missile, livery, cutlery payload
   ============================================================ */
const {Mesh,m4,v3,TAU,mix,ss}=$gfx;
const RH=22;                                   // full height, metres
const vY=m=>{for(let k=0;k<m.v.length;k+=8)m.v[k+7]=m.v[k+1]/RH;return m;};
function buildRocket(G){
  const s1=[Mesh.lathe([[.9,0],[1.1,.35],[1.1,13.6],[1.02,14]],56)];
  for(let k=0;k<4;k++){const f={v:[],i:[]},a=k*TAU/4+TAU/8,c=Math.cos(a),s=Math.sin(a),P=[[1.05,.1],[2.35,-.7],[2.35,.9],[1.05,3.9]];
    for(const sd of [-1,1]){const N=[-s*sd,0,c*sd],o=f.v.length/8;P.forEach(p=>f.v.push(c*p[0]-s*.05*sd,p[1],s*p[0]+c*.05*sd,...N,.03,.02));f.i.push(o,o+1,o+2,o,o+2,o+3);}
    s1.push(f);}
  const noz=(r,y,h)=>Mesh.lathe([[r*.45,y],[r*.62,y-h*.35],[r*.86,y-h*.75],[r,y-h]].reverse(),40);
  const S1=vY(Mesh.join(...s1)),N1=noz(.82,.05,1.25);
  const S2=vY(Mesh.lathe([[1.02,14],[.92,14.5],[.92,17.4]],56)),N2=noz(.6,14.1,1.1);
  const nose=[[.92,17.4],[.92,18.2]];for(let k=1;k<=16;k++){const t=k/16;nose.push([.92*Math.sqrt(Math.max(0,1-Math.pow(t,1.75)))+.001,18.2+3.8*t]);}
  const FA=vY(Mesh.lathe(nose,28,0,TAU/2)),FB=vY(Mesh.lathe(nose,28,TAU/2,TAU));
  const g=m=>G.mesh(m);
  return {S1:g(S1),N1:g(N1),S2:g(S2),N2:g(N2),FA:g(FA),FB:g(FB),livery:livery(G),...cutlery(G)};
}
/* a sweep with an elliptic section: path(t)→[x,y,z], size(t)→[halfWidth, halfThickness] */
function loft(path,size,nt=40,na=16,x0=0){const m={v:[],i:[]},P=t=>path(Math.max(0,Math.min(1,t)));
  for(let j=0;j<=nt;j++){const t=j/nt,p=P(t),T=v3.norm(v3.sub(P(t+.01),P(t-.01))),X=[1,0,0],N=v3.norm(v3.cross(X,T)),[w,h]=size(t);
    for(let i=0;i<=na;i++){const a=i/na*TAU,c=Math.cos(a),s=Math.sin(a);
      const q=v3.add(p,v3.add(v3.mul(X,c*w),v3.mul(N,s*h))),n=v3.norm(v3.add(v3.mul(X,c/Math.max(w,1e-3)),v3.mul(N,s/Math.max(h,1e-3))));
      m.v.push(...q,...n,i/na,t);}}
  for(let j=0;j<nt;j++)for(let i=0;i<na;i++){const a=j*(na+1)+i,b=a+na+1;m.i.push(a,b,a+1,a+1,b,b+1);}
  return m;}
function cutlery(G){ // about 3.4 m long, tip at +y, front facing +z
  const bend=y=>.16*Math.sin((y+1.7)*.95)-.05;                 // gentle S-curve in profile
  const handle=(y1)=>loft(t=>{const y=mix(-1.7,y1,t);return [0,y,bend(y)];},t=>[mix(.17,.055,ss(0,.62,t))+.05*ss(.86,1,t),mix(.045,.05,ss(0,.6,t))],36,14);
  const fork=[handle(.62),loft(t=>{const y=mix(.5,.98,t);return [0,y,bend(y)+.02];},t=>[mix(.07,.27,ss(0,.75,t)),.045],14,18)];
  for(let k=0;k<4;k++){const x=(k-1.5)*.147;fork.push(loft(t=>{const y=mix(.92,1.75,t);return [x*(1+.04*t),y,bend(y)+.02+.05*t*t];},t=>[mix(.052,.02,ss(.55,1,t)),mix(.042,.018,ss(.3,1,t))],14,10));}
  const knife=[handle(.2),loft(t=>{const y=mix(.1,1.75,t);return [-.02*t,y,bend(.2)];},t=>[mix(.075,.15,ss(0,.35,t))*(1-ss(.72,1.0,t)*.93),.022],30,14)];
  const bowl=Mesh.grid(28,20,(u,v)=>{const a=u*TAU,r=v,y=1.18+Math.sin(a)*.56*r,x=Math.cos(a)*.34*r*(1-.18*Math.sin(a));return [x,y,.12+.22*(r*r-1)+.0*r];});
  const bowl2=Mesh.grid(28,20,(u,v)=>{const a=-u*TAU,r=v,y=1.18+Math.sin(a)*.575*r,x=Math.cos(a)*.352*r*(1-.18*Math.sin(a));return [x,y,.115+.255*(r*r-1)-.02*(1-r)];});
  const spoon=[handle(.66),bowl,bowl2];
  return {fork:G.mesh(Mesh.join(fork)),knife:G.mesh(Mesh.join(knife)),spoon:G.mesh(Mesh.join(spoon))};
}
function livery(G){
  const c=document.createElement('canvas');c.width=1024;c.height=2048;const x=c.getContext('2d'),Y=m=>2048-m/RH*2048;
  x.fillStyle='#e9e6dc';x.fillRect(0,0,1024,2048);
  const band=(a,b,col)=>{x.fillStyle=col;x.fillRect(0,Y(b),1024,Y(a)-Y(b));};
  band(0,.9,'#23262b');band(.9,1.05,'#c9962c');
  x.fillStyle='#15171b';for(let k=0;k<4;k++){x.fillRect(k*256,Y(4.6),128,Y(2.6)-Y(4.6));x.fillRect(k*256+128,Y(2.6),128,Y(1.05)-Y(2.6));}
  band(12.9,13.15,'#c9962c');band(13.15,14,'#15171b');band(14,14.5,'#2a2d33');
  x.fillStyle='#15171b';for(let k=0;k<4;k++)x.fillRect(k*256+64,Y(17.4),128,Y(16.6)-Y(17.4));
  band(17.35,17.45,'#c9962c');band(18.6,22,'#a81d14');band(18.45,18.62,'#f3f0e6');
  // lettering, repeated on two faces
  for(const cx of [256,768]){
    x.save();x.translate(cx,Y(8.6));x.rotate(-Math.PI/2);x.textAlign='center';x.textBaseline='middle';
    x.fillStyle='#a81d14';x.font='900 128px "Avenir Next Condensed","HelveticaNeue-CondensedBlack","Arial Narrow",Impact,sans-serif';
    const T='BON APPÉTIT';let w=0;const sp=12;for(const ch of T)w+=x.measureText(ch).width+sp;let q=-w/2;for(const ch of T){const k=x.measureText(ch).width;x.fillText(ch,q+k/2,0);q+=k+sp;}
    x.restore();
    // trefoil whose blades are a fork, a knife and a spoon
    x.save();x.translate(cx,Y(15.5));x.scale(1,1.02);x.fillStyle='#e2a81f';x.beginPath();x.arc(0,0,74,0,TAU);x.fill();x.fillStyle='#15171b';
    for(let k=0;k<3;k++){x.save();x.rotate(k*TAU/3);x.beginPath();x.moveTo(0,0);x.arc(0,0,62,-Math.PI/2-.5,-Math.PI/2+.5);x.closePath();x.fill();x.restore();}
    x.fillStyle='#e2a81f';x.beginPath();x.arc(0,0,18,0,TAU);x.fill();x.fillStyle='#15171b';x.beginPath();x.arc(0,0,11,0,TAU);x.fill();x.restore();
  }
  x.fillStyle='rgba(30,32,36,.8)';x.font='700 26px Menlo,monospace';x.textAlign='center';
  for(const cx of [256,768]){x.fillText('PNS-07',cx,Y(5.0));x.fillText('THIS END TOWARD DINNER ▲',cx,Y(12.45));}
  // panel seams, rivets, soot
  x.strokeStyle='rgba(20,22,26,.30)';x.lineWidth=2;for(const y of [1.05,2.6,4.6,6.4,11.9,12.9,14.5,16.6,17.4,18.6]){x.beginPath();x.moveTo(0,Y(y));x.lineTo(1024,Y(y));x.stroke();}
  for(let k=0;k<8;k++){x.beginPath();x.moveTo(k*128,Y(1));x.lineTo(k*128,Y(12.9));x.stroke();}
  x.fillStyle='rgba(20,22,26,.35)';for(const y of [1.2,4.75,6.55,11.75,14.65,17.2])for(let k=0;k<64;k++){x.fillRect(k*16+6,Y(y),3,3);}
  const g=x.createLinearGradient(0,Y(0),0,Y(6));g.addColorStop(0,'rgba(18,14,10,.55)');g.addColorStop(1,'rgba(18,14,10,0)');x.fillStyle=g;x.fillRect(0,Y(6),1024,Y(0)-Y(6));
  for(let k=0;k<420;k++){x.fillStyle=`rgba(60,48,34,${Math.random()*.06})`;const h=60+Math.random()*300;x.fillRect(Math.random()*1024,Math.random()*2048,1+Math.random()*5,h);}
  const gl=G.gl;return G.tex2D(c,0,0,{mip:true,aniso:8,wrapS:gl.REPEAT,flip:true});
}

return {RH,buildRocket};
})();
/* ===== space ===== */
const $space=(()=>{
/* ============================================================
   SPACE — the bird in orbit, the trajectory, the plunge
   ============================================================ */
const {HEAD,FSQ,Mesh,m4,v3,geo,TAU,mix,ss,clamp,RAD}=$gfx;
const {MVS}=$pad;
const FS=HEAD+`in vec3 vP,vN,vO;in vec2 vT;out vec4 o;uniform vec3 uCam,uCol,uSun,uSunC,uEar,uEarC,uEm,uL,uLc,uK,uKC;uniform vec4 uMat;uniform int uId;uniform sampler2D tA;uniform float uHeat;uniform vec3 uTip;
vec3 env(vec3 d,float r){float e=dot(d,uEar),b=.05+r*.8;vec3 c=uEarC*smoothstep(-b,b,e-.12);c+=vec3(.25,.50,1.)*uEarC.b*exp(-pow((e-.10)/(.06+r*.4),2.))*.7;float s=max(dot(d,uSun),0.);c+=uSunC*vec3(.55,.25,.10)*exp(-pow((e-.08)/(.10+r*.5),2.))*pow(s,3.);{float k=max(dot(d,uK),0.);c+=uKC*(pow(k,3.)*.45+pow(k,mix(60.,8.,sqrt(r)))*1.5);}c+=uSunC*(pow(s,mix(900.,8.,sqrt(r)))*mix(16.,.5,sqrt(r)));return c+vec3(.004,.005,.008);}
void main(){vec3 n=normalize(vN),v=normalize(uCam-vP);if(!gl_FrontFacing)n=-n;vec3 al=uCol;if(uId==1)al=pow(texture(tA,vT).rgb,vec3(2.2));float me=uMat.x,ro=uMat.y;
  vec3 f0=mix(vec3(.04),al,me);float fr=pow(1.-max(dot(n,v),0.),5.);vec3 l=uL-vP;float d2=dot(l,l);l/=sqrt(d2);
  vec3 c=al*(1.-me)*(uKC*max(dot(n,uK)*.7+.3,0.)+uSunC*max(dot(n,uSun),0.)+uEarC*(.5+.5*dot(n,uEar))*.8+uLc/(1.+d2/30.)*max(dot(n,l)*.8+.2,0.))+env(reflect(-v,n),ro)*(f0+(max(vec3(1.-ro),f0)-f0)*fr)+uEm;
  c+=f0*uLc/(1.+d2/30.)*pow(max(dot(n,normalize(l+v)),0.),mix(80.,8.,ro))*1.2;
  if(uHeat>0.){float h=exp(-length(vP-uTip)*mix(1.9,.80,uHeat))*uHeat;c+=vec3(1.,.13,.012)*h*2.2+vec3(1.,.42,.08)*h*h*4.+vec3(1.,.80,.5)*h*h*h*h*9.;c+=vec3(1.,.22,.04)*fr*uHeat*1.1;}
  o=vec4(max(c,0.),length(uCam-vP));}`;
const {PVS,PFS,SVS,SFS}=$pad;
/* re-entry fire: bow shock at the tip, filaments streaming back */
const RFS=HEAD+`in vec2 vT;out vec4 o;uniform float uTime,uI,uSeed;
void main(){float y=clamp(vT.y,1e-3,.999),x=vT.x;float w=.10+.62*pow(y,.52);float r=abs(x)/w;
  float n=vn(vec2(x/w*3.2+uSeed,y*4.-uTime*15.)),m=vn(vec2(x/w*8.+uSeed*2.,y*9.-uTime*27.));float f=.35+.9*n*n+.5*m*m;
  float body=exp(-r*r*2.6)*pow(1.-y,2.3)*f;float shell=exp(-pow((r-.92-.18*(n-.5))/.24,2.))*pow(1.-y,3.2)*(.4+.8*m);float cap=exp(-r*r*5.)*exp(-y*y*900.);
  float I=(body*1.15+shell*.55+cap*.9)*uI;vec3 c=vec3(1.,.115,.018)*I*1.5+vec3(1.,.40,.07)*I*I*2.3+vec3(1.,.85,.6)*I*I*I*I*4.;
  c+=vec3(.42,.16,.95)*exp(-r*r*.8)*pow(1.-y,1.2)*y*uI*.32;c*=smoothstep(1.,.7,abs(x))*smoothstep(0.,.012,y);o=vec4(c,1.);}`;
/* missile frame: y along the flight, z turned toward the viewer, origin at the pivot height */
const frameM=(dir,to,piv,roll=0)=>{const y=v3.norm(dir);let z=v3.norm(v3.mad(to,y,-v3.dot(to,y))),x=v3.cross(y,z);if(roll){const c=Math.cos(roll),s=Math.sin(roll);[x,z]=[v3.add(v3.mul(x,c),v3.mul(z,s)),v3.sub(v3.mul(z,c),v3.mul(x,s))];}return m4.mul(m4.basis([0,0,0],x,y,z),m4.trs([0,-piv,0]));};
/* ribbon following the ballistic arc */
const TVS=`#version 300 es
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec2 aT;uniform mat4 uVP;uniform vec3 uCam;uniform float uW,uAsp;out vec3 vP;out vec2 vT;
void main(){vec4 a=uVP*vec4(aP,1.),b=uVP*vec4(aP+aN*.01,1.);vec2 d=(b.xy/b.w-a.xy/a.w)*vec2(uAsp,1.);float L=length(d);d=L>1e-7?d/L:vec2(1.,0.);vP=aP;vT=aT;a.xy+=vec2(-d.y/uAsp,d.x)*aT.y*uW*a.w;gl_Position=a;}`;
const TFS=HEAD+`in vec3 vP;in vec2 vT;out vec4 o;uniform vec3 uCam,uC;uniform float uHead,uTail,uTime,uDash;
void main(){float t=vT.x;if(t>uHead)discard;vec3 d=vP-uCam;float L=length(d);d/=L;float b=dot(uCam,d),c=dot(uCam,uCam)-1.;float h=b*b-c;if(h>0.){float s=-b-sqrt(h);if(s>0.&&s<L-.003)discard;}
  float k=(uHead-t)/uTail;float x=abs(vT.y);float a=exp(-x*x*9.);float f=exp(-k*2.2);vec3 col=mix(uC,vec3(1.,.95,.85),exp(-k*14.))*(a*f*3.+exp(-x*x*60.)*f*6.);
  col*=mix(1.,.35+.65*step(.5,fract(t*90.-uTime*2.)),uDash);o=vec4(col,1.);}`;
const DVS=`#version 300 es
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;uniform mat4 uVP;uniform vec3 uCam;uniform float uPx,uTime;out vec3 vC;
void main(){float vis=step(1.,dot(aP,uCam));vC=aN;gl_Position=vis>0.?uVP*vec4(aP*1.004,1.):vec4(2.,2.,2.,1.);gl_PointSize=uPx;}`;
const DFS=HEAD+`in vec3 vC;out vec4 o;uniform float uA;void main(){float r=length(gl_PointCoord-.5)*2.;o=vec4(vC*(exp(-r*r*5.)*.55+smoothstep(.42,.30,r)*1.5)*uA*smoothstep(1.,.8,r),1.);}`;
function arc(A,B,h){const a=geo(...A),b=geo(...B),o=Math.acos(clamp(v3.dot(a,b),-1,1));const H=h??mix(.10,.62,ss(.05,2.2,o));
  // nearly antipodal or identical points still need a definite plane
  let bb=b;if(o<.02)bb=v3.norm(v3.add(b,[.02,.02,.01]));if(o>3.1)bb=v3.norm(v3.add(b,[.05,.05,.02]));
  return t=>v3.mul(v3.slerp(a,bb,t),1+H*Math.pow(Math.sin(Math.PI*Math.min(1,Math.max(0,t))),.85));}
class Space{
  constructor(G,rocket){this.G=G;this.R=rocket;this.p=G.prog(MVS,FS);this.pp=G.prog(PVS,PFS);this.pk=G.prog(SVS,SFS);this.pt=G.prog(TVS,TFS);this.pd=G.prog(DVS,DFS);this.pr=G.prog(PVS,RFS);}
  setArc(fn){const v=[],i=[],N=360;for(let k=0;k<=N;k++){const t=k/N,p=fn(t),q=fn(t+.004),n=v3.norm(v3.sub(q,p));for(const s of [-1,1])v.push(...p,...n,t,s);if(k<N){const a=k*2;i.push(a,a+1,a+2,a+2,a+1,a+3);}}this.arc=fn;this.trail=this.G.mesh({v,i});}
  setDots(list){const v=[],i=[];list.forEach((c,k)=>{v.push(...geo(c.lat,c.lon),...(c.col||[1,.62,.2]),0,0);i.push(k);});this.dots=this.G.mesh({v,i});}
  drawDots(cam,o){const G=this.G,gl=G.gl;if(!this.dots)return;gl.disable(gl.DEPTH_TEST);G.blend('add');G.use(this.pd,{uVP:cam.vp,uCam:cam.pos,uPx:o.px,uA:o.a??1,uTime:o.time||0});gl.bindVertexArray(this.dots.vao);gl.drawElements(gl.POINTS,this.dots.n,gl.UNSIGNED_INT,0);G.blend(null);}
  drawTrail(cam,o){const G=this.G,gl=G.gl;gl.disable(gl.DEPTH_TEST);G.blend('add');G.use(this.pt,{uVP:cam.vp,uCam:cam.pos,uW:o.w,uAsp:G.aspect,uHead:o.head,uTail:o.tail??.9,uC:o.c||[1,.42,.12],uTime:o.time,uDash:0});G.draw(this.trail);G.blend(null);}
  /* local-space bird: M = frame of the missile (y along the axis) */
  bird(cam,s){const G=this.G,gl=G.gl,R=this.R,pr=this.p,ax=[s.M[4],s.M[5],s.M[6]],P=(y,x=0,z=0)=>m4.pt(s.M,[x,y,z]);const fl=.92+.1*Math.sin(s.time*53);
    G.over();G.use(pr,{uVP:cam.vp,uCam:cam.pos,uSun:s.sun,uSunC:s.sunC||[3.4,2.9,2.4],uEar:s.ear,uEarC:s.earC||[.05,.07,.13],uL:P(s.sep>0?13:-2),uLc:v3.mul([10,5.2,2.2],s.burn*fl),tA:R.livery,uHeat:0,uTip:[0,0,0],uK:s.k||[0,1,0],uKC:s.kc||[0,0,0]});
    const f=(m,M,u)=>{G.set(pr,{uM:M,uEm:[0,0,0],uId:0,...u});G.draw(m);},liv={uId:1,uMat:[0,.30,0,0]},noz=e=>({uCol:[.22,.19,.17],uMat:[1,.3,0,0],uEm:[e*2.6,e*.75,e*.14]});
    const loc=(p,r,k=1)=>m4.mul(s.M,m4.trs(p,r,k));
    if(s.sep<1){const d=s.sep;const m=loc([d*1.2,-26*d*d-5*d,0],[d*.35,d*.3,d*.9]);if(d<.98){f(R.S1,m,liv);f(R.N1,m,noz(d>0?.35*(1-d):s.burn));}}
    f(R.S2,s.M,liv);f(R.N2,s.M,noz(s.sep>.1?s.burn:0));
    const o=s.open;/* halves part to the left and right of the frame, hinged low */
    const half=k=>m4.mul(s.M,m4.mul(m4.mul(m4.trs([k*(.9+4.4*o*o),17.4+2.6*o*o,-1.2*o*o],[0,0,-k*(o*.5+o*o*.8)]),m4.trs([-k*.9,-17.4,0])),m4.trs([0,0,0],[0,-Math.PI/2,0])));
    if(o<1){f(R.FA,half(-1),liv);f(R.FB,half(1),liv);}
    if(o>0){const sp=s.spread||0;const gold={uCol:[1,.72,.30],uMat:[1,.13,0,0]},sil={uCol:[.93,.93,.95],uMat:[1,.10,0,0]};
      f(R.fork,loc([0,19.4+sp*3.2,0],[0,sp*.9,0]),gold);f(R.knife,loc([.34+sp*2.1,19.3+sp*1.2,.05],[0,.5+sp*1.4,-sp*.16]),sil);f(R.spoon,loc([-.36-sp*2.1,19.3+sp*1.2,.05],[0,-.4-sp*1.2,sp*.16]),sil);}
    if(s.burn>0){gl.depthMask(false);G.blend('add');const y=s.sep>0?13:-1.2;G.use(this.pp,{uVP:cam.vp,uA:P(y),uDir:v3.mul(ax,-1),uCam:cam.pos,uSz:[s.sep>0?6.5:9,s.sep>0?34:46],uTime:s.time,uI:s.burn*fl,uVac:1,uTint:s.sep>0?[.45,.62,1.25]:[1.1,.62,.40]});G.sprites(1);
      if(s.spark>0){G.use(this.pk,{uVP:cam.vp,uT:s.spark,uGrav:0,uSize:.05,uSpd:26,uAsp:G.aspect,uLife:1.1,uSpread:.25,uFloor:-1e5,uO:P(13.8),uC:[1,.75,.45]});G.sprites(160);}
      gl.depthMask(true);G.blend(null);}
    G.done();}
  /* the cutlery coming home */
  plunge(cam,s){const G=this.G,gl=G.gl,R=this.R,pr=this.p,ax=[s.M[4],s.M[5],s.M[6]];G.over();const tip=m4.pt(s.M,[0,1.8,0]);
    G.use(pr,{uVP:cam.vp,uCam:cam.pos,uSun:s.sun,uSunC:[3.2,2.7,2.1],uEar:s.ear,uEarC:s.earC||[.09,.115,.17],uL:tip,uLc:v3.mul([14,5,1.6],s.heat),uHeat:s.heat,uTip:tip,uK:s.k||[0,1,0],uKC:s.kc||[0,0,0]});
    const f=(m,M,u)=>{G.set(pr,{uM:M,uEm:[0,0,0],uId:0,...u});G.draw(m);};const gold={uCol:[1,.72,.30],uMat:[1,.15,0,0]},sil={uCol:[.93,.93,.95],uMat:[1,.12,0,0]};
    const q=s.spin;f(R.fork,m4.mul(s.M,m4.trs([0,0,0],[0,q,0])),gold);
    const kM=m4.mul(s.M,m4.trs([1.35,-1.5,-.5],[0,q*1.3+.3,.05])),sM=m4.mul(s.M,m4.trs([-1.4,-1.9,-.4],[0,-q*1.1-.2,-.05]));f(R.knife,kM,{...sil,uTip:m4.pt(kM,[0,1.7,0])});f(R.spoon,sM,{...sil,uTip:m4.pt(sM,[0,1.7,0])});
    if(s.heat>0){gl.depthMask(false);G.blend('add');for(const [M,k,y] of [[s.M,1,1.95],[kM,.55,1.85],[sM,.65,1.85]]){G.use(this.pr,{uVP:cam.vp,uA:m4.pt(M,[0,y,0]),uDir:v3.mul(ax,-1),uCam:cam.pos,uSz:[1.7*k+.3,17*k],uTime:s.time+k*3,uSeed:k*17,uI:s.heat*(.55+.45*k)});G.sprites(1);}
      G.use(this.pk,{uVP:cam.vp,uT:.2+(s.time%1.4),uGrav:0,uSize:.02,uSpd:12,uAsp:G.aspect,uLife:1.2,uSpread:1.2,uFloor:-1e5,uO:tip,uC:[1,.8,.5]});G.sprites(90);gl.depthMask(true);G.blend(null);}
    G.done();}
}

return {frameM,arc,Space};
})();
/* ===== impact ===== */
const $impact=(()=>{
/* ============================================================
   IMPACT — ray-marched mushroom cloud over an open plain
   ============================================================ */
const {HEAD,FSQ}=$gfx;
const {VCOMP}=$pad;
const ENV=`uniform float uT,uTime;uniform vec3 uSun,uTone;
vec3 skyI(vec3 d){float y=max(d.y,0.);float m=max(dot(d,uSun),0.);vec3 z=vec3(.016,.034,.088),h=mix(vec3(.115,.095,.135),vec3(.80,.30,.12),pow(m,2.4));
  vec3 c=mix(h,z,1.-exp(-y*4.6));c+=vec3(1.5,.62,.22)*pow(m,14.)*.75+vec3(3.,1.9,1.)*pow(m,260.)*3.;return c;}
vec3 bb(float h){return vec3(1.,.20,.035)*smoothstep(.02,.30,h)*1.5*h+vec3(1.,.50,.12)*smoothstep(.25,.62,h)*3.6*h+vec3(1.,.86,.62)*smoothstep(.6,1.05,h)*13.*h;}
float glow(){return 34.*exp(-uT*1.15)+5.*exp(-uT*.30);}`;
const FBG=HEAD+ENV+`in vec2 vUv;out vec4 o;uniform vec3 uPos,uRt,uUp,uFw;
void main(){vec2 q=vUv*2.-1.;vec3 d=normalize(uFw+uRt*q.x+uUp*q.y);vec3 c=skyI(d);float dist=1e4;float az=atan(d.x,-d.z);
  if(d.y>0.){float n=fbm(d.xz/(d.y+.12)*vec2(.8,2.));c=mix(c,mix(vec3(.050,.048,.078),vec3(1.05,.42,.20),pow(max(dot(d,uSun),0.),3.5)),smoothstep(.5,.85,n)*.55*smoothstep(.02,.16,d.y));
    float G=glow();c+=vec3(1.,.48,.18)*G*.012*exp(-d.y*3.);}
  for(int k=0;k<3;k++){float f=float(k);float r=.020+.034*(2.-f)*.5+.050*fbm(vec2(az*(3.+f*2.2)+f*9.,f*3.))-.030;
    if(d.y<r&&d.y>-.01){c=mix(vec3(.030,.030,.045),skyI(normalize(vec3(d.x,.012,d.z))),.72-f*.26)+vec3(1.,.42,.14)*glow()*.005*(f+1.);}}
  if(d.y<0.){dist=-uPos.y/d.y;vec3 p=uPos+d*dist;float r=length(p.xz);
    float a=fbm(p.xz*1.7),b=fbm(p.xz*7.),e=vn(p.xz*34.);float nr=smoothstep(3.,.2,dist);float g1=vn(p.xz*90.),g2=vn(p.xz*vec2(420.,260.));vec3 al=mix(vec3(.050,.046,.030),vec3(.130,.096,.056),a)*(.6+.55*b)*(.85+.3*e)*uTone;al*=mix(1.,(.55+.5*g1+.45*g2),nr);
    float fi=smoothstep(.47,.5,fbm(p.xz*.8+20.));al=mix(al,al*vec3(.55,.80,.50),fi*.7);
    vec3 n=normalize(vec3(vn(p.xz*9.)-.5,2.4,vn(p.xz*9.+7.)-.5));vec3 l=vec3(0.,.9+uT*.35,0.)-p;float d2=dot(l,l);l/=sqrt(d2);
    float sh=exp(-uT*.0);float scorch=exp(-r*r*.55)*smoothstep(0.,.4,uT);al*=1.-.85*scorch;
    c=al*(vec3(1.3,.58,.28)*max(dot(n,uSun),0.)*1.2+vec3(.10,.12,.20))+al*vec3(1.,.55,.24)*glow()*max(dot(n,l)*.8+.2,0.)*3.2/(.25+d2*.45);
    c+=vec3(1.,.28,.05)*scorch*2.2*exp(-uT*.42)*smoothstep(.55,.75,b);
    float Rs=pow(max(uT,0.),.86)*3.3;float w=.10+.10*uT;float s=(r-Rs)/w;float front=exp(-s*s)*exp(-uT*.42);float tail=smoothstep(Rs,Rs-1.6-uT,r)*step(r,Rs);
    c+=front*(vec3(1.,.80,.58)*(.35+.9*b))*1.5;c=mix(c,c*.72+vec3(.10,.075,.05),(1.-tail)*step(r,Rs)*.5*exp(-uT*.3));
    float fog=1.-exp(-dist*.020);c=mix(c,skyI(normalize(vec3(d.x,.012,d.z))),fog);}
  o=vec4(c,dist);}`;
const FV=HEAD+ENV+`in vec2 vUv;out vec4 o;uniform vec3 uPos,uRt,uUp,uFw,uFlagA,uFlagB;uniform sampler3D tN;uniform float uTint,uJ;uniform int uSteps;
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}
float RISE,MR,MA,RB,HB,ST;
void setup(){float t=uT;RISE=.30+3.05*(1.-exp(-t*.44));MR=.10+1.02*(1.-exp(-t*.48));MA=.42+.72*(1.-exp(-t*.75));RB=.5+2.9*(1.-exp(-t*.36));HB=.22+.62*(1.-exp(-t*.45));ST=smoothstep(.25,1.3,t);}
float dens(vec3 p,out float heat){
  float t=uT,r=length(p.xz);vec2 dir=p.xz/max(r,1e-4);
  vec2 q=vec2(r-MR,p.y-RISE);float l=length(q*vec2(1.,1.2));
  // rolling vortex: carry the noise around the ring so the cap folds into itself
  float ang=(t*.42+2.1*(1.-exp(-t*.8)))*smoothstep(1.9,.9,l/MA);vec2 qr=rot(ang)*q;
  vec3 pc=vec3(dir.x*(MR+qr.x),qr.y,dir.y*(MR+qr.x))+vec3(0.,.3*t*0.,0.);
  float cap=1.-l/MA;vec2 dm=vec2(r/(MR+MA*.62),(p.y-RISE-.10*MA)/(MA*1.02));cap=max(cap,1.-length(dm));
  float sr=.40+.022*t+.55*exp(-p.y*1.7)+.34*smoothstep(RISE-1.5,RISE-.1,p.y);float stem=(1.-r/sr)*smoothstep(RISE+.1,RISE-.35,p.y)*ST*1.25;
  vec3 ps=vec3(p.x,p.y*.8-t*.72,p.z);ps.xz=rot(p.y*.7-t*.22)*ps.xz;
  float bx=(r-RB*.72)/(RB*.46+.14),by=(p.y-HB*.40)/HB;float base=(1.-sqrt(bx*bx+by*by))*smoothstep(.1,.8,t)*.95;
  float D=cap;vec3 pn=pc*1.0;float isCap=1.;if(stem>D){D=stem;pn=ps;isCap=0.;}if(base>D){D=base;pn=vec3(p.x,p.y*1.15-t*.05,p.z)-vec3(dir.x,0.,dir.y)*(t*.16+RB*.55);isCap=0.;}
  // condensation dome racing outward
  float rw=length(p-vec3(0.,.5,0.)),Rw=.7+2.7*max(t-.28,0.);float sh=(1.-abs(rw-Rw)/.13)*smoothstep(.28,.5,t)*smoothstep(1.75,.95,t)*smoothstep(.10,.5,p.y);
  heat=0.;if(D<=0.&&sh<=0.)return 0.;
  float d=0.;
  if(D>0.){vec4 a=texture(tN,pn*.27+.13),b=texture(tN,pn*.62+a.x*.16),c=textureLod(tN,pn*1.55+b.x*.12,0.);float f=a.g*.50+b.g*.32+c.g*.18;f=clamp((f-.42)/.30,0.,1.);
    float e=min(D,.95)*1.28-(1.-f)*mix(mix(1.02,.74,isCap),.34,exp(-t*1.4));d=clamp(e*7.,0.,1.);
    float deep=clamp(D*1.5,0.,1.);float cool=exp(-t*mix(.50,.235,isCap));float crack=smoothstep(.62,.12,f);heat=cool*(.06+1.15*crack*smoothstep(.08,.5,D)+.30*deep*(.25+crack))*mix(.85,1.08,isCap)*(1.+.35*smoothstep(.1,-.6,(p.y-RISE)/MA)*isCap)+exp(-t*2.1)*1.0;heat*=mix(1.,.0,step(.5,base/max(D,1e-3))*smoothstep(.5,1.2,t));}
  if(sh>0.)d=max(d,sh*.30*(.5+.9*textureLod(tN,p*.5,1.).r));
  return d;}
void main(){setup();vec2 u=vUv*2.-1.;vec3 rd=normalize(uFw+uRt*u.x+uUp*u.y),ro=uPos;o=vec4(0.,0.,0.,1.);
  float top=max(RISE+MA*1.25,uT<1.9?.9+2.7*max(uT-.1,0.):0.),t0=0.,t1=60.;float a=(0.-ro.y)/rd.y,b=(top-ro.y)/rd.y;t0=max(t0,min(a,b));t1=min(t1,max(a,b));
  float Rb=max(max(MR+MA*1.25,RB*1.2+.2),uT<1.9?.95+2.7*max(uT-.1,0.):0.);float A=dot(rd.xz,rd.xz),B=dot(ro.xz,rd.xz),C=dot(ro.xz,ro.xz)-Rb*Rb,h=B*B-A*C;if(h<0.||t1<=t0)return;h=sqrt(h);t0=max(t0,(-B-h)/A);t1=min(t1,(-B+h)/A);if(t1<=t0)return;
  float ds=(t1-t0)/float(uSteps);ds=clamp(ds,.045,.115);float tr=1.;vec3 S=vec3(0.);float t=t0+ds*fract(ign(gl_FragCoord.xy)+uJ);float was=0.;
  float G=glow();vec3 lc=vec3(0.,RISE,0.);float dum;
  for(int i=0;i<uSteps*3;i++){if(t>t1||tr<.015)break;vec3 p=ro+rd*t;float H,d=dens(p,H);
    if(d>.01&&was<.5){float a=t-ds*1.25,b=t;for(int k=0;k<3;k++){float m=(a+b)*.5;if(dens(ro+rd*m,H)>.01)b=m;else a=m;}t=max(b,t0)+ds*.08;p=ro+rd*t;d=max(dens(p,H),.02);was=1.;}
    if(d>.01){float s1=dens(p+uSun*.13,dum),s2=dens(p+uSun*.38,dum),s3=dens(p+uSun*.85,dum);float sh=exp(-(s1*1.2+s2*2.1+s3*2.6)*1.05);
      float up=s1*.4+dens(p+vec3(0.,.30,0.),dum);vec3 al=mix(mix(vec3(.40,.345,.32),vec3(.66,.60,.57),smoothstep(1.,7.,uT)),mix(uFlagA,uFlagB,smoothstep(-.4,.4,p.x+.4*sin(p.y*4.))),uTint);
      vec3 col=al*(vec3(2.9,1.42,.70)*sh*1.25+mix(vec3(.10,.085,.10),vec3(.17,.20,.33),clamp(p.y*.3,0.,1.))*(.22+.95*exp(-up*1.9)));
      vec3 lv=lc-p;float d2=dot(lv,lv);col+=al*vec3(1.,.40,.12)*G*.13/(.35+d2*1.3)*(.35+.65*exp(-up*1.));
      col+=vec3(1.,.40,.12)*G*.022*exp(-p.y*3.)*smoothstep(2.5,.2,length(p.xz));
      col+=bb(H)*1.25;float al_=1.-exp(-d*ds*13.);S+=tr*al_*col;tr*=1.-al_;t+=ds;}
    else{t+=ds*1.25;was=0.;}}
  o=vec4(S,tr);}`;
class Impact{
  constructor(G,noise){this.G=G;this.noise=noise;this.pb=G.prog(FSQ,FBG);this.pv=G.prog(FSQ,FV);this.pc=G.prog(FSQ,VCOMP);}
  draw(cam,s,q){const G=this.G,gl=G.gl,com={uT:s.t,uTime:s.time,uSun:s.sun,uTone:s.tone||[1,1,1],uPos:cam.pos,uRt:cam.rt,uUp:cam.up,uFw:cam.f};
    gl.disable(gl.DEPTH_TEST);G.blend(null);G.bind(G.scene);G.use(this.pb,com);G.quad();
    G.bind(G.vol);G.use(this.pv,{...com,tN:this.noise,uJ:(q.frame||0)*.61803%1,uSteps:q.steps,uTint:s.tint||0,uFlagA:s.ca||[1,1,1],uFlagB:s.cb||[1,1,1]});G.quad();
    G.bind(G.scene);G.blend('vol');G.use(this.pc,{t:G.vol.tex,px:[1/G.vol.w,1/G.vol.h]});G.quad();G.blend(null);}
}

return {Impact};
})();
/* ===== dish ===== */
const $dish=(()=>{
/* ============================================================
   DISH — what is under the cloche. ingredients are little meshes,
   a recipe piles them up, every country has one.
   units: metres on a plate whose well is about 8 cm in radius
   ============================================================ */
const {Mesh,m4,v3,TAU,mix,ss,clamp}=$gfx;

const PI=Math.PI,{sin,cos,abs,pow,sqrt,min,max,sign}=Math;

/* ---------- materials: two colours of one thing, [grain, bump, wet, pattern scale] ---------- */
const mat=(c,d,n=[60,.5,.2,1],r=.6,s=.4,p=0)=>({c,d,n,r,s,p});
const X={
  beef:mat([.075,.026,.012],[.19,.080,.036],[70,1.1,.35,1],.5,.2),seared:mat([.10,.036,.015],[.23,.095,.040],[60,.9,.45,130],.45,.2,1),pink:mat([.46,.095,.075],[.30,.045,.035],[45,.4,.4,1],.45,.7),
  chicken:mat([.44,.155,.034],[.22,.060,.013],[52,.7,.55,1],.42,.4),white:mat([.78,.66,.50],[.62,.46,.30],[70,.5,.25,1],.5,.8),pork:mat([.40,.15,.055],[.16,.045,.014],[60,.8,.6,1],.38,.3),
  lacquer:mat([.40,.070,.012],[.22,.030,.006],[40,.25,1.,1],.22,.3),lamb:mat([.15,.060,.028],[.29,.135,.065],[62,1.1,.3,1],.5,.2),jerk:mat([.10,.032,.012],[.30,.095,.022],[48,1.2,.6,1],.4,.2),
  fry:mat([.78,.42,.10],[.58,.24,.040],[90,1.1,.12,1],.6,.4),chip:mat([.84,.56,.17],[.66,.33,.065],[80,.5,.2,1],.5,.6),crumb:mat([.70,.34,.070],[.44,.16,.026],[130,2.0,.1,1],.6,.4),
  crumbW:mat([.88,.76,.54],[.78,.58,.32],[110,1.6,.0,1],.8,.9),bread:mat([.70,.42,.16],[.46,.20,.050],[42,.5,.08,1],.7,.4),flat:mat([.82,.66,.42],[.70,.48,.24],[38,.45,.05,34],.75,.5,2),rye:mat([.12,.060,.030],[.20,.110,.058],[120,1.2,.0,1],.85,.1),pastry:mat([.74,.40,.105],[.48,.19,.036],[50,.40,.55,1],.33,.4,15),filo:mat([.74,.40,.105],[.48,.19,.036],[50,.35,.5,420],.35,.4,11),
  dough:mat([.82,.70,.48],[.74,.54,.26],[30,.18,.55,1],.30,.9),steam:mat([.76,.70,.60],[.66,.58,.46],[26,.12,.6,1],.26,1),fufu:mat([.84,.76,.58],[.74,.64,.44],[24,.2,.3,1],.4,.9),arepa:mat([.86,.70,.38],[.78,.52,.17],[70,.7,.10,30],.6,.7,2),maize:mat([.88,.66,.20],[.76,.50,.10],[60,.5,.15,1],.55,.8),brownd:mat([.34,.19,.10],[.24,.12,.06],[40,.4,.2,1],.5,.5),
  noodle:mat([.86,.70,.36],[.76,.55,.22],[40,.1,.7,1],.26,.8),noodleW:mat([.88,.84,.74],[.80,.74,.62],[40,.1,.7,1],.24,.9),noodleD:mat([.34,.22,.12],[.24,.14,.07],[40,.1,.8,1],.22,.6),pasta:mat([.86,.68,.32],[.80,.58,.22],[40,.1,.55,1],.3,.8),
  carrot:mat([.86,.24,.020],[.72,.15,.010],[50,.25,.45,1],.36,.6),pea:mat([.17,.42,.040],[.10,.28,.022],[60,.1,.5,1],.35,.6),green:mat([.060,.17,.018],[.024,.080,.010],[70,1.,.25,1],.5,.5),herb:mat([.10,.32,.030],[.045,.17,.015],[90,.4,.15,1],.5,.8),scal:mat([.34,.62,.12],[.13,.40,.045],[80,.2,.4,1],.4,.9),leaf:mat([.060,.20,.028],[.030,.115,.014],[24,.25,.45,1],.38,.6,10),lettuce:mat([.34,.58,.095],[.17,.40,.040],[40,.7,.3,1],.4,.9),cabbage:mat([.44,.52,.20],[.62,.66,.38],[30,.4,.45,1],.4,.9,10),
  tomato:mat([.70,.040,.014],[.56,.024,.010],[30,.1,.8,1],.2,.6),chilli:mat([.66,.020,.010],[.48,.012,.008],[40,.1,.9,1],.18,.5),onionR:mat([.46,.10,.24],[.74,.50,.60],[60,.1,.5,1],.3,.9),onion:mat([.86,.80,.62],[.76,.64,.40],[60,.2,.5,1],.35,.9),corn:mat([.90,.60,.06],[.80,.46,.030],[60,.3,.4,1],.35,.7),beet:mat([.30,.010,.050],[.20,.006,.032],[40,.2,.8,1],.25,.5),avo:mat([.44,.56,.12],[.62,.66,.24],[20,.15,.35,1],.4,.7),cuke:mat([.58,.72,.34],[.44,.62,.20],[30,.1,.6,1],.3,.9),potato:mat([.82,.62,.26],[.72,.46,.14],[50,.4,.3,1],.45,.7),plantain:mat([.70,.34,.040],[.36,.12,.014],[40,.4,.6,1],.32,.5),
  cheese:mat([.90,.62,.18],[.86,.50,.10],[20,.1,.5,1],.32,.7),feta:mat([.90,.87,.80],[.82,.78,.70],[70,.6,.1,1],.6,.8),cream:mat([.92,.88,.80],[.88,.82,.72],[20,.15,.5,1],.35,.9),yolk:mat([.94,.44,.030],[.90,.34,.016],[14,.03,1.,1],.14,.8),eggw:mat([.92,.90,.85],[.88,.85,.78],[30,.15,.6,1],.28,1),egg:mat([.92,.90,.84],[.95,.42,.028],[30,.05,.7,1],.25,.9,9),
  prawn:mat([.88,.30,.12],[.90,.60,.44],[34,.2,.7,240],.28,.8,12),shell:mat([.74,.095,.020],[.56,.045,.010],[42,.45,.9,1],.22,.4),mussel:mat([.012,.014,.030],[.035,.036,.060],[40,.3,1.,1],.14,.1),musselm:mat([.82,.34,.050],[.70,.22,.024],[40,.4,.7,1],.3,.7),fishg:mat([.36,.28,.20],[.15,.10,.065],[46,.35,.6,300],.34,.3,8),fishr:mat([.60,.16,.10],[.38,.080,.045],[46,.35,.7,300],.32,.3,8),fishw:mat([.88,.84,.76],[.80,.74,.64],[80,.5,.3,1],.4,.9),salmon:mat([.88,.30,.13],[.92,.52,.34],[16,.1,.5,260],.35,.8,12),
  lemon:mat([.95,.76,.10],[.93,.87,.56],[30,.1,.5,1],.35,.8,5),lime:mat([.42,.66,.080],[.74,.84,.46],[30,.1,.5,1],.35,.8,5),orange:mat([.92,.36,.020],[.94,.60,.20],[30,.1,.5,1],.35,.8,5),bean:mat([.16,.022,.012],[.085,.012,.008],[60,.1,.8,1],.24,.3),beanW:mat([.80,.66,.42],[.70,.52,.28],[50,.1,.5,1],.35,.7),beanB:mat([.020,.013,.013],[.036,.022,.020],[50,.1,.9,1],.2,.2),chick:mat([.80,.54,.20],[.70,.42,.12],[50,.3,.4,1],.4,.6),nut:mat([.70,.40,.15],[.50,.24,.070],[60,.3,.2,1],.5,.4),raisin:mat([.050,.018,.012],[.090,.030,.018],[80,.8,.6,1],.4,.3),berry:mat([.60,.018,.020],[.40,.010,.014],[40,.1,1.,1],.16,.6),olive:mat([.055,.050,.022],[.10,.10,.030],[40,.1,.9,1],.2,.3),nori:mat([.012,.026,.016],[.022,.042,.022],[90,.5,.5,1],.35,.2),chashu:mat([.42,.20,.110],[.82,.62,.46],[40,.25,.7,1],.3,.6,4),tofu:mat([.92,.88,.78],[.88,.82,.70],[40,.1,.5,1],.35,1),
  wood:mat([.30,.150,.062],[.20,.090,.034],[26,.1,.1,60],.6,.1,13),iron:mat([.020,.020,.022],[.030,.030,.032],[90,.3,.25,1],.5,0),clay:mat([.42,.150,.062],[.34,.110,.042],[60,.2,.1,1],.7,.1),china:mat([.85,.84,.82],[.85,.84,.82],[10,0,1.,1],.12,.3),blue:mat([.030,.070,.26],[.045,.095,.32],[14,0,1.,1],.12,.2),redpot:mat([.52,.028,.018],[.46,.022,.014],[12,0,1.,1],.12,.1),blackb:mat([.018,.016,.016],[.028,.024,.022],[30,.05,.8,1],.2,.1),celadon:mat([.42,.55,.44],[.38,.50,.40],[12,0,1.,1],.12,.3),brass:{c:[.78,.46,.15],d:[.66,.36,.10],n:[30,.10,.6,1],r:.30,s:0,p:0,m:.45},stick:mat([.68,.46,.22],[.56,.34,.14],[80,.2,0,1],.7,.2),bone:mat([.86,.80,.66],[.76,.66,.48],[60,.2,.2,1],.5,.6),
  coco:mat([.93,.91,.86],[.90,.87,.80],[30,.1,.3,1],.45,.9),husk:mat([.16,.080,.036],[.26,.15,.07],[70,1.2,0,1],.9,0),meringue:mat([.94,.92,.88],[.90,.86,.78],[30,.25,.05,1],.6,1),kiwi:mat([.36,.62,.050],[.66,.80,.30],[30,.1,.7,1],.3,.8,5)
};
const soup=(c,d,wet=1)=>mat(c,d,[26,.04,wet,46],.12,.5,3);
const sauce=(c,d,bump=.35)=>mat(c,d||c.map(v=>v*.6),[46,bump,.85,1],.24,.4);

/* ---------- shapes ---------- */
const T=(x=0,y=0,z=0,ry=0,rx=0,rz=0,s=1)=>m4.trs([x,y,z],[rx,ry,rz],s);
const lump=(rx,ry=rx,rz=rx,amp=.12,q=0,nu=18,nv=10)=>Mesh.grid(nu,nv,(u,v)=>{const a=-u*TAU,b=(v-.5)*PI,k=1+amp*cos(b)*(.5*sin(a*2+q)*cos(b*3+q*2)+.35*sin(a*3-b*2+q*1.7)+.22*sin(a*5+b*4+q*3));return [sin(b)*rx*k,cos(a)*cos(b)*ry*k,sin(a)*cos(b)*rz*k];});
const chunk=(w,h,d,e=.45,amp=.08,q=0,nu=24,nv=12)=>Mesh.grid(nu,nv,(u,v)=>{const a=-u*TAU,b=(v-.5)*PI,f=x=>sign(x)*pow(abs(x),e),k=1+amp*cos(b)*(sin(a*2+q)*cos(b*2+q)+.6*sin(a*3+b*3+q*2.3));return [f(sin(b))*w*k,f(cos(a))*f(cos(b))*h*k,f(sin(a))*f(cos(b))*d*k];});
/* flat-topped block with rounded edges, standing on y=0 */
const slab=(w,h,d,n=6,dome=.06,q=0)=>Mesh.grid(40,12,(u,v)=>{const a=-u*TAU,c=cos(a),s=sin(a),k=pow(pow(abs(c),n)+pow(abs(s),n),-1/n),r=min(1,v/.62),e=max(0,(v-.62)/.38),y=e<.35?h*(1-dome*r*r)-h*.14*pow(e/.35,2):h*(1-dome-.14)*(1-(e-.35)/.65),o=r*.94+.06*min(1,e/.35)*(1-0*q);return [c*k*w*o,max(0,y),s*k*d*o];});
/* flat round thing; v runs centre → rim → down the side. radius for patterns = v/.8 */
const cake=(R,h,dome=0,wob=0,q=0,rz=R,nu=44)=>Mesh.grid(nu,14,(u,v)=>{const a=-u*TAU,k=1+wob*(sin(a*3+q)+.5*sin(a*7+q*2)),r=min(1,v/.8),s=max(0,(v-.8)/.2),y=h*(1-dome*r*r)-(s>0?h*(1-dome)*s:0);return [cos(a)*R*k*(r-.0+.03*sin(s*PI)),max(0,y),sin(a)*rz*k*(r+.03*sin(s*PI))];});
const tube=(path,r,nt=24,na=8)=>{const m={v:[],i:[]},P=t=>path(clamp(t)),f=typeof r==='function'?r:()=>r;let up=[.13,.97,.2];
  for(let j=0;j<=nt;j++){const t=j/nt,p=P(t),d=v3.norm(v3.sub(P(t+.01),P(t-.01)));let x=v3.norm(v3.cross(up,d));if(!isFinite(x[0]))x=[1,0,0];const y=v3.cross(d,x),q=f(t),[a0,b0]=q.length?q:[q,q];
    for(let i=0;i<=na;i++){const a=i/na*TAU,c=cos(a),s=sin(a);m.v.push(...v3.add(p,v3.add(v3.mul(x,c*a0),v3.mul(y,s*b0))),...v3.norm(v3.add(v3.mul(x,c/max(a0,1e-5)),v3.mul(y,s/max(b0,1e-5)))),i/na,t);}}
  for(let j=0;j<nt;j++)for(let i=0;i<na;i++){const a=j*(na+1)+i,b=a+na+1;m.i.push(a,b,a+1,a+1,b,b+1);}return m;};
const torus=(R,r,nu=16,nv=6,h=1)=>Mesh.grid(nu,nv,(u,v)=>{const a=-u*TAU,b=v*TAU;return [(R+cos(b)*r)*cos(a),sin(b)*r*h,(R+cos(b)*r)*sin(a)];});
const leafM=(l,w,curl=.2,fold=.25)=>Mesh.grid(12,8,(u,v)=>{const x=u-.5,k=pow(sin(clamp(u*.98+.01)*PI),.7),z=(v-.5)*2*w*k;return [x*l,abs(z)*fold+curl*l*(.25-x*x)*-1+curl*l*.25,z];});
const vessel=(R,H,foot=.5,t=.0028,flare=1.6)=>{const a=[[R*foot,0]],n=14;for(let k=1;k<=n;k++){const q=k/n;a.push([R*(foot+(1-foot)*pow(sin(q*PI/2),1/flare)),H*pow(q,flare)]);}a.push([R-t*.5,H+t*.4]);for(let k=n;k>=0;k--){const q=k/n;a.push([max(.0004,(R-t)*(foot+(1-foot)*pow(sin(q*PI/2),1/flare))*(k?1:.98)),H*pow(q,flare)+t*(k?0:1)]);}a.push([.0004,t]);return Mesh.lathe(a,56);};
const dumpling=(R=.02,q=0)=>Mesh.join(tube(t=>{const a=mix(-.35,PI+.35,t);return [cos(a)*R*.86,.0075,sin(a)*R*.62];},t=>{const k=pow(sin(clamp(t*.98+.01)*PI),.5);return [R*.50*k,R*.44*k];},20,10),
  Mesh.grid(30,3,(u,v)=>{const a=mix(-.45,PI+.45,u),w=sin(u*62+q)*.0011*(.4+v);return [cos(a)*(R*1.02+v*R*.26+w),.0085+v*R*.10+w*.7,sin(a)*(R*.78+v*R*.24+w)];}));
const bao=(R=.02,q=0)=>Mesh.grid(54,14,(u,v)=>{const a=-u*TAU+ss(.45,1,v)*1.1,b=v*PI/2,k=1+.10*sin(u*TAU*15+q)*ss(.20,.75,v);return [cos(a)*cos(b)*R*k,sin(b)*R*.80*(1-.10*ss(.85,1,v)),sin(a)*cos(b)*R*k];});
const prawnM=(L=.05)=>Mesh.join(tube(t=>{const a=mix(-.5,PI*1.15,t);return [cos(a)*L*.36,.006+.002*sin(t*3),sin(a)*L*.36];},t=>[L*.13*pow(1-t*.80,.7)*(1+.07*sin(t*46)),L*.14*pow(1-t*.80,.7)*(1+.07*sin(t*46))],34,10),
  ...[-.5,.5].map(k=>Mesh.xf(lump(L*.13,L*.02,L*.05,0,0,8,6),T(cos(PI*1.15)*L*.36-L*.06,.007,sin(PI*1.15)*L*.36+k*L*.07-L*.05,-2.4+k*.9))));
const fishM=(L=.2,q=0)=>{const H=t=>L*(.172*pow(sin(clamp(t*1.02+.015)*PI*.86+.10),.80)*(1-.62*ss(.52,1,t))+.006),body=Mesh.grid(44,18,(u,v)=>{const a=v*TAU,t=u,h=H(t);return [(t-.5)*L,.020+cos(a)*h*.50+.004*sin(t*4+q),sin(a)*h];});
  const tail=Mesh.grid(8,10,(u,v)=>{const s=(v-.5)*2;return [L*(.49+u*(.09+.07*abs(s))),.021+.002*sin(v*30),s*L*(.032+.10*u)];}),fin=(z,x0,x1,w)=>Mesh.grid(10,4,(u,v)=>{const x=mix(x0,x1,u);return [x*L,.021,z*(H(x+.5)*.9+v*w*L*sin(u*PI*.9+.2))];});
  return Mesh.join(body,tail,fin(1,-.22,.22,.05),fin(-1,.0,.24,.045));};

/* ============================================================ */
class Kitchen{
  constructor(code){let s=[...code].reduce((a,c)=>a*31+c.charCodeAt(0),7)%2147483646+1;this.r=()=>(s=s*16807%2147483647)/2147483647;this.g=new Map();this.hm=new Float32Array(128*128);this.top=.012;this.rice=[];this.radius=.07;}
  add(mt,m,M){const k=typeof mt==='string'?X[mt]:mt;if(!this.g.has(k))this.g.set(k,[]);const w=M?Mesh.xf(m,M):m;this.g.get(k).push(w);this.stamp(w);return this;}
  stamp(m){const N=128,h=this.hm,V=m.v,I=m.i,g=x=>(x/.34+.5)*N;for(let k=0;k<I.length;k+=3){const a=I[k]*8,b=I[k+1]*8,c=I[k+2]*8,ax=g(V[a]),az=g(V[a+2]),bx=g(V[b]),bz=g(V[b+2]),cx=g(V[c]),cz=g(V[c+2]),D=(bz-cz)*(ax-cx)+(cx-bx)*(az-cz);
      if(abs(D)<1e-3){const i=clamp(ax|0,0,N-1)+clamp(az|0,0,N-1)*N;if(V[a+1]>h[i])h[i]=V[a+1];continue;}
      const x0=max(0,Math.floor(min(ax,bx,cx))),x1=min(N-1,Math.ceil(max(ax,bx,cx))),z0=max(0,Math.floor(min(az,bz,cz))),z1=min(N-1,Math.ceil(max(az,bz,cz)));
      for(let z=z0;z<=z1;z++)for(let x=x0;x<=x1;x++){const p=((bz-cz)*(x+.5-cx)+(cx-bx)*(z+.5-cz))/D,q=((cz-az)*(x+.5-cx)+(ax-cx)*(z+.5-cz))/D;if(p<-.2||q<-.2||p+q>1.2)continue;const y=p*V[a+1]+q*V[b+1]+(1-p-q)*V[c+1],i=x+z*N;if(y>h[i])h[i]=y;}}}
  surf(x,z){const N=128,f=v=>clamp(((v/.34+.5)*N)|0,0,N-1);return this.hm[f(x)+f(z)*N];}
  q(){return this.r()*99;}
  /* loose grains heaped in a dome (drawn as instances) */
  grains(col,o={}){const gR=o.R||[.078,.034,.078],gA=o.at||[0,.002,0];this.add(mat(col.map(v=>v*.92),col.map(v=>v*.62),[150,1.4,.2,1],.5,.8),Mesh.grid(40,12,(u,v)=>{const a=-u*TAU,b=v*PI/2;return [cos(a)*cos(b)*gR[0]*.965,sin(b)*gR[1]*.955,sin(a)*cos(b)*gR[2]*.965];}),T(...gA));this.rice.push({c:col,R:o.R||[.078,.034,.078],n:o.n||2100,s:o.s||1,at:o.at||[0,.002,0],flat:o.flat??9,j:o.j??.12,spots:o.spots||0});return this;}
  scatter(n,R,fn,x=0,z=0){for(let i=0;i<n;i++){const a=i*2.39996+this.r()*.5,r=R*sqrt((i+.5)/n);fn(x+cos(a)*r,z+sin(a)*r,i,a,r);}return this;}
  /* on a heap: height of a dome of radius R, height H */
  onDome(n,R,H,fn,y0=.004,k=.92){return this.scatter(n,R*k,(x,z,i,a,r)=>fn(x,y0+H*sqrt(max(0,1-pow(r/R,2))),z,i,a));}
  chop(mt,n,R,y,s=.0032,H=0,x=0,z=0){const ms=[];this.scatter(n,R,(px,pz,i,a,r)=>ms.push(Mesh.xf(Mesh.box(0,0,0,s*(1+this.r()),s*.22,s*(.5+.5*this.r())),T(px,this.surf(px,pz)+.0004+this.r()*.0008,pz,this.r()*6,(this.r()-.5)*.7,(this.r()-.5)*.7))),x,z);return this.add(mt,Mesh.join(ms));}
  rings(mt,n,R,y,s=.0042,H=0,x=0,z=0){const ms=[];this.scatter(n,R,(px,pz,i,a,r)=>ms.push(Mesh.xf(torus(s*(.7+.5*this.r()),s*.24,12,5,1.7),T(px,this.surf(px,pz)+s*.3,pz,0,(this.r()-.5)*.6,(this.r()-.5)*.6))),x,z);return this.add(mt,Mesh.join(ms));}
  sprig(x,y,z,s=.02){y=this.surf(x,z)+.0012;for(let k=0;k<5;k++)this.add('herb',leafM(s*.72,s*.20,.3,.3),T(x+cos(k*1.26)*s*.30,y+.002*k%.004,z+sin(k*1.26)*s*.30,-k*1.26,0,.25));return this;}
  lemon(x,y,z,s=.02,mt='lemon',ry=0,rx=0){return this.add(mt,cake(s,.004,0,0,0,s,30),T(x,y,z,ry,rx));}
  wedge(x,y,z,s=.02,mt='lemon',ry=0){return this.add({...X[mt],p:14},Mesh.grid(24,20,(u,v)=>{const X_=(u-.5)*2,R=s*pow(max(0,1-X_*X_),.42),a0=-.62,a1=.62,e=.30;let r,a;if(v<e){r=v/e;a=a0;}else if(v>1-e){r=(1-v)/e;a=a1;}else{r=1;a=mix(a0,a1,(v-e)/(1-2*e));}return [X_*s*1.25,s*.98-cos(a)*r*R,sin(a)*r*R];}),T(x,y,z,ry,.35));}
  egg(x,y,z,s=.019,ry=0,rx=0){this.add('eggw',Mesh.grid(24,8,(u,v)=>{const a=-u*TAU,b=v*PI/2;return [cos(a)*cos(b)*s*1.18*(1+.08*cos(a)),-sin(b)*s*.8,sin(a)*cos(b)*s];}),T(x,y,z,ry,rx));return this.add('egg',cake(s*1.18,.0014,.0,0,0,s,30),T(x,y-.0006,z,ry,rx));}
  fried(x,y,z,s=.034){this.add('eggw',cake(s,.0038,.55,.07,this.q()),T(x,y,z));return this.add('yolk',lump(s*.40,s*.26,s*.40,.02),T(x+s*.1,y+.004,z));}
  heap(mt,n,R,H,size,o={}){const ms=[];for(let i=0;i<n;i++){const u=1-(i+.5)/n*.96,rr=sqrt(1-u*u),a=i*2.39996,s=size*(.8+.45*this.r());ms.push(Mesh.xf((o.f||(()=>lump(s,s*(o.ry||.8),s*(o.rz||1),o.amp??.2,this.q(),o.nu||12,o.nv||8)))(s,i),T((o.x||0)+cos(a)*rr*R,(o.y||.004)+u*H,(o.z||0)+sin(a)*rr*R,this.r()*6,(this.r()-.5)*(o.t??1),(this.r()-.5)*(o.t??1))));}return this.add(mt,Mesh.join(ms));}
  fries(x,z,R=.032,H=.026,n=34,mt='chip',L=.046){return this.heap(mt,n,R,H,1,{x,z,t:1.0,f:()=>Mesh.box(-L*.5+L*.5,0,0,L*(.7+.5*this.r()),.0062,.0062)});}
  pool(mt,R,h=.0022,x=0,z=0,wob=.05){return this.add(mt,cake(R,h,.25,wob,this.q()),T(x,.0012,z));}
  bowl(mt,R=.098,H=.056,o={}){this.add(mt,vessel(R,H,o.foot||.46),T(o.x||0,0,o.z||0));if(o.band)this.add(o.band,torus(R*.985,.0016,56,6),T(o.x||0,H-.004,o.z||0));if(!o.x&&!o.z)this.radius=R*.8;return this;}
  liquid(mt,R,y,x=0,z=0){return this.add(mt,Mesh.grid(48,10,(u,v)=>{const a=-u*TAU;return [cos(a)*R*v,y,sin(a)*R*v];}),T(x,0,z));}
  /* strands folded over themselves */
  strands(mt,y,R=.078,n=7,w=9,r=.0015,H=.010,x=0,z=0){const ms=[];for(let b=0;b<n;b++){const a0=this.r()*TAU,sw=1.6+this.r()*1.8,r0=R*(.18+.66*this.r()),r1=R*(.30+.62*this.r()),h=this.r();
      for(let k=0;k<w;k++){const o=(k-w/2)*r*2.05;ms.push(tube(t=>{const a=a0+sw*t,q=min(R,abs(mix(r0,r1,t)+o+.004*sin(t*7+b)));return [x+cos(a)*q,y+H*(.25+.75*h)*sqrt(max(0,1-pow(q/(R*1.04),2)))*(.55+.45*sin(t*PI))+.0010*sin(t*17+k*1.3)-(t<.04||t>.96?.006:0),z+sin(a)*q];},r,26,5));}}return this.add(mt,Mesh.join(ms));}
  skewer(mt,x,y,z,ry,o={}){const L=o.L||.17,n=o.n||6,s=o.s||.0115;this.add('stick',tube(t=>[(t-.5)*L*1.12,0,0],t=>.0014*(t>.95?(1-t)*20:1),6,6),T(x,y,z,ry));for(let i=0;i<n;i++){const px=(i-(n-1)/2)*L*.80/n,alt=o.alt&&i%2;this.add(alt?o.alt[(i>>1)%o.alt.length]:mt,alt?chunk(s*.42,s*.92,s*.95,.6,.05,this.q()):o.smooth?lump(L*.40/n*1.2,s*.9,s*.9,.10,this.q()):chunk(s*.78,s*.95,s,.5,.14,this.q()),m4.mul(T(x,y,z,ry),T(px,0,0,0,this.r()*6)));}return this;}
  slices(mt,n,x,z,o={}){for(let i=0;i<n;i++){const t=n>1?i/(n-1)-.5:0;this.add(mt,o.f?o.f(i):chunk(o.w||.030,o.h||.0028,o.d||.020,.55,.05,this.q()),T(x+t*(o.dx??.05),(o.y||.004)+i*(o.dy??.0022),z+t*(o.dz??0),(o.ry||0)+t*(o.fan||0),o.rx??.34,o.rz||0));}return this;}
  naan(x,y,z,ry=0,rx=0,R=.052,rz=.036,mt='flat'){return this.add(mt,cake(R,.0052,.25,.05,this.q(),rz),T(x,y,z,ry,rx));}
  bananaleaf(R=.125){this.add('leaf',Mesh.grid(26,10,(u,v)=>{const x=(u-.5)*2,z=(v-.5)*2;return [x*R,.0035+.0016*sin(u*34)*abs(z)+.004*x*x,z*R*.62*sqrt(max(0,1-pow(abs(x),5)))];}),T(0,.002,0,.18));return this;}
  board(w=.135,d=.092){this.add('wood',chunk(w,.0065,d,.16,0,0,40,8),T(0,.0065,0));this.base=.013;return this;}
  pan(R=.118,H=.020,handle=true){this.add('iron',vessel(R,H,.90,.003,2.2));if(handle)this.add('iron',tube(t=>[0,H*.8+.004*sin(t*3),R+t*.046],t=>[.0095-.003*sin(t*PI),.0034],14,8),T(0,0,0,-.95));this.radius=R*.92;return this;}
}

/* ---------- recipes ---------- */
const R={
  noodle(k,o){k.bowl(o.bowl||'china',.100,.058,{band:o.band||'blue'}).liquid(soup(...o.soup),.0925,.043).strands(o.n||'noodle',.0425,.080,9,9,o.r||.0016,.012);
    if(o.chashu)[[-.046,.014,.5],[-.026,.034,.2],[.004,.044,-.1]].forEach(([x,z,a],i)=>k.add('chashu',cake(.028,.0044,.0,.03,i,.025),T(x,.0545+i*.0016,z,a,.20)));
    if(o.meat)k.slices(o.meat,5,.0,.030,{w:.022,h:.0024,d:.016,dx:.075,y:.053,dy:.0009,fan:.8});
    if(o.egg)k.egg(.045,.0590,.018,.0185,.5,.16);if(o.nori)k.add('nori',Mesh.box(0,0,0,.040,.056,.0009),T(-.040,.036,-.052,.35,-.26,.05));
    if(o.naruto)k.add(mat([.92,.88,.86],[.86,.22,.32],[30,.05,.3,1],.4,.9,4),cake(.013,.003,0,.05,0,.013,30),T(.016,.0580,-.004,0,.20));
    if(o.greens)k.heap('herb',9,.020,.008,.008,{x:-.012,z:-.022,y:.051,ry:.3});if(o.chilli)k.rings('chilli',10,.040,.0555,.0030);k.rings('scal',o.scal||24,.030,.0555,.0036,.004,.012,-.030);if(o.lime)k.wedge(.056,.050,-.034,.014,'lime',.8);k.top=.060;},
  rice(k,o){const H=o.H||.036,Rr=o.R||.086;k.grains(o.c,{R:[Rr,H,Rr],n:o.n||2300,s:o.s||1,spots:o.spots||0});
    if(o.beans)k.onDome(o.nb||38,Rr,H,(x,y,z)=>k.add(o.beans,lump(.0042,.0030,.0030,0,0,8,6),T(x,y+.0015,z,k.q(),0,k.r())));
    if(o.veg)k.onDome(16,Rr*.9,H,(x,y,z,i)=>k.add(o.veg[i%o.veg.length],chunk(.0045,.0040,.0045,.5,.1,k.q(),10,6),T(x,y+.0015,z,k.q())));
    if(o.meat)k.onDome(o.nm||7,Rr*.62,H,(x,y,z,i)=>k.add(o.meat,(o.legs?lump(.021,.013,.013,.16,k.q()):chunk(.0135,.0095,.0115,.6,.18,k.q())),T(x,y+.006,z,k.q(),0,(k.r()-.5)*.7)),.002);
    if(o.nuts)k.onDome(o.nn||22,Rr*.85,H,(x,y,z,i)=>k.add(i%3?'nut':'raisin',lump(.0046,.0024,.0028,.06,i,8,6),T(x,y+.0065,z,k.q(),0,k.r()-.5)));
    if(o.egg==='fried')k.fried(.004,H*.98+.004,.022,.036);if(o.egg==='half')k.egg(-.042,.030,.045,.019,.3,.45).egg(-.008,.030,.060,.019,-.2,.5);
    if(o.plantain)for(let i=0;i<4;i++)k.add('plantain',cake(.0145,.0062,.2,.05,i,.0085,24),T(.055+i*.007,.010+i*.003,.030-i*.018,.5,-.35));
    if(o.cuke)for(let i=0;i<4;i++)k.lemon(-.070+i*.012,.013+i*.001,.052+i*.004,.0135,'cuke',0,.62);if(o.avo)for(let i=0;i<4;i++)k.add('avo',tube(t=>{const a=mix(-1.1,1.1,t);return [sin(a)*.021,0,cos(a)*.021];},t=>[.0050*sin(t*PI)+.0012,.0040*sin(t*PI)+.0010],14,8),T(-.052+i*.009,.013+i*.0015,.030+i*.010,1.1));
    if(o.sauce)k.pool(sauce(...o.sauce),.024,.007,.050,.052);if(o.lemon)k.wedge(.064,.010,.048,.0155,o.lemon,2.2);k.chop('herb',o.herb??34,Rr*.8,.006,.0034,H);k.top=H+.004;k.radius=Rr*.8;},
  stew(k,o){const B=o.pot||'china',rb=o.R||.092;k.bowl(B,rb,o.H||.050,{band:o.band,foot:o.foot||.62});const y=(o.H||.050)*.80,w=rb*.955;k.liquid(sauce(o.c,o.d,.22),w*.985,y);
    (o.in||[['beef',7]]).forEach(([m,n,s],j)=>k.scatter(n,w*.74,(x,z,i)=>k.add(m,(s||'').includes('r')?lump(.0095,.0085,.0095,.10,k.q(),14,9):(s||'').includes('s')?lump(.0050,.0036,.0040,.05,k.q(),9,6):chunk(.0125,.0085,.0105,.55,.14,k.q()),T(x*cos(j*1.9)-z*sin(j*1.9),y+.0024,x*sin(j*1.9)+z*cos(j*1.9),k.q(),(k.r()-.5)*.6,(k.r()-.5)*.6))));
    if(o.cream)k.add('cream',Mesh.grid(40,10,(u,v)=>{const a=-u*TAU+(1-v)*2.2,r=.021*v*(1+.12*sin(u*TAU*3));return [cos(a)*r,y+.0095*(1-v*v)+.0012*sin(v*16),sin(a)*r];}));
    if(o.tofu)k.scatter(6,.050,(x,z)=>k.add('tofu',slab(.0118,.0150,.0118,8,.03),T(x,y-.0065,z,k.q(),(k.r()-.5)*.2,(k.r()-.5)*.2)));if(o.scal)k.rings('scal',o.scal,.055,y+.0045,.0040);if(o.chilli)k.rings('chilli',9,.050,y+.0045,.0034);
    k.chop('herb',o.herb??26,.055,y+.003,.0036);if(o.bread)k.naan(.092,.014,-.030,.4,-.55,.050,.036,o.bread);if(o.dome)k.add(o.dome,lump(.030,.023,.030,.03,1,26,14),T(-.004,y+.004,-.018));k.top=y+.008;k.radius=rb*.8;},
  /* starch in a smooth dome, stew beside it, greens, meat */
  fufu(k,o){k.pool(sauce(o.c,o.d),.066,.006,.026,.030,.06);k.add(o.b||'fufu',lump(.044,.034,.042,.035,k.q(),34,18),T(-.034,.022,-.014));
    k.scatter(o.nm||6,.036,(x,z)=>k.add(o.meat||'lamb',chunk(.0135,.0095,.0115,.55,.16,k.q()),T(x+.036,.013,z+.030,k.q(),(k.r()-.5)*.6)));if(o.greens)k.heap('green',22,.030,.014,.0085,{x:.044,z:-.034,ry:.45});if(o.beans)k.scatter(20,.030,(x,z)=>k.add(o.beans,lump(.0046,.0034,.0036,0,0,8,6),T(x+.050,.010,z-.026,k.q())));
    if(o.tom)k.scatter(4,.020,(x,z)=>k.add('tomato',chunk(.0065,.0045,.0065,.6,.1,k.q(),12,8),T(x-.032,.010,z+.054,k.q())));k.chop('herb',24,.044,.012,.0034,.006,.034,.028);k.top=.054;k.radius=.080;},
  couscous(k,o){k.add('clay',vessel(.128,.022,.62,.004,1.4));k.grains([.90,.66,.30],{R:[.094,.044,.094],n:3400,s:.52,at:[0,.012,0],j:.07});
    const v=['carrot','potato','green','carrot','lettuce','potato','carrot'];for(let i=0;i<7;i++){const a=i/7*TAU+.4;k.add(v[i],tube(t=>[(t-.5)*.052,0,0],t=>[.0085*(1-.45*t),.0080*(1-.45*t)],12,10),T(cos(a)*.056,.040,sin(a)*.056,-a,0,-.62));}
    k.scatter(4,.020,(x,z)=>k.add(o.meat||'lamb',chunk(.018,.014,.015,.6,.16,k.q()),T(x,.062,z,k.q(),k.r()*.4)));k.onDome(26,.094,.044,(x,y,z)=>k.add('chick',lump(.0052,.0050,.0052,.06,k.q(),10,7),T(x,y+.012,z)));k.chop('herb',34,.075,.016,.0036,.046);k.top=.074;k.radius=.105;},
  injera(k,o){k.add(mat([.52,.38,.25],[.42,.28,.17],[60,.6,.05,520],.8,.5,7),cake(.134,.0055,0,.018,2));const c=[[[.34,.040,.012],'beef'],[[.62,.36,.045],0],[[.060,.110,.018],'green'],[[.46,.11,.022],0],[[.30,.16,.050],'lamb'],[[.66,.30,.050],0]];
    c.forEach(([q,m],i)=>{const a=i/6*TAU+.3,x=cos(a)*.072,z=sin(a)*.066;k.add(sauce(q,q.map(v=>v*.55),.9),lump(.028,.0125,.025,.12,i*3,26,12),T(x,.008,z));if(m)k.scatter(3,.013,(px,pz)=>k.add(m,chunk(.0085,.0065,.0075,.6,.18,k.q(),14,8),T(x+px,.018,z+pz,k.q())));});
    k.add(sauce([.30,.034,.010],[.16,.016,.006],.8),lump(.030,.015,.029,.1,5,26,12),T(0,.008,0));k.egg(.004,.028,.004,.0165,.4,.15);k.add(mat([.54,.40,.27],[.44,.30,.18],[60,.6,.05,520],.8,.5,7),tube(t=>[(t-.5)*.10,0,0],t=>[.0135,.0125],16,14),T(.030,.020,-.092,.25));k.top=.030;k.radius=.115;},
  dumplings(k,o){const n=o.n||7,m=o.m||'steam',f=o.f==='bao'?()=>bao(.0215,k.q()):()=>dumpling(o.s||.0235,k.q());if(o.steamer){k.add('stick',Mesh.join(torus(.108,.005,56,8,2.6)),T(0,.014,0));k.add('leaf',cake(.10,.003,0,.01),T(0,.008,0));}
    const y=o.steamer?.011:.003;k.add(m,Mesh.xf(f(),T(0,y,0,.4)));for(let i=0;i<n-1;i++){const a=i/(n-1)*TAU+.3;k.add(m,Mesh.xf(f(),T(cos(a)*.056,y,sin(a)*.054,-a+1.2+k.r()*.5)));}
    if(o.butter)k.pool(sauce([.72,.42,.09],[.60,.30,.05],.1),.074,.0018);if(o.onion)k.heap('nut',26,.040,.010,.0045,{y:.022,ry:.4});if(o.bacon)k.heap('pork',18,.042,.010,.0050,{y:.022});if(o.cream){k.add('cream',lump(.019,.010,.019,.08,3,24,12),T(.004,.026,.004));}
    if(o.dip){k.add('china',vessel(.026,.013,.6),T(.094,.004,.056));k.liquid(soup([.10,.024,.010],[.30,.06,.012]),.0235,.0145,.094,.056);}k.chop('herb',26,.066,.024,.0032);if(o.chilli)k.rings('chilli',7,.050,.026,.0030);k.top=.026;k.radius=.090;},
  skewers(k,o){if(o.rice)k.grains(o.rice,{R:[.090,.022,.060],n:1500,at:[0,.002,-.022]});else k.naan(-.006,.003,-.018,.2,0,.104,.066,o.bread||'flat');const y=o.rice?.030:.018,n=o.n||3;for(let i=0;i<n;i++)k.skewer(o.meat||'seared',.004*i,y+i*.0008,-.032+i*.028,.16+i*.05,{alt:o.alt||null,smooth:o.smooth,n:o.k||6,s:.0125});
    if(o.fries)k.fries(-.066,.056,.028,.018,22);if(o.salad!==0){k.scatter(5,.022,(x,z)=>k.add('tomato',chunk(.0080,.0060,.0080,.6,.08,k.q(),14,8),T(x+.072,.010,z+.052,k.q())));k.rings('onionR',9,.026,.014,.0085,.004,.066,.050);}
    if(o.dip){k.add('china',vessel(.027,.015,.6),T(-.082,.004,.058));k.liquid(mat([.92,.90,.84],[.84,.86,.74],[60,.25,.4,1],.4,.9),.0245,.0165,-.082,.058);k.chop('herb',7,.014,.017,.0026,0,-.082,.058);}if(o.lemon!==0)k.wedge(.020,.010,.070,.016,'lemon',1.2);k.chop('herb',26,.070,y+.010,.0034);k.top=y+.012;k.radius=.10;},
  grill(k,o){const y=.004;if(o.sauce)k.pool(sauce(...o.sauce),.058,.004,-.010,.020);
    if(o.cut==='steak'){k.add('seared',chunk(.052,.0125,.036,.55,.07,4,34,14),T(-.016,y+.012,.016,.3));k.slices('pink',5,.034,.034,{w:.0045,h:.0110,d:.030,dx:.036,dy:0,y:y+.012,rx:0,rz:-.45,ry:.3});k.slices('seared',5,.0365,.034,{w:.0016,h:.0122,d:.0315,dx:.036,dy:0,y:y+.0125,rx:0,rz:-.45,ry:.3});}
    if(o.cut==='ribs')for(let i=0;i<4;i++){k.add(o.meat||'jerk',chunk(.042,.0115,.0125,.5,.12,k.q(),30,12),T(-.010+.004*i,y+.013+.001*i,-.026+i*.024,.2));k.add('bone',tube(t=>[mix(.030,.074,t),0,0],t=>[.0048+.002*ss(.8,1,t),.0044],8,8),T(-.010+.004*i,y+.013+.001*i,-.026+i*.024,.2));}
    if(o.cut==='chicken')for(let i=0;i<(o.n||3);i++){const a=.3+i*.45,x=-.018+i*.020,z=.034-i*.030;k.add(o.meat||'chicken',lump(.031,.0195,.0215,.09,k.q(),28,16),T(x,y+.020+i*.002,z,a));k.add(o.meat||'chicken',tube(t=>[mix(.018,.052,t),mix(0,-.004,t),0],t=>mix(.0135,.0065,t),12,10),T(x,y+.020+i*.002,z,a));k.add('bone',tube(t=>[mix(.048,.068,t),-.004,0],t=>.0042+.003*ss(.6,1,t),8,8),T(x,y+.020+i*.002,z,a));}
    if(o.cut==='chunks')k.heap(o.meat||'jerk',o.n||15,.038,.026,1,{x:-.006,z:.014,f:()=>chunk(.0145,.0105,.0120,.55,.18,k.q())});
    if(o.cut==='slices'){const n=o.n||9,m=o.meat||'lacquer',A=n>7?2:1;for(let j=0;j<A;j++)for(let i=0;i<n/A;i++){const t=(i+.5)/(n/A)-.5;k.add(m,cake(.0225,.0052,.10,.05,i*3+j,.0165,26),T(-.006+t*.105+j*.008,y+.006+j*.004+i*.0004,.036-j*.030-t*t*.05,-.55+t*.5,.62));}}
    if(o.cut==='sausage'&&!o.n)k.naan(-.004,.002,.016,.3,0,.082,.056);if(o.cut==='sausage')for(let i=0;i<(o.n||7);i++)k.add(o.meat||'jerk',chunk((o.L||.062)*.5,o.w||.0118,o.w||.0118,.72,.045,i*2,26,22),(o.n||6)<=3?T(-.004+i*.006,y+.012,.008+i*.028,.22+k.r()*.06):T(-.030+(i%4)*.021+(i>3?.010:0),y+.012+(i>3?.019:0),.012+(i%4)*.008+(i>3?.003:0),1.05+k.r()*.14));
    if(o.fries)k.fries(-.052,-.044,.036,.028,40);if(o.pot)k.scatter(o.pot,.030,(x,z)=>k.add(o.potm||'potato',lump(.0165,.0135,.0145,.10,k.q(),20,12),T(x-.050,y+.013,z-.046,k.q())));if(o.rice)k.grains(o.rice,{R:[.040,.026,.036],n:900,at:[-.052,.002,-.046]});if(o.rb)k.scatter(16,.030,(x,z)=>k.add('bean',lump(.0042,.0030,.0030,0,0,8,6),T(x-.052,.024,z-.046,k.q())));
    if(o.mash)k.add(o.mash,lump(.038,.022,.034,.10,3,30,16),T(-.050,.008,-.042));if(o.greens)k.heap(o.greens,20,.026,.012,.0085,{x:.046,z:-.050,ry:.45});if(o.dome)k.add(o.dome,lump(.034,.027,.032,.03,1,30,16),T(-.052,.018,-.042));if(o.peas)k.scatter(34,.026,(x,z,i)=>k.add(i%6?'pea':'carrot',lump(.0044,.0044,.0044,0,0,9,7),T(x+.046,.0065+(i%3)*.0032,z-.048)));
    if(o.salad){k.scatter(5,.018,(x,z)=>k.add('tomato',chunk(.0078,.0058,.0078,.6,.08,k.q(),14,8),T(x+.058,.010,z-.040,k.q())));k.rings('onionR',8,.024,.013,.0082,.004,.054,-.040);k.heap('lettuce',7,.022,.006,.012,{x:.058,z:-.046,ry:.2});}
    if(o.chimi)k.heap('herb',46,.030,.004,.0032,{x:-.014,z:.020,y:.027,ry:.4});if(o.pancake)for(let i=0;i<3;i++)k.add('dough',cake(.034,.0016,0,.02,i,.034,36),T(-.050+i*.006,.004+i*.002,-.050+i*.004));if(o.dip){k.add('china',vessel(.024,.013,.6),T(.066,.004,-.030));k.liquid(soup(...o.dip),.0220,.0145,.066,-.030);}if(o.cuke)for(let i=0;i<9;i++)k.add(i%2?'cuke':'scal',Mesh.box(0,0,0,.044,.0044,.0044),T(.018+k.r()*.012,.006+i*.0011,-.062+i*.0036,.25+k.r()*.3));
    if(o.lemon)k.lemon(.046,.009,.062,.0165,o.lemon,.2,-.12).lemon(.060,.011,.052,.0165,o.lemon,.9,-.25);if(o.berry)k.heap('berry',16,.016,.007,.0048,{x:.050,z:.050,ry:1,amp:0});k.chop('herb',o.herb??18,.050,.026,.0032);k.sprig(.028,.030,-.006,.020);k.top=.036;k.radius=.092;},
  schnitzel(k,o){k.add('crumb',cake(.086,.0115,.30,.085,2,.060,60),T(.004,.003,.016,.25));k.add('crumb',cake(.058,.0105,.30,.09,5,.046,50),T(-.028,.012,-.016,-.2,.10));k.lemon(.010,.0175,.022,.0205,'lemon',0,.05);k.sprig(.030,.020,.012,.026);
    if(o.fries)k.fries(-.030,-.066,.034,.022,30);else k.scatter(6,.030,(x,z)=>k.add('potato',cake(.0135,.0052,.1,.05,k.q(),.0115,22),T(x+.034,.007+k.r()*.006,z-.062,k.q(),.2)));k.heap('berry',12,.013,.006,.0046,{x:-.070,z:.044,ry:1,amp:0});k.top=.022;k.radius=.09;},
  burger(k,o){k.board();const y=.013,B=[-.022,.014];const at=(h,ry=0)=>T(B[0],y+h,B[1],ry);k.add('bread',cake(.044,.013,.10,.01),at(0));k.add('lettuce',Mesh.grid(70,5,(u,v)=>{const a=-u*TAU,r=mix(.018,.053,v);return [cos(a)*r,.0045*v*sin(a*13+sin(a*4)*2)+.002,sin(a)*r];}),at(.0145));
    for(let i=0;i<2;i++){k.add('beef',cake(.0475,.0095,.10,.035,i*3),at(.0175+i*.0135,i));k.add('cheese',Mesh.grid(18,18,(u,v)=>{const x=(u-.5)*.088,z=(v-.5)*.088,r=max(0,sqrt(x*x+z*z)-.0445);return [x-sign(x)*r*.55,-r*1.05+.0012,z-sign(z)*r*.55];}),at(.0278+i*.0135,.4+i*.7));}
    k.add('tomato',cake(.030,.0042,0,.02,1),at(.0445));k.rings('onionR',4,.018,y+.050,.0125,0,B[0],B[1]);k.add(mat([.62,.30,.075],[.44,.170,.036],[26,.10,.55,1],.34,.4),cake(.0465,.031,.62,.012,2),at(.0505));k.scatter(34,.034,(x,z,i,a,r)=>k.add('onion',lump(.0021,.0010,.0013,0,0,6,5),T(B[0]+x,y+.0505+.031*(1-.62*pow(r/.0465,2))+.0002,B[1]+z,k.q())));
    k.fries(.072,-.018,.034,.034,52,'chip',.052);k.top=y+.080;k.flagAt=B;k.radius=.12;},
  tacos(k,o){k.board();const y=.013;for(let j=0;j<3;j++){const M=T(-.062+j*.058,y,.004*j,1.25+.06*j,0,0);k.add('flat',Mesh.grid(26,16,(u,v)=>{const x=(u-.5)*2,w=sqrt(max(0,1-x*x)),a=(v-.5)*2*w,s=abs(a),z=sign(a)*(.0052+.0165*pow(s,.75));return [x*.054,.0035+.036*pow(s,1.25)*(1+.05*sin(x*9)),z];}),M);
      for(let i=0;i<13;i++){const x=(i/12-.5)*.078,w=sqrt(max(0,1-pow(x/.054,2)));k.add(i%4===3?'corn':'pork',chunk(.0068,.0056,.0062,.55,.2,k.q(),12,8),m4.mul(M,T(x,.013+.019*w,(k.r()-.5)*.012,k.q())));}
      const h=[],on=[];for(let i=0;i<16;i++){const x=(k.r()-.5)*.074,w=sqrt(max(0,1-pow(x/.054,2))),b=Mesh.xf(Mesh.box(0,0,0,.0040,.0014,.0036),m4.mul(M,T(x,.020+.019*w,(k.r()-.5)*.013,k.q(),k.r()-.5,k.r()-.5)));(i%2?h:on).push(b);}k.add('herb',Mesh.join(h));k.add('onion',Mesh.join(on));}
    k.wedge(-.020,y+.002,.066,.0165,'lime',.6);k.wedge(.022,y+.002,.070,.0165,'lime',2.1);k.top=y+.042;k.radius=.12;},
  discs(k,o){const n=o.n||3;for(let i=0;i<n;i++){const a=i/n*TAU+.6,x=n>1?cos(a)*.040:0,z=n>1?sin(a)*.036:0,y=.003+i*.004;if(o.split){k.add('arepa',cake(.037,.0095,.12,.02,i),T(x,y,z));k.heap(o.fill||'beef',26,.031,.011,.0062,{x,z:z+.004,y:y+.009,ry:.6});k.heap('avo',8,.024,.006,.0072,{x:x+.003,z:z+.012,y:y+.016,ry:.6});k.heap('tomato',5,.022,.004,.0052,{x:x-.006,z:z+.014,y:y+.018,ry:.7});k.add('arepa',cake(.037,.0105,.32,.02,i+4),T(x,y+.0225,z-.004,i,-.24));}
      else k.add(o.m||'maize',cake(o.R||.040,o.h||.0085,.22,.03,i),T(x,y,z,i,.05*i));}
    if(o.cream)k.add('cream',lump(.020,.0095,.019,.1,2,24,12),T(.002,.026,.002));if(o.slaw)k.heap('lettuce',26,.030,.012,.0080,{x:.052,z:-.040,ry:.2});if(o.salsa){k.add('clay',vessel(.025,.014,.6),T(-.070,.004,.052));k.liquid(sauce([.52,.045,.012],[.36,.024,.008],.9),.0225,.0150,-.070,.052);}if(o.beans)k.heap(o.beans,30,.028,.010,.0052,{x:.050,z:-.040,ry:.8,amp:.04});if(o.onTop){k.heap(o.onTop,40,.032,.010,.0058,{y:.018,ry:.95,amp:.05});}
    k.chop('herb',20,.050,.024,.0032);k.top=.030;k.radius=.085;},
  fish(k,o){if(o.leaf!==0)k.bananaleaf();const y=o.leaf===0?.002:.006;if(o.leaf===0)k.add('china',cake(.150,.0075,-.35,0,0,.098,60),T(0,0,.008,.10));const F=T(-.006,y,.012,.16),J=(...p)=>m4.mul(F,T(...p));k.add(o.m||'fishg',fishM(.206,1),F);k.add('eggw',lump(.0042,.0022,.0042,0,0,12,8),J(-.0830,.0305,.004));k.add('olive',lump(.0027,.0020,.0027,0,0,10,7),J(-.0832,.0320,.0044));
    for(let i=0;i<3;i++)k.lemon(-.022+i*.031,k.surf(-.022+i*.031,.008-i*.005)+.0008,.008-i*.005,.0145,o.cit||'lime',i,.10);k.chop('herb',30,.050,y+.030,.0036,.004);if(o.chilli!==0)k.rings('chilli',9,.050,y+.0365,.0030);
    if(o.rice)k.grains(o.rice,{R:[.032,.024,.030],n:720,at:[.052,.004,-.052]});if(o.root)for(let i=0;i<4;i++)k.add(o.root,chunk(.0165,.0085,.0100,.5,.08,k.q()),T(.026+i*.018,y+.010,-.052+i*.004,.4+i*.2));if(o.dome)k.add(o.dome,lump(.030,.024,.028,.03,1,28,14),T(.054,.018,-.052));if(o.coco){k.add('husk',vessel(.031,.026,.30,.002,1.0),T(-.056,.010,-.058,0,.55,-.1));k.add('coco',vessel(.0298,.0262,.34,.0050,1.0),T(-.056,.0104,-.058,0,.55,-.1));}
    if(o.sauce){k.pool(sauce(...o.sauce),.052,.0035,.010,.034,.08);}k.top=y+.036;k.radius=.115;},
  crab(k,o){k.pool(sauce(o.c||[.52,.075,.014],[.34,.036,.008],.6),.088,.0055,0,.004,.05);const m=o.m||'shell';k.add(m,Mesh.grid(40,18,(u,v)=>{const a=-u*TAU,b=(v-.5)*PI,e=1+.05*cos(a*18)*pow(cos(b),4);return [cos(a)*cos(b)*.050*e,sin(b)*(b>0?.020:.011)*(1+.12*sin(a*2)*sin(b*3)),sin(a)*cos(b)*.036*e*(1+.12*sin(a))];}),T(0,.024,-.004,0,.12));
    for(const s of [-1,1]){for(let i=0;i<4;i++){const a=-.55+i*.42;k.add(m,tube(t=>{const r=mix(.036,.112-i*.006,t);return [s*r*cos(a),.022+.026*sin(t*PI*.9)-.012*t,r*sin(a)*.9-.010];},t=>mix(.0062,.0016,pow(t,1.3))*(1+.25*sin(t*PI*3)*(1-t)),24,8));}
      k.add(m,tube(t=>[s*mix(.032,.066,t),.022+.008*sin(t*PI),mix(.022,.052,t)],t=>.0082+.002*sin(t*PI),12,10));k.add(m,lump(.022,.0130,.0155,.06,s,26,14),T(s*.058,.026,.068,s*-.5));k.add(m,tube(t=>[s*mix(.052,.022,t),.028,.076+.017*sin(t*PI*.8)],t=>.0078*(1-t)+.0012,14,8));k.add(m,tube(t=>[s*mix(.054,.026,t),.023,.066+.008*sin(t*PI)],t=>.0052*(1-t)+.0010,12,8));k.add('olive',lump(.0032,.0036,.0032),T(s*.012,.040,.026));}
    k.rings('scal',26,.066,.040,.0040,.004);k.rings('chilli',10,.060,.041,.0034);if(o.buns)for(let i=0;i<3;i++)k.add('fry',lump(.018,.014,.018,.03,i,22,12),T(-.070+i*.034,.014,-.070));k.top=.044;k.radius=.115;},
  mussels(k,o){k.bowl('blackb',.090,.046,{foot:.72});k.liquid(sauce([.66,.54,.30],[.56,.44,.22],.1),.086,.034);const sh=s=>Mesh.grid(20,10,(u,v)=>{const a=-u*TAU,b=v*PI/2,x=cos(a)*cos(b);return [x*.0225*(1+.18*x),-sin(b)*.0085,sin(a)*cos(b)*.0125*(1-.25*x)];});
    k.onDome(17,.078,.026,(x,y,z,i)=>{const M=T(x,y+.034,z,k.q(),(k.r()-.5)*.7,(k.r()-.5)*.7);k.add('mussel',sh(),M);k.add('mussel',sh(),m4.mul(M,T(-.004,.004,0,0,0,2.3)));k.add('musselm',lump(.0135,.0042,.0066,.15,i,14,8),m4.mul(M,T(0,-.001,0)));},0);k.chop('herb',36,.066,.045,.0036,.024);k.fries(.098,-.062,.026,.030,30,'chip',.044);k.top=.066;k.radius=.085;},
  fondue(k,o){k.add('redpot',vessel(.074,.050,.80,.004,2.0),T(-.018,.010,-.010));k.add('iron',torus(.052,.004,40,8),T(-.018,.006,-.010));k.add('redpot',tube(t=>[mix(.052,.128,t),.052+.004*sin(t*3),-.010-t*.030],t=>[.0075,.0050],14,10));k.liquid(mat([.92,.68,.24],[.88,.58,.15],[20,.10,.8,40],.22,.8,0),.0705,.051,-.018,-.010);
    k.scatter(9,.034,(x,z,i)=>k.add(i%2?'bread':'crumbW',slab(.0104,.0190,.0104,6,.10),T(x+.044,.002+(i%3===2?.017:0),z+.074,k.q(),i%3===2?.25:0)));for(let i=0;i<2;i++){k.add('brass',tube(t=>v3.lerp([-.030+i*.024,.050,.008],[-.104+i*.150,.084,.052-i*.020],t),.0011,6,6));k.add('stick',tube(t=>v3.lerp([-.080+i*.100,.0735,.038-i*.010],[-.106+i*.154,.0850,.0535-i*.021],t),.0034,6,8));k.add('cheese',lump(.0115,.0125,.0115,.10,i,18,12),T(-.030+i*.024,.054,.008));}k.top=.056;k.flagAt=[-.018,-.010];k.radius=.10;},
  paella(k,o){k.pan(.128,.017,false);for(const s of [-1,1])k.add('iron',torus(.016,.0022,20,6),T(s*.136,.017,0,0,.2));k.grains([.90,.54,.075],{R:[.116,.012,.116],n:3300,at:[0,.010,0],j:.05});
    for(let i=0;i<6;i++){const a=i/6*TAU;k.add('prawn',prawnM(.050),T(cos(a)*.066,.023,sin(a)*.066,-a+.8));const b=a+.52;k.add('mussel',lump(.019,.0060,.0105,.04,i,18,8),T(cos(b)*.082,.024,sin(b)*.082,-b,.25));k.add('musselm',lump(.012,.0042,.0062,.15,i,12,8),T(cos(b)*.080,.029,sin(b)*.080,-b));}
    for(let i=0;i<4;i++){const a=i/4*TAU+.8;k.wedge(cos(a)*.034,.020,sin(a)*.034,.0135,'lemon',-a);k.add('chilli',tube(t=>[(t-.5)*.040,.003*sin(t*PI),.006*sin(t*2)],[.0036,.0020],10,8),T(cos(a+.7)*.048,.024,sin(a+.7)*.048,-a));}k.scatter(26,.10,(x,z)=>k.add('pea',lump(.0040,.0040,.0040,0,0,9,7),T(x,.0245,z)));k.chop('herb',30,.09,.024,.0036);k.top=.026;k.radius=.12;},
  pizza(k,o){k.board(.132,.124);const y=.013,q=o.kind;if(q==='boat'){k.add('bread',Mesh.grid(60,12,(u,v)=>{const a=-u*TAU,b=v*TAU,w=1+.35*pow(abs(cos(a)),6),r=.0165;return [cos(a)*(.084*w+cos(b)*r),y+.013+sin(b)*r*.85,sin(a)*(.052+cos(b)*r)];}));k.add('bread',cake(.082,.008,0,0,0,.052),T(0,y,0));k.add('feta',cake(.076,.016,.10,.02,1,.045),T(0,y,0));k.add('cheese',cake(.052,.0185,.2,.07,3,.030),T(-.008,y,0));k.add('yolk',lump(.0165,.0095,.0165,.02),T(.010,y+.019,.004));k.top=y+.026;}
    else{k.add({...mat([.86,.66,.36],[.62,.33,.10],[44,.35,.35,o.scale||30],.4,.5,o.pat||6),e:o.sauce||[.50,.045,.012]},Mesh.grid(72,20,(u,v)=>{const a=-u*TAU,R0=(o.R||.114)*(1+.018*sin(a*3+1)+.010*sin(a*7)),r=min(1,v/.86),s=max(0,(v-.86)/.14),rim=.0105*Math.exp(-pow((r-.93)/.055,2))*(1+.25*sin(a*9)*sin(a*4+1));return [cos(a)*R0*(r+.02*sin(s*PI)),(.0052+rim)*(1-s),sin(a)*R0*(r+.02*sin(s*PI))];}),T(0,y,0));
      if(o.basil!==0)for(let i=0;i<6;i++){const a=i*1.05+.4,r=i?.060:.0;k.add('herb',leafM(.026,.0085,.35,.35),T(cos(a)*r,y+.0085,sin(a)*r,k.q()));}if(o.olives)k.rings('olive',9,.080,y+.008,.0052);if(o.mince)k.heap('beef',60,.090,.0015,.0042,{y:y+.006,ry:.6});if(o.lemon)k.wedge(.10,y,.066,.015,'lemon',1);k.top=y+.008;}k.radius=.125;},
  pasta(k,o){k.pool('cream',.060,.002);k.strands('pasta',.004,.054,15,8,.0016,.040);for(let i=0;i<26;i++){const a0=k.q(),h=.012+.028*(i/26),r=.046*(1-i/40);k.add('pasta',tube(t=>{const a=a0+t*4.4;return [cos(a)*r,h+.004*sin(t*9+i),sin(a)*r];},.0016,40,5));}k.chop('feta',46,.050,.010,.0046,.036);k.chop('raisin',60,.056,.006,.0014,.040);k.top=.050;k.radius=.066;},
  pie(k,o){if(o.kind==='coil'){const P=t=>{const a=t*TAU*3.1,r=.010+.0315*a/TAU;return [cos(a)*r,.0165+.002*sin(a*5),sin(a)*r];};k.add('filo',tube(P,t=>[.0150*(t>.985?.6:1),.0155],220,12));if(o.cream){k.add('china',vessel(.026,.013,.6),T(.100,.004,.050));k.liquid('cream',.0235,.0145,.100,.050);}k.top=.032;}
    else if(o.kind==='squares'){for(let i=0;i<5;i++)k.add(o.m||'arepa',slab(.0245,.026,.0245,7,.05),T(-.040+(i%3)*.044,.002+(i>2?.0255:0),i>2?.000+(i%2)*.012:(i%2)*.024-.002,.2*i));k.chop('feta',30,.050,.042,.0034);k.chop('herb',12,.045,.042,.003);k.top=.053;}
    else{k.add('pastry',Mesh.lathe([[.052,.001],[.064,.030],[.0665,.032]],64));k.add(mat([.72,.37,.090],[.48,.18,.032],[44,.4,.55,1],.34,.4),Mesh.grid(80,14,(u,v)=>{const a=-u*TAU,r=min(1,v/.9),e=ss(.86,1,r);return [cos(a)*.0685*r*(1+.014*e*sin(a*26)),.032+.0105*(1-r*r)+.0032*e*(1+sin(a*26))-(v>.9?.006:0),sin(a)*.0685*r*(1+.014*e*sin(a*26))];}));k.add(sauce([.56,.030,.012],[.42,.018,.008],.1),lump(.026,.0062,.023,.16,2,30,12),T(-.004,.0425,.008));k.scatter(20,.026,(x,z)=>k.add('pea',lump(.0044,.0044,.0044,0,0,9,7),T(x+.084,.0065,z+.050)));k.top=.044;}k.radius=.085;},
  empanadas(k,o){const f=()=>Mesh.join(Mesh.grid(40,16,(u,v)=>{const x=(u-.5)*2,w=sqrt(max(0,1-x*x)),b=v*PI;return [x*.045,.0045+.0235*pow(w,.75)*pow(sin(b*.80+.42),.85)*(1+.04*sin(x*9)),mix(-.006,.037*w,(1-cos(b))/2)];}),Mesh.grid(90,5,(u,v)=>{const a=u*PI,s=sin(u*PI*17),r=v;return [cos(a)*(.0425+r*.0085+.0012*s*r),.0050+.0034*s*sin(r*PI)+.0026*(1-r),sin(a)*(.0345+r*.0085+.0012*s*r)];}));const n=o.n||4,Q=[[-.036,.003,-.034,.30,0],[.040,.003,-.026,-.35,0],[-.004,.004,.016,.05,0],[.004,.024,-.030,-.1,.10],[-.052,.004,.026,.75,0]];for(let i=0;i<n;i++)k.add('pastry',f(),T(Q[i][0],Q[i][1],Q[i][2],Q[i][3],Q[i][4]));k.add('clay',vessel(.025,.016,.6),T(.066,.002,.052));k.liquid(sauce([.10,.20,.024],[.36,.06,.014],1.1),.0225,.0155,.066,.052);k.sprig(-.030,.008,.056,.022);k.top=.040;k.radius=.09;},
  ceviche(k,o){k.bowl(o.bowl||'celadon',.092,.044,{foot:.5});k.liquid(mat(o.c||[.86,.82,.68],(o.c||[.86,.82,.68]).map(v=>v*.85),[30,.05,1.,50],.14,.8,3),.086,.031);k.heap('fishw',28,.056,.026,1,{y:.028,t:.8,f:()=>slab(.0102,.0150,.0092,6,.08)});if(o.prawn)for(let i=0;i<5;i++)k.add('prawn',prawnM(.044),T(cos(i*1.25)*.036,.054,sin(i*1.25)*.036,i*2));
    const on=[];for(let i=0;i<16;i++){const a0=k.q(),x=(k.r()-.5)*.062,z=(k.r()-.5)*.062;on.push(tube(t=>{const a=a0+t*2.3;return [x+cos(a)*.0155,.052+.006*sin(t*PI)+k.r()*0,z+sin(a)*.0155];},[.0020,.0011],14,6));}k.add('onionR',Mesh.join(on));k.rings('chilli',10,.044,.058,.0034);k.chop('herb',40,.052,.040,.0042,.020);
    if(o.corn){for(let i=0;i<20;i++)k.add('corn',lump(.0058,.0052,.0048,.05,i,9,7),T(.062+cos(i*2.4)*.013,.040+(i%4)*.0022,-.034+sin(i*2.4)*.013));k.slices('carrot',3,-.058,.030,{w:.016,h:.005,d:.013,dx:.018,y:.036});}if(o.coco)k.scatter(12,.030,(x,z)=>k.add('coco',Mesh.box(0,0,0,.012,.0009,.0036),T(x-.020,.056+k.r()*.004,z-.016,k.q(),k.r()-.5,k.r()-.5)));k.lemon(.050,.050,.034,.0165,'lime',0,.45);k.top=.062;k.radius=.080;},
  shakshuka(k,o){k.pan(.112,.022);k.add(sauce([.56,.060,.014],[.40,.030,.008],.9),Mesh.grid(56,16,(u,v)=>{const a=-u*TAU,r=.105*v;return [cos(a)*r,.0145+.0018*sin(a*4+v*9)*sin(v*11),sin(a)*r];}));[[-.040,-.024],[.036,-.036],[.044,.030],[-.022,.044]].forEach(([x,z])=>k.fried(x,.0145,z,.031));k.chop('herb',60,.092,.018,.0046);k.chop('feta',26,.085,.018,.0056);k.scatter(14,.09,(x,z)=>k.add('chilli',chunk(.0082,.0030,.0050,.6,.1,k.q(),12,6),T(x,.0175,z,k.q())));k.naan(.104,.012,-.078,.5,-.3,.046,.036);k.top=.022;k.radius=.115;},
  open(k,o){k.board();const y=.013;[-.052,.040].forEach((x,j)=>{const M=(a,b,c,d=0,e=0,f=0)=>m4.mul(T(x,y,.004,.18-.1*j),T(a,b,c,d,e,f));k.add('rye',chunk(.036,.0055,.046,.22,.02,j,30,8),M(0,.0055,0));k.add('lettuce',leafM(.074,.034,.2,.15),M(0,.011,0,1.5));if(j){for(let i=0;i<11;i++)k.add('prawn',prawnM(.030),M((k.r()-.5)*.040,.0165+k.r()*.004,(i/10-.5)*.066,k.q()));k.add('cream',lump(.012,.006,.012,.1,1),M(.002,.022,.004));k.sprig(x+.004,y+.028,.004,.020);k.lemon(x-.012,y+.028,-.016,.0125,'lemon',0,.45);}
      else{for(let i=0;i<5;i++)k.add('pink',Mesh.grid(20,8,(u,v)=>[(u-.5)*.056,.006*sin(u*9+i)+.0035*sin(v*6),(v-.5)*.024]),M(0,.0165+i*.0012,(i/4-.5)*.056,k.r()*.4));k.egg(x+.004,y+.030,-.012,.0135,.6,.2);k.rings('onionR',5,.018,y+.028,.0082,0,x,.022);k.chop('herb',16,.030,y+.027,.0032,0,x,.006);}});k.top=y+.034;k.radius=.12;},
  meatballs(k,o){k.add('cream',lump(.042,.018,.036,.09,2,34,16),T(-.044,.006,-.026));k.pool(sauce([.42,.24,.10],[.30,.15,.055],.15),.070,.0042,.018,.024,.05);for(let i=0;i<8;i++){const a=i*2.4,r=.036*sqrt(i/8);k.add(o.m||'beef',lump(.0148,.0138,.0148,.07,i*2,22,14),T(.022+cos(a)*r,.016+(i<2?.018:0),.026+sin(a)*r));}k.add(sauce([.42,.24,.10],[.30,.15,.055],.1),lump(.030,.004,.026,.2,3),T(.022,.030,.022));k.heap('berry',22,.019,.009,.0050,{x:.062,z:-.034,ry:1,amp:0});for(let i=0;i<5;i++)k.lemon(-.070+i*.010,.012+i*.0010,.046+i*.005,.0125,'cuke',0,.6);k.chop('herb',26,.052,.030,.0032);k.top=.034;k.radius=.085;},
  parcels(k,o){if(o.dome)k.add(o.dome,lump(.040,.026,.036,.04,2,34,16),T(-.046,.012,-.034));const n=o.n||6;for(let i=0;i<n;i++){const row=i<4?0:1,x=(row?-.020:-.040)+(row?i-4:i)*.0275;k.add(o.m||'leaf',Mesh.xf(chunk((o.L||.052)*.5,(o.w||.0118)*.92,o.w||.0118,.78,.05,i*2,30,20),T(x+.010,.013+row*.020,.026+row*.002,1.42+k.r()*.12)));}
    if(o.sauce)k.pool(sauce(...o.sauce),.066,.0035,.010,.026,.06);if(o.cream)k.add('cream',lump(.019,.0085,.018,.1,1,24,12),T(.046,.010,-.040));if(o.root)k.scatter(5,.024,(x,z)=>k.add(o.root,chunk(.0150,.0100,.0110,.5,.08,k.q()),T(x+.046,.012,z-.042,k.q())));if(o.lemon!==0)k.wedge(.070,.006,.048,.0150,'lemon',2);k.chop('herb',16,.040,.036,.0032);k.top=.040;k.radius=.085;},
  mezze(k){k.naan(.0,.003,-.006,.4,0,.050,.040);k.naan(.018,.008,-.014,1.3,.06,.048,.038);const b=[[[.84,.66,.40],'chick',5],[[.10,.24,.030],'tomato',7],[[.36,.018,.070],'nut',5],[[.90,.87,.78],'herb',8],[[.46,.075,.020],'olive',6]];b.forEach(([c,t,n],i)=>{const a=i/5*TAU+1.1,x=cos(a)*.082,z=sin(a)*.078;k.add(i%2?'china':'blue',vessel(.034,.018,.6),T(x,.002,z));k.add(sauce(c,c.map(v=>v*.62),i===1?1.8:.5),Mesh.grid(36,10,(u,v)=>{const q=-u*TAU,r=.0312*v;return [cos(q)*r,.0175+.0030*sin(v*8+u*6.28)*(1-v*.5),sin(q)*r];}),T(x,0,z));k.scatter(n,.019,(px,pz)=>k.add(t,lump(.0040,.0036,.0040,.1,k.q(),9,7),T(x+px,.0215,z+pz)));});k.top=.020;k.radius=.120;},
  curry(k,o){k.add(o.pot||'brass',vessel(.066,.036,.62),T(.028,.004,.020));k.liquid(sauce(o.c,o.d,.30),.0635,.032,.028,.020);k.scatter(7,.042,(x,z)=>k.add(o.meat||'chicken',chunk(.0118,.0082,.0100,.6,.16,k.q()),T(x+.028,.0345,z+.020,k.q(),(k.r()-.5)*.5)));if(o.cream)k.add('cream',tube(t=>{const a=t*TAU*1.6,r=.008+.028*t;return [.028+cos(a)*r,.0338,.020+sin(a)*r];},t=>[.0022*(1-t*.6),.0010],50,6));k.chop('herb',20,.040,.036,.0038,0,.028,.020);if(o.chilli)k.rings('chilli',6,.036,.038,.0032,0,.028,.020);
    k.naan(-.062,.004,.010,.9,0,.056,.044);k.naan(-.052,.010,-.006,.3,.10,.054,.042);if(o.rice)k.grains(o.rice,{R:[.036,.028,.034],n:900,at:[-.020,.002,-.066]});k.top=.038;k.flagAt=[.028,.020];k.radius=.095;},
  poutine(k){k.fries(0,.004,.062,.034,110,'chip',.056);k.heap('feta',22,.056,.034,.0092,{y:.010,ry:.8});k.add(sauce([.24,.095,.026],[.14,.046,.012],.12),Mesh.grid(80,18,(u,v)=>{const a=-u*TAU,r=.056*v*(1+.30*sin(a*5+1)*v+.18*sin(a*8)*v);return [cos(a)*r,.0545*(1-v*v*.62)+.0045*sin(a*6+v*9)*v,.004+sin(a)*r];}));k.heap('feta',12,.044,.020,.0088,{y:.034,ry:.8});k.chop('herb',22,.050,.016,.0032,.036);k.top=.048;k.radius=.085;},
  roast(k,o){k.pool(sauce([.17,.070,.024],[.10,.034,.012],.08),.080,.0030,.004,.010,.05);for(let i=0;i<4;i++){k.add('pink',cake(.034,.0042,0,.04,i,.026,40),T(-.030+i*.019,.007+i*.0040,.036-i*.004,.2,-.30));k.add('beef',torus(.034,.0024,44,8,1.2),m4.mul(T(-.030+i*.019,.009+i*.0040,.036-i*.004,.2,-.30),m4.trs([0,0,0],[0,0,0],[1,1,.78])));}
    k.add('fry',Mesh.grid(54,18,(u,v)=>{const a=-u*TAU,r=mix(.010,.040,pow(v,.8))*(1+.05*sin(a*5+1)),y=.006+.034*pow(v,2.2)*(1+.14*sin(a*3+2)+.08*sin(a*7));return [cos(a)*r,y,sin(a)*r];}),T(.052,.003,-.034));k.add('fry',Mesh.grid(54,12,(u,v)=>{const a=-u*TAU,r=mix(.041,.034,v)*(1+.05*sin(a*5+1)),y=mix(.040*(1+.14*sin(a*3+2)+.08*sin(a*7)),.004,v);return [cos(a)*r,y,sin(a)*r];}),T(.052,.003,-.034));k.liquid(sauce([.17,.070,.024],[.10,.034,.012],.08),.027,.024,.052,-.034);
    k.scatter(6,.032,(x,z)=>k.add('fry',lump(.0175,.0145,.0155,.12,k.q(),22,12),T(x-.048,.016+k.r()*.008,z-.040,k.q())));for(let i=0;i<4;i++)k.add('carrot',tube(t=>[(t-.5)*.052,0,0],t=>.0072*(1-.6*t),12,10),T(-.076+i*.006,.010+i*.003,.020+i*.012,.7));k.scatter(34,.022,(x,z,i)=>k.add('pea',lump(.0044,.0044,.0044,0,0,9,7),T(x+.074,.0060+(i%3)*.0033,z+.036)));k.sprig(.0,.034,.028,.018);k.top=.030;k.radius=.1;},
  pavlova(k){k.add('meringue',Mesh.grid(80,18,(u,v)=>{const a=-u*TAU,b=v,r=.074*(b<.7?1:sqrt(max(0,1-pow((b-.7)/.3,2)*.55)))*(1+.012*sin(a*13+b*5)+.012*sin(a*5-b*9)+.008*sin(a*23+b*3));return b<.7?[cos(a)*r*(1-.06*b),.036*b/.7,sin(a)*r*(1-.06*b)]:[cos(a)*r*(1-(b-.7)/.3),.036+.004*sin((b-.7)*20),sin(a)*r*(1-(b-.7)/.3)];}));k.add('cream',Mesh.grid(60,12,(u,v)=>{const a=-u*TAU,r=.060*v*(1+.06*sin(a*6)+.03*sin(a*11));return [cos(a)*r,.037+.016*pow(max(0,1-v*v),.6)+.0012*sin(a*5+v*7)*v,sin(a)*r];}));
    k.scatter(7,.044,(x,z,i)=>k.lemon(x,.049+.004*(1-i/7),z,.0135,'kiwi',i,(k.r()-.5)*.5));k.scatter(12,.046,(x,z,i)=>k.add('berry',lump(.0085,.0095,.0085,.05,i,16,12),T(x*cos(1)-z*sin(1),.056,x*sin(1)+z*cos(1),k.q(),.4)));k.sprig(.004,.062,.004,.018);k.top=.060;k.radius=.08;},
  gnocchi(k,o){k.bowl('china',.094,.036,{foot:.56,band:o.band});k.heap('dough',90,.070,.026,.0078,{y:.018,ry:.8,amp:.14});k.pool(sauce([.88,.76,.52],[.80,.64,.38],.2),.060,.006,0,0);k.heap('pork',34,.054,.018,.0052,{y:.034,ry:.6});k.heap(o.topping||'feta',26,.050,.020,.0052,{y:.034});k.chop('herb',34,.060,.034,.0034,.018);k.top=.056;k.radius=.08;},
  pancakes(k,o){for(let i=0;i<4;i++)k.add(o.m||'fry',cake(.052,.0088,.18,.045,i*2,.048),T(-.012+i*.010,.003+i*.0088,.004-i*.004,i,.02*i));k.add('cream',lump(.023,.0125,.022,.10,2,28,14),T(.018,.042,-.006));k.chop('scal',24,.040,.044,.0036);if(o.bacon)k.heap('pork',18,.026,.008,.0062,{x:-.052,z:.046});if(o.greens)k.heap('cabbage',18,.026,.010,.0110,{x:.058,z:-.040,ry:.3});k.top=.052;k.radius=.075;},
  ham(k,o){k.board();const y=.013;for(let i=0;i<9;i++){const a=i/9*TAU*.8;k.add(i%3===2?mat([.90,.76,.66],[.60,.10,.08],[24,.2,.6,1],.35,.9):'pink',Mesh.grid(24,10,(u,v)=>[(u-.5)*.070,.0065+.0070*sin(u*7+i*2)+.0035*sin(v*7+i),(v-.5)*.036]),T(-.026+cos(a)*.030,y+i*.0009,sin(a)*.034,k.q()));}for(let i=0;i<4;i++)k.add('cheese',slab(.0140,.0225,.0140,9,.02),T(.076,y+(i>2?.0220:0),-.044+(i>2?1:i)*.031,.3*i));if(o.beans)k.heap(o.beans,40,.030,.012,.0062,{x:.066,z:.040,y,ry:.6});for(let i=0;i<7;i++)k.add('olive',lump(.0074,.0066,.0066,.02,i,14,10),T(-.092+cos(i*2.4)*.017,y+.007,.050+sin(i*2.4)*.013));k.sprig(-.020,y+.022,.0,.022);k.top=y+.024;k.radius=.12;},
};

/* ---------- who eats what ---------- */
const W=[.92,.88,.80],Y=[.92,.62,.16],O=[.84,.26,.050],RB=[.62,.30,.14];
const rice=(c,o)=>['rice',{c,...o}],fish=o=>['fish',o||{}];
const MENU={
JP:['noodle',{soup:[[.70,.49,.26],[.86,.62,.30]],chashu:1,egg:1,nori:1,naruto:1}],IT:['pizza',{}],VA:['pasta',{}],FR:['grill',{cut:'steak',fries:1,greens:'lettuce'}],GB:['roast',{}],US:['burger',{}],MX:['tacos',{}],ES:['paella',{}],IN:['curry',{c:[.72,.22,.035],d:[.58,.13,.018],cream:1,rice:W}],
CN:['grill',{cut:'slices',meat:'lacquer',pancake:1,cuke:1,dip:[[.050,.016,.010],[.14,.04,.02]]}],KR:['stew',{pot:'blackb',c:[.50,.040,.010],d:[.34,.020,.006],in:[['pork',5],['onion',4]],tofu:1,scal:18,chilli:1}],KP:['noodle',{bowl:'brass',band:'brass',n:'noodleD',r:.0012,soup:[[.60,.52,.36],[.70,.62,.42]],egg:1,meat:'lamb',lime:0}],TH:rice(W,{meat:'pork',nm:12,egg:'fried',lemon:'lime',cuke:1,herb:60}),VN:['noodle',{n:'noodleW',r:.0014,soup:[[.52,.32,.12],[.66,.44,.18]],meat:'pink',greens:1,chilli:1,lime:1,scal:34}],TW:['noodle',{soup:[[.28,.080,.020],[.52,.17,.04]],meat:'beef',greens:1,scal:30}],
ET:['injera',{}],ER:['injera',{}],SS:['injera',{}],SD:['stew',{c:[.34,.17,.060],d:[.24,.10,.032],in:[['bean',34,'s'],['onion',4]],bread:'flat',egg:1,pot:'clay'}],TR:['skewers',{meat:'seared',alt:['tomato','lettuce'],dip:1}],GR:['skewers',{meat:'chicken',alt:['onion','lettuce'],fries:1,dip:1}],
MA:['couscous',{}],DZ:['couscous',{}],TN:['couscous',{meat:'chicken'}],LY:['couscous',{}],EG:rice([.62,.40,.20],{beans:'bean',nb:60,nuts:0,meat:0,veg:['chick','nut'],sauce:[[.56,.06,.014],[.40,.03,.008]]}),
PL:['dumplings',{m:'dough',butter:1,onion:1,n:8}],UA:['stew',{c:[.42,.014,.040],d:[.28,.008,.024],in:[['beet',9],['potato',5]],cream:1,bread:'bread',band:'blue'}],RU:['dumplings',{m:'dough',cream:1,n:10,s:.0195}],GE:['pizza',{kind:'boat'}],NP:['dumplings',{steamer:1,dip:1,f:'bao'}],MN:['dumplings',{steamer:1,f:'bao'}],BT:['stew',{c:[.80,.62,.30],d:[.70,.48,.18],in:[['chilli',9],['feta',7]],pot:'wood'}],SI:['dumplings',{m:'dough',butter:1,n:6,s:.027}],
AT:['schnitzel',{}],DE:['schnitzel',{fries:1}],CH:['fondue',{}],BE:['mussels',{}],DK:['open',{}],SE:['meatballs',{}],NO:['stew',{c:[.62,.50,.28],d:[.52,.38,.18],in:[['lamb',7],['cabbage',9]]}],FI:['stew',{c:[.86,.72,.50],d:[.80,.62,.38],in:[['salmon',8],['potato',7]],herb:60,bread:'rye'}],IS:['stew',{c:[.44,.27,.10],d:[.34,.18,.06],in:[['lamb',6],['potato',5],['carrot',5]]}],IE:['stew',{c:[.32,.16,.060],d:[.22,.09,.030],in:[['lamb',6],['potato',6],['carrot',6]],bread:'bread'}],
HU:['stew',{c:[.46,.060,.014],d:[.30,.032,.008],in:[['beef',8],['potato',5],['carrot',4]],pot:'iron',bread:'bread'}],CZ:['grill',{cut:'slices',meat:'lamb',n:5,sauce:[[.80,.52,.20],[.70,.40,.13]],mash:'dough',berry:1}],SK:['gnocchi',{}],LI:['gnocchi',{topping:'cheese'}],LT:['parcels',{m:'dough',n:4,L:.074,w:.0185,cream:1,lemon:0,sauce:[[.72,.42,.10],[.40,.12,.03]]}],LV:['stew',{c:[.46,.34,.17],d:[.34,.23,.10],in:[['beanW',36,'s'],['pork',7]],pot:'clay',bread:'rye'}],EE:['grill',{cut:'sausage',n:3,L:.10,w:.013,meat:'raisin',greens:'cabbage',pot:4,berry:1}],BY:['pancakes',{bacon:1}],NL:['grill',{cut:'sausage',n:2,L:.13,w:.0135,meat:'pork',mash:'green',sauce:[[.17,.07,.024],[.10,.034,.012]]}],LU:['grill',{cut:'slices',meat:'pink',n:6,pot:5,peas:1}],
PT:['grill',{cut:'slices',meat:'fishw',n:6,pot:7,greens:'green',lemon:'lemon'}],AD:['pancakes',{bacon:1,greens:1,m:'cabbage'}],MC:['empanadas',{n:5}],SM:['pizza',{pat:2,basil:0,R:.11,scale:30}],MT:['stew',{c:[.42,.10,.026],d:[.30,.06,.014],in:[['pork',9],['pea',26,'s'],['carrot',5]],pot:'clay',bread:'bread'}],
AL:['stew',{c:[.88,.70,.38],d:[.78,.50,.18],in:[['lamb',7]],pot:'clay'}],BG:['pie',{kind:'coil'}],XK:['pancakes',{m:'pastry'}],BA:['grill',{cut:'sausage',salad:1}],HR:['grill',{cut:'chicken',pot:7,meat:'chicken'}],RS:['grill',{cut:'sausage',salad:1,fries:1}],ME:['ham',{}],MK:['stew',{c:[.48,.12,.026],d:[.36,.07,.014],in:[['beanW',42,'s'],['chilli',4]],pot:'clay',bread:'flat'}],RO:['parcels',{m:'cabbage',n:6,dome:'maize',cream:1,lemon:0,sauce:[[.52,.09,.018],[.38,.05,.010]]}],MD:['parcels',{m:'cabbage',n:5,dome:'maize',cream:1,lemon:0}],
CY:['skewers',{meat:'pork',dip:1}],AM:['skewers',{meat:'seared',alt:['tomato','onionR']}],AZ:rice(Y,{meat:'lamb',nuts:1}),IR:['skewers',{rice:[.94,.88,.68],meat:'beef',smooth:1,k:5,n:2}],IQ:fish({leaf:0,cit:'lemon',root:'tomato',chilli:0}),IL:['shakshuka',{}],LB:['mezze',{}],SY:['mezze',{}],JO:rice([.94,.86,.62],{meat:'lamb',legs:1,nuts:1}),PS:rice([.78,.50,.16],{meat:'chicken',legs:1,nuts:1,veg:['plantain','tomato']}),
SA:rice([.90,.58,.20],{meat:'chicken',legs:1,nuts:1,nm:5}),AE:rice([.88,.60,.18],{meat:'lamb',nuts:1}),QA:rice([.86,.52,.16],{meat:'chicken',legs:1,nuts:1}),BH:rice([.88,.56,.14],{meat:'chicken',legs:1}),KW:rice([.92,.66,.24],{meat:'chicken',legs:1,nuts:1}),OM:rice([.86,.62,.26],{meat:'lamb',legs:1,nm:4}),YE:rice([.92,.68,.24],{meat:'lamb',legs:1,nuts:1}),AF:rice([.60,.36,.16],{meat:'lamb',nuts:1,nn:40,veg:['carrot','raisin']}),
UZ:rice([.84,.46,.10],{meat:'lamb',veg:['carrot','chick'],egg:'half'}),TM:rice([.84,.50,.13],{meat:'lamb',veg:['carrot','carrot']}),TJ:rice([.84,.46,.11],{meat:'beef',veg:['carrot','chick']}),KZ:['noodle',{n:'noodleW',r:.0032,soup:[[.60,.46,.24],[.70,.56,.30]],meat:'beef',scal:14}],KG:['noodle',{n:'noodleW',r:.0022,soup:[[.50,.12,.026],[.66,.22,.05]],meat:'beef',chilli:1,greens:1}],
PK:['curry',{c:[.36,.080,.018],d:[.24,.040,.010],meat:'beef',chilli:1}],BD:rice([.90,.62,.22],{meat:'lamb',egg:'half',nuts:1}),LK:['curry',{c:[.70,.36,.050],d:[.56,.24,.028],pot:'clay',rice:W,chilli:1}],MV:fish({m:'fishr',rice:W}),MM:['noodle',{n:'noodleW',r:.0013,soup:[[.60,.38,.12],[.70,.48,.18]],egg:1,lime:1,chilli:1}],LA:['ceviche',{bowl:'wood',c:[.50,.32,.16]}],KH:['curry',{c:[.80,.50,.13],d:[.70,.36,.07],pot:'leaf',meat:'fishw',cream:1,rice:W,chilli:1}],
MY:rice([.94,.91,.84],{egg:'half',cuke:1,nuts:1,nn:12,sauce:[[.40,.030,.010],[.26,.014,.006]],meat:'chicken',nm:2,legs:1,R:.066,H:.040}),SG:['crab',{buns:1}],ID:rice([.62,.28,.085],{egg:'fried',cuke:1,veg:['chilli','pea','carrot'],nm:0}),BN:rice(W,{meat:'chicken',legs:1,nm:3,cuke:1,sauce:[[.40,.030,.010],[.26,.014,.006]],R:.066}),PH:['stew',{c:[.13,.048,.016],d:[.07,.022,.008],in:[['pork',11],['raisin',5,'s']],dome:0,herb:12,scal:10}],TL:fish({cit:'lime',root:'corn'}),
NG:rice([.80,.24,.050],{meat:'chicken',legs:1,nm:3,plantain:1,veg:['pea','carrot']}),GH:rice([.78,.23,.048],{meat:'chicken',legs:1,nm:3,plantain:1}),SN:rice([.76,.28,.075],{meat:'fishw',nm:4,veg:['carrot','green'],lemon:'lime'}),GM:rice([.76,.26,.065],{meat:'beef',veg:['carrot','green']}),LR:rice([.78,.24,.05],{meat:'chicken',veg:['pea','carrot']}),GW:rice([.80,.28,.06],{meat:'fishw',lemon:'lime'}),SL:rice(W,{meat:'green',nm:14,R:.080,sauce:[[.09,.13,.020],[.05,.07,.012]]}),MR:rice([.74,.30,.080],{meat:'fishw',nm:4,veg:['carrot','cabbage'],lemon:'lime'}),ML:['fufu',{b:'feta',c:[.52,.23,.060],d:[.40,.14,.030],meat:'lamb'}],BF:rice([.78,.27,.060],{meat:'chicken',legs:1,nm:3,veg:['cabbage','carrot']}),
CI:['grill',{cut:'chicken',rice:[.92,.84,.62],salad:1}],GN:['grill',{cut:'chicken',rice:W,sauce:[[.80,.58,.16],[.70,.44,.08]],lemon:'lemon'}],TG:['fufu',{c:[.46,.070,.016],d:[.32,.036,.010],meat:'fishw'}],BJ:['fufu',{b:'steam',c:[.50,.075,.018],d:[.34,.040,.010],meat:'fry',tom:1}],NE:['fufu',{b:'brownd',c:[.12,.17,.030],d:[.07,.10,.018]}],CM:['fufu',{b:'plantain',c:[.10,.13,.028],d:[.06,.08,.018],greens:1,meat:'prawn'}],GA:['fufu',{c:[.48,.110,.022],d:[.34,.060,.012],meat:'chicken'}],CG:['fufu',{c:[.52,.13,.026],d:[.38,.07,.014],meat:'chicken',greens:1}],CD:['fufu',{c:[.52,.13,.026],d:[.38,.07,.014],meat:'chicken',greens:1}],CF:['fufu',{c:[.44,.17,.05],d:[.30,.10,.03],meat:'beef'}],TD:['fufu',{b:'brownd',c:[.14,.19,.034],d:[.08,.11,.020],greens:1}],GQ:['stew',{c:[.42,.12,.028],d:[.30,.07,.016],in:[['fishw',7],['corn',18,'s'],['chilli',4]],pot:'clay'}],AO:['fufu',{c:[.56,.13,.024],d:[.40,.07,.012],meat:'chicken'}],ST:['stew',{c:[.40,.13,.030],d:[.26,.08,.018],in:[['fishw',8],['green',7]],pot:'clay'}],
KE:['grill',{cut:'chunks',meat:'jerk',dome:'fufu',greens:'green',salad:1}],TZ:['grill',{cut:'chunks',meat:'jerk',dome:'fufu',greens:'green'}],UG:['fufu',{b:'maize',c:[.52,.23,.07],d:[.38,.14,.036],meat:'beef',greens:1}],RW:['skewers',{meat:'seared',alt:['onionR'],bread:'flat'}],BI:['fufu',{b:'plantain',c:[.36,.14,.05],d:[.24,.08,.03],beans:'bean',meat:'beef'}],MW:['grill',{cut:'slices',meat:'fishg',n:3,dome:'steam',greens:'green',salad:1}],ZM:['grill',{cut:'sausage',L:.040,w:.0060,n:6,meat:'fishg',dome:'steam',greens:'green'}],ZW:['grill',{cut:'chunks',meat:'beef',dome:'steam',greens:'green',sauce:[[.20,.07,.022],[.12,.036,.012]]}],BW:['grill',{cut:'chunks',meat:'lamb',dome:'fufu',greens:'green'}],NA:['grill',{cut:'chunks',meat:'seared',dome:'steam',salad:1}],ZA:['grill',{cut:'sausage',n:2,L:.13,w:.0125,meat:'jerk',dome:'steam',salad:1,sauce:[[.46,.07,.016],[.32,.04,.010]]}],SZ:['fufu',{b:'steam',c:[.30,.14,.05],d:[.20,.08,.03],beans:'bean'}],LS:['fufu',{b:'steam',c:[.24,.11,.04],d:[.15,.06,.02],greens:1}],MZ:['grill',{cut:'chicken',meat:'jerk',fries:1,lemon:'lemon',greens:'green'}],
MG:['stew',{c:[.24,.14,.045],d:[.15,.09,.028],in:[['beef',7],['green',10]],pot:'clay',dome:'steam'}],MU:['curry',{c:[.62,.12,.028],d:[.46,.07,.016],meat:'tomato',pot:'china',chilli:1}],SC:fish({m:'fishr',rice:W}),KM:['crab',{m:'shell',c:[.88,.70,.38]}],DJ:rice([.80,.42,.12],{meat:'lamb'}),SO:rice([.88,.58,.18],{meat:'beef',nm:12,plantain:1,lemon:'lime',veg:['chilli','raisin']}),CV:['stew',{c:[.62,.40,.13],d:[.50,.28,.08],in:[['corn',30,'s'],['beanW',14,'s'],['pork',5],['cabbage',4]],pot:'clay'}],
AR:['grill',{cut:'steak',chimi:1,pot:6,salad:1}],UY:['grill',{cut:'ribs',meat:'seared',chimi:1,salad:1,fries:1}],BR:['stew',{pot:'clay',c:[.040,.020,.016],d:[.020,.010,.008],in:[['beanB',30,'s'],['pork',7]],dome:0,herb:22}],CL:['empanadas',{}],BO:['empanadas',{n:4}],PE:['ceviche',{corn:1}],EC:['ceviche',{prawn:1,c:[.80,.36,.12]}],CO:rice(W,{beans:'bean',nb:16,egg:'fried',avo:1,plantain:1,R:.074,meat:'pork',nm:3}),VE:['discs',{split:1,fill:'beef'}],PY:['pie',{kind:'squares'}],SR:['curry',{c:[.70,.42,.060],d:[.56,.30,.034],pot:'china',meat:'chicken',chilli:1}],GY:['stew',{c:[.060,.022,.012],d:[.030,.010,.006],in:[['beef',10],['chilli',4]],bread:'bread'}],
CA:['poutine',{}],CU:['grill',{cut:'chunks',meat:'pork',n:24,rice:W,rb:1,greens:0,sauce:[[.46,.09,.020],[.32,.05,.012]]}],HT:['grill',{cut:'chunks',meat:'pork',rice:[.10,.060,.035],salad:1,lemon:'lime'}],DO:rice(W,{meat:'pork',nm:7,avo:1,plantain:1,R:.074}),JM:['grill',{cut:'chicken',meat:'jerk',rice:[.60,.36,.26],rb:1,lemon:'lime'}],TT:['discs',{m:'fry',n:2,R:.056,h:.0070,onTop:'chick',salsa:1}],BB:fish({leaf:0,dome:'maize',cit:'lime'}),BS:['crab',{m:'shell',c:[.86,.60,.20]}],GT:['stew',{c:[.24,.075,.022],d:[.14,.036,.011],in:[['chicken',7],['carrot',4],['potato',4]],pot:'clay',bread:'flat'}],SV:['discs',{slaw:1,salsa:1}],HN:['pizza',{pat:2,basil:0,R:.105,scale:30,mince:1}],NI:rice([.44,.24,.15],{beans:'bean',nb:60,egg:'fried',plantain:1}),CR:rice([.46,.26,.17],{beans:'beanB',nb:64,egg:'fried',plantain:1,avo:1}),PA:['stew',{c:[.70,.50,.16],d:[.58,.36,.09],in:[['chicken',6],['corn',14,'s'],['potato',5]],herb:50}],BZ:rice([.56,.34,.24],{beans:'bean',nb:60,meat:'chicken',legs:1,nm:3,plantain:1}),
GD:['stew',{c:[.72,.48,.10],d:[.60,.34,.05],in:[['potato',8],['green',6],['pork',4]],pot:'clay'}],VC:fish({root:'potato',cit:'lime'}),LC:fish({root:'lettuce',cit:'lime'}),DM:['stew',{c:[.10,.18,.032],d:[.055,.11,.020],in:[['shell',4],['green',6]],pot:'clay'}],AG:['fufu',{b:'maize',c:[.15,.075,.026],d:[.08,.036,.014],greens:1,meat:'beef'}],KN:['stew',{c:[.50,.13,.030],d:[.36,.07,.016],in:[['fishw',9],['tomato',5],['potato',4]],pot:'clay'}],
AU:['pie',{}],NZ:['pavlova',{}],FJ:['ceviche',{coco:1,bowl:'husk'}],WS:['ceviche',{coco:1,bowl:'husk'}],TO:['ceviche',{coco:1,bowl:'wood'}],PG:['parcels',{n:5,L:.062,w:.015,root:'plantain'}],VU:['crab',{m:mat([.10,.095,.20],[.42,.12,.060],[34,.5,.9,1],.24,.3),c:[.88,.80,.62]}],SB:fish({coco:1}),KI:fish({coco:1}),MH:fish({coco:1,m:'fishr'}),FM:fish({root:'potato',m:'fishr'}),NR:fish({coco:1}),TV:fish({coco:1,root:'potato'}),PW:['stew',{c:[.80,.68,.40],d:[.70,.54,.26],in:[['chicken',7],['green',8]],herb:20}]
};
const BYCONT={AF:['fufu',{c:[.50,.10,.022],d:[.34,.05,.012],greens:1}],AS:rice(W,{meat:'pork',egg:'fried'}),EU:['stew',{c:[.34,.16,.06],d:[.22,.09,.03],in:[['beef',7],['potato',5],['carrot',5]],bread:'bread'}],NA:['grill',{cut:'chicken',fries:1,lemon:'lime'}],SA:['grill',{cut:'steak',chimi:1,pot:5}],OC:fish({coco:1})};

const SC={grill:1.18,roast:1.12,schnitzel:1.14,fufu:1.16,meatballs:1.16,discs:1.18,pie:1.14,parcels:1.2,empanadas:1.16,poutine:1.18,pasta:1.28,rice:1.08,dumplings:1.04,pancakes:1.25,pavlova:1.12,skewers:1.04},COLD=['ceviche','pavlova','open','ham','mezze'];
/* cook: → {groups:[{m,mat}], rice:[…], top, flagAt, radius} */
function cook(G,country){
  const [f,o]=MENU[country.code]||BYCONT[country.cont]||BYCONT.EU,k=new Kitchen(country.code||'XX');R[f](k,o);
  const groups=[...k.g].map(([mt,ms])=>({mt,m:G.mesh(Mesh.join(ms))}));return {groups,rice:k.rice,top:k.top,flagAt:k.flagAt||[0,0],radius:k.radius,kind:f,sc:SC[f]||1,cold:COLD.includes(f)};
}
function clear(G,d){if(!d)return;for(const g of d.groups){G.gl.deleteVertexArray(g.m.vao);(g.m.bufs||[]).forEach(b=>G.gl.deleteBuffer(b));}}
const known=Object.keys(MENU);

return {known,cook,clear};
})();
/* ===== table ===== */
const $table=(()=>{
/* ============================================================
   TABLE — a bistro table on the plain, a cloche, and tonight's flag
   ============================================================ */
const {HEAD,FSQ,Mesh,m4,v3,TAU,mix,ss,clamp}=$gfx;
const {cook,clear}=$dish;
const VS=`#version 300 es
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec2 aT;
uniform mat4 uVP,uM;uniform int uFx;uniform float uTime,uWind;out vec3 vP,vN;out vec2 vT;flat out float vI;
float h(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
void main(){vec3 p=aP,n=aN;vI=0.;
  if(uFx==1){ // tablecloth skirt
    float k=smoothstep(.0,.62,.74-p.y);float a=atan(p.z,p.x);float w=uWind*k;
    float s=sin(a*7.+uTime*9.)*.5+sin(a*13.-uTime*13.)*.3;vec3 d=vec3(p.x,0.,p.z)/max(length(p.xz),1e-3);
    p+=d*s*.07*w;p+=vec3(0.,.20*w*max(0.,-d.z)*k,.26*w*k*(.7+.3*s));p+=d*sin(a*5.+uTime*1.3)*.006*k;n=normalize(n+d*s*.3*w);}
  else if(uFx==2){ // flag on a toothpick
    float x=aT.x;float w=uTime*4.2;float a=.016*x;float ph=x*6.2-w+aT.y*.6;p.z+=sin(ph)*a+uWind*0.;p.y+=sin(ph*.7+1.)*a*.25-x*x*.004;n=normalize(vec3(-cos(ph)*a*6.2/.105,0.,1.));}
  vec4 w=uM*vec4(p,1.);vP=w.xyz;vN=mat3(uM)*n;vT=aT;gl_Position=uVP*w;}`;
const ENV=`vec3 skyT(vec3 d){float y=max(d.y,0.);float m=max(dot(d,uSun),0.);vec3 z=vec3(.016,.034,.088),h=mix(vec3(.115,.095,.135),vec3(.80,.30,.12),pow(m,2.4));vec3 c=mix(h,z,1.-exp(-y*4.6));c+=vec3(1.5,.62,.22)*pow(m,14.)*.75;return c;}
float box(vec3 d,vec3 c,vec3 x,vec3 y,vec2 s,float b){float k=dot(d,c);if(k<=0.)return 0.;vec3 p=d/k;vec2 q=abs(vec2(dot(p,x),dot(p,y)))-s;return smoothstep(b,-b,max(q.x,q.y));}
vec3 env(vec3 d,float ro){float b=.03+ro*.7;vec3 c=d.y>0.?skyT(d):mix(vec3(.115,.095,.135)*.8,vec3(.035,.028,.022),smoothstep(0.,-.25,d.y));
  // the mushroom cloud, as polished silver sees it
  vec2 q=vec2(atan(d.x,-d.z),d.y);float cap=smoothstep(.13+b,.0,length((q-vec2(0.,uCloudH))*vec2(.62,1.)));float st=smoothstep(.07+b,.0,abs(q.x))*step(0.,q.y)*step(q.y,uCloudH);
  c+=uGlowC*(cap+st*.35)*step(d.z,.2);
  c+=uKeyC*box(d,normalize(vec3(-.55,.72,.62)),normalize(vec3(.75,0.,.66)),normalize(vec3(-.45,.65,-.52)),vec2(.42,.26),b)*2.6;
  c+=vec3(.45,.62,1.)*box(d,normalize(vec3(.92,.30,.35)),normalize(vec3(-.35,0.,.92)),vec3(0.,1.,0.),vec2(.10,.75),b)*.55*(.25+length(uKeyC)*.5);
  return c;}
`;
const FS=HEAD+`in vec3 vP,vN;in vec2 vT;flat in float vI;out vec4 o;
uniform vec3 uCam,uCol,uEm,uSun,uKey,uKeyC,uGlowC,uPl;uniform vec4 uMat;uniform int uId;uniform sampler2D tA;uniform float uTime,uLift,uCloudH,uSteamY,uDish;
//MAPS
//ENV
vec3 lit(vec3 p,vec3 n,vec3 v,vec3 al,float me,float ro,float sss){float sp=mix(.06,1.,smoothstep(.50,.08,length(p.xz-uPl.xz-vec2(0.,.02))));vec3 f0=mix(vec3(.04),al,me);float nv=max(dot(n,v),0.),fr=pow(1.-nv,5.);vec3 r=reflect(-v,n);
  vec3 amb=(mix(vec3(.05,.040,.035),vec3(.13,.15,.25),n.y*.5+.5)+uGlowC*.10*max(-n.z*.6+.4,0.));
  vec3 kl=normalize(uKey-p);float kd=mix(max(dot(n,kl),0.),max(dot(n,kl)*.6+.4,0.),sss);float sd=max(dot(n,uSun),0.);vec3 gl=normalize(vec3(0.,.42,-1.));float gd=max(dot(n,gl)*.75+.25,0.);
  vec3 D=al*(1.-me)*(amb+uKeyC*kd*.98*sp+vec3(1.4,.62,.28)*sd*.9+uGlowC*gd*.34);
  vec3 h=normalize(kl+v);float a=ro*ro+.002,nh=max(dot(n,h),0.),k=nh*nh*(a*a-1.)+1.;vec3 S=uKeyC*sp*max(dot(n,kl),0.)*min(a*a/(PI*k*k),60.)*.22*mix(vec3(.04),al,me);
  return D+S+env(r,ro)*(f0+(max(vec3(1.-ro),f0)-f0)*fr);}
void main(){vec3 n=normalize(vN),v=normalize(uCam-vP);if(!gl_FrontFacing)n=-n;vec3 c;float a=1.;vec3 al=uCol;
  float pr=length(vP.xz-uPl.xz);
  if(uId==1){ // linen
    float w=.5+.5*sin(vP.x*2600.)*sin(vP.z*2600.);al=vec3(.70,.66,.60)*(.93+.07*w);float top=step(.735,vP.y);
    float ao=mix(1.,smoothstep(.10,.185,pr)*.62+.38,top);ao*=mix(1.,mix(.45,1.,smoothstep(.10,.15,pr)),top);
    float bl=smoothstep(.034,.05,length(vP.xz-vec2(.235,-.10)))*.35+.65,b2=smoothstep(.03,.05,length(vP.xz-vec2(-.24,-.16)))*.4+.6;ao*=mix(1.,bl*b2,top);
    vec3 cl=vec3(-.24,.93,-.16)-vP;float cd=dot(cl,cl);c=lit(vP,n,v,al,0.,.85,.35)*ao;c+=al*vec3(1.,.50,.16)*.030/(.012+cd)*max(dot(n,normalize(cl))*.8+.2,0.)*uEm.x;
    c*=mix(1.,.45+.55*smoothstep(.0,.72,vP.y),1.-top);}
  else if(uId==2){c=lit(vP,n,v,vec3(.93,.92,.90),1.,uMat.y,0.);vec3 rr=reflect(-v,n); // silver over linen
    if(rr.y<.02){float t=(vP.y-.738)/max(-rr.y,.02);vec2 h=vP.xz+rr.xz*t;float R=length(h),e=smoothstep(.64,.58,R);float sp=mix(.12,1.,smoothstep(.60,.10,length(h-uPl.xz)));vec3 L=vec3(.80,.77,.72)*(uKeyC*.86*sp+vec3(.12,.13,.21)+uGlowC*.14*smoothstep(.5,-.5,h.y)+vec3(.9,.42,.2)*.12);c=mix(c,L*.92*(.55+.45*smoothstep(0.,.05,t)),e*smoothstep(.02,-.04,rr.y));}}
  else if(uId==3){ // porcelain
    al=vec3(.86,.85,.82);float rr=pr;float ring=smoothstep(.0012,.0004,abs(rr-.128))+smoothstep(.0022,.0014,abs(rr-.1325));al=mix(al,vec3(.55,.36,.08),clamp(ring,0.,1.));vec3 oo=(vP-uPl-vec3(0.,.0065,0.))/max(uDish,.5);float ao=occ(oo);c=lit(vP,n,v,al,0.,.12,.2)*mix(1.,(.34+.66*shad(oo+n*.001,.012))*ao,step(.5,uDish));}
  else if(uId==5){vec4 t=texture(tA,vec2(vT.x,1.-vT.y));al=pow(t.rgb,vec3(2.2));c=lit(vP,n,v,al*.92,0.,.7,.6);c+=al*uKeyC*.16;}
  else if(uId==6){ // glass
    float fr=pow(1.-max(dot(n,v),0.),3.);vec3 r=reflect(-v,n);c=env(r,.02)*(.06+.94*fr);a=.05+fr*.5;o=vec4(c,a);return;}
  else if(uId==7){float fr=pow(1.-max(dot(n,v),0.),4.);c=mix(vec3(.16,.006,.012)*(uGlowC*.8+uKeyC*.7+.3),env(reflect(-v,n),.05),fr*.6+.04);o=vec4(c,.94);return;}
  else if(uId==8){ // flame
    float y=vT.y;c=mix(vec3(.25,.35,1.)*.6,mix(vec3(1.,.78,.36)*7.,vec3(1.,.42,.10)*3.,smoothstep(.45,1.,y)),smoothstep(.02,.22,y))*pow(max(dot(n,v),0.),1.4)*uEm.x;o=vec4(c,0.);return;}
  else c=lit(vP,n,v,al,uMat.x,uMat.y,uMat.w)+uEm;
  o=vec4(max(c,0.),a);}`;
const SMV=HEAD+`uniform mat4 uVP;uniform vec3 uO,uR,uU;uniform float uT,uN,uAmt;out vec2 vT;out float vA,vS;
void main(){float i=float(gl_InstanceID);vec3 r=h13(i+3.);float life=2.6+r.x*1.8;float k=fract(uT/life+r.y);vec3 p=uO+vec3((r.x-.5)*.09,0.,(r.z-.5)*.09)*(1.+k*1.4);p.y+=k*.34;p.x+=sin(k*5.+i)*.02*k+.03*k*k;
 vec2 c=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;float an=i*1.7+k*1.5;c=mat2(cos(an),-sin(an),sin(an),cos(an))*c;float s=.035+.10*k;vT=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;vS=i;vA=smoothstep(0.,.18,k)*pow(1.-k,1.6)*uAmt;gl_Position=uVP*vec4(p+(uR*c.x+uU*c.y)*s,1.);}`;
const SMF=HEAD+`in vec2 vT;in float vA,vS;out vec4 o;uniform vec3 uC;void main(){float r=length(vT);float n=fbm(vT*1.6+vS*3.1);float a=smoothstep(1.,.1,r)*smoothstep(.25,.75,n)*vA*.20;o=vec4(uC*a,a);}`;
/* ---------- tonight's food ---------- */
const DV=`#version 300 es
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec2 aT;
uniform mat4 uVP,uM;uniform int uFx;uniform vec3 uR,uAt;uniform vec4 uGr;out vec3 vP,vN,vO;out vec2 vT;flat out float vI;
float h(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
void main(){vec3 p=aP,n=aN;vI=0.;
  if(uFx==3){float i=float(gl_InstanceID);vI=i;float y=1.-(i+.5)/uGr.x*1.02;float r=sqrt(max(0.,1.-y*y)),f=i*2.39996323;vec3 d=normalize(vec3(r*cos(f),max(y,-.02),r*sin(f))+uGr.z*(vec3(h(i),h(i+7.),h(i+13.))-.5));
    vec3 c=d*uR*(1.+.07*(h(i*1.7)-.5));vec3 nn=normalize(d/uR);
    vec3 t=normalize(cross(nn,normalize(vec3(h(i+3.)-.5,h(i+5.)-.5,h(i+9.)-.5))+1e-3));vec3 b=cross(nn,t);float s=(.82+.4*h(i*2.3))*uGr.y;
    t=normalize(t+nn*(h(i+21.)-.5)*.8);b=normalize(cross(nn,t));vec3 u=cross(t,b);
    p=uAt+c+(t*aP.y+b*aP.x+u*aP.z)*s;n=t*aN.y+b*aN.x+u*aN.z;}
  vO=p;vec4 w=uM*vec4(p,1.);vP=w.xyz;vN=mat3(uM)*n;vT=aT;gl_Position=uVP*w;}`;
const MAPS=`uniform sampler2D tH,tS;uniform mat4 uSh;
float occ(vec3 o){vec2 u=o.xz/.34+.5;if(any(lessThan(u,vec2(0.)))||any(greaterThan(u,vec2(1.))))return 1.;vec4 t=texture(tH,u);return t.g*mix(1.,.34,smoothstep(.001,.024,t.r-o.y));}
float shad(vec3 o,float sp){vec4 q=uSh*vec4(o,1.);vec2 u=q.xy*.5+.5;if(any(lessThan(u,vec2(0.)))||any(greaterThan(u,vec2(1.))))return 1.;float s=0.,a=ign(gl_FragCoord.xy)*6.283;for(int i=0;i<8;i++){float f=float(i),r=sqrt((f+.5)/8.)*sp;s+=step(texture(tS,u+vec2(cos(a+f*2.4),sin(a+f*2.4))*r).r,q.z+.0016);}return s/8.;}
`;
const DF=HEAD+`in vec3 vP,vN,vO;in vec2 vT;flat in float vI;out vec4 o;
uniform vec3 uCam,uSun,uKey,uKeyC,uGlowC,uPl,uC,uD,uE,uRS;uniform vec4 uNm;uniform int uPt,uFx;uniform sampler3D tN;uniform float uCloudH;
//ENV
//MAPS
float nz(vec3 p){return texture(tN,p).r;}
void main(){vec3 v=normalize(uCam-vP),n=normalize(vN);if(dot(n,v)<0.)n=-n;vec3 q=vO*uNm.x;float a=nz(q),b=texture(tN,q*.31+.37).a;
  vec3 al=mix(uC,uD,smoothstep(.22,.78,mix(a,b,.55)));float ro=uRS.x,ss=uRS.y,wet=uNm.z,bp=uNm.y,wt=uNm.w;
  if(uFx==3){float r=h11(vI*1.31);al=uC*mix(vec3(.88,.84,.78),vec3(1.14,1.11,1.06),r);al=mix(al,uC*vec3(.95,.62,.30),step(.90,h11(vI*3.1))*uE.x);}
  if(uPt==1){vec2 g=vec2(vO.x*.86+vO.z*.5,0.);float s=smoothstep(.55,.95,sin(g.x*wt*3.2)*.5+.5+.25*(b-.5));al=mix(al,vec3(.020,.009,.006),s*smoothstep(-.2,.6,n.y)*.86);bp*=1.+s;}
  else if(uPt==2){float s=texture(tN,vO*wt*.62+.11).g;float k=smoothstep(.62,.80,s+.10*(a-.5));al=mix(al,vec3(.17,.075,.024),k*.80*smoothstep(-.3,.5,n.y));al*=.88+.24*b;}
  else if(uPt==3){vec2 p=vO.xz*wt*3.;vec2 i=floor(p),f=fract(p);float d=9.,m=0.;for(int x=-1;x<2;x++)for(int y=-1;y<2;y++){vec2 g=vec2(x,y),w=vec2(h21(i+g),h21(i+g+37.));float r=.10+.30*h21(i+g+91.)*h21(i+g+17.);float e=length(g+w-f)-r;if(e<d){d=e;m=r;}}
    float ring=smoothstep(.0,-.05,d);al=mix(al,uD*1.25,ring*.65);n=normalize(n+vec3(dFdx(d),0.,dFdy(d))*0.);al*=1.+.45*smoothstep(-.10,-.02,d)*ring;ss=.7;}
  else if(uPt==4){vec2 p=(vT-vec2(0.,0.));float r=min(1.,p.y/.8),an=p.x*6.2832;float sp=sin(r*17.+an*1.0+b*3.);al=mix(uC,uD,smoothstep(-.1,.7,sp)*smoothstep(.12,.3,r));al=mix(al,uC*.42,smoothstep(.90,1.,r));}
  else if(uPt==5){float r=vT.y/.8,an=vT.x*6.2832;if(vT.y<.8){float seg=smoothstep(.06,.02,abs(fract(an*8./6.2832)-.5)*r*1.4+.0*r);al=mix(uC*.95,uD*1.02,max(seg,smoothstep(.10,.05,r)));al=mix(al,uD,smoothstep(.82,.88,r));al=mix(al,uC*.80,smoothstep(.93,.97,r));al*=.9+.25*a;ss=1.;wet=.7;}else al=uC*.8;}
  else if(uPt==6){float r=vT.y/.86;vec3 p=vO*wt;float m=texture(tN,p*.42).a+.30*(texture(tN,p*1.1).r-.5);float ch=smoothstep(.40,.54,m);vec3 sc=uE*(.75+.5*a);vec3 cz=mix(vec3(.90,.74,.44),vec3(.86,.52,.16),smoothstep(.50,.80,texture(tN,p*1.7+.2).g));cz=mix(cz,vec3(.30,.11,.025),smoothstep(.74,.86,texture(tN,p*2.3+.6).g));
    vec3 top=mix(sc,cz,ch);float cr=smoothstep(.83,.90,r+.03*(b-.5));vec3 ct=mix(uC,uD,smoothstep(.3,.8,b));ct=mix(ct,vec3(.060,.026,.012),smoothstep(.62,.78,texture(tN,vO*31.).g)*.85);al=mix(top,ct,cr);wet=mix(mix(.9,.45,ch),.05,cr);ro=mix(.26,.65,cr);bp=mix(.8,.5,cr);n=normalize(n+(1.-cr)*vec3(dFdx(ch),0.,dFdy(ch))*0.);}
  else if(uPt==7){vec2 p=vO.xz*wt;vec2 i=floor(p),f=fract(p);float d=9.;for(int x=-1;x<2;x++)for(int y=-1;y<2;y++){vec2 g=vec2(x,y),w=.2+.6*vec2(h21(i+g),h21(i+g+37.));d=min(d,length(g+w-f)/(0.6+.7*h21(i+g+5.)));}float e=smoothstep(.34,.16,d);al*=mix(1.,.56,e);al*=.86+.3*b;n=normalize(n+vec3(b-.5,0.,a-.5)*.2);ss=.4;}
  else if(uPt==8){vec2 p=vec2(vT.x*46.,vT.y*30.);p.x+=.5*mod(floor(p.y),2.);vec2 f=fract(p)-.5;float e=smoothstep(.30,.52,length(f*vec2(1.,.9)+vec2(.18,0.)));float body=smoothstep(.20,.26,vT.x);al=mix(al,al*.50,e*body);float bl=.5+.5*cos(vT.y*6.2832);al=mix(al,vec3(.62,.54,.42),smoothstep(.35,.9,1.-abs(bl-.5)*2.)*0.);float sl=smoothstep(.10,.0,abs(fract((vT.x-.30)*6.5)-.5)-.02)*step(.30,vT.x)*step(vT.x,.76)*smoothstep(.1,.7,n.y);al=mix(al,vec3(.60,.34,.15),sl*.7);al=mix(al,vec3(.05,.026,.014),smoothstep(.55,.8,b)*.55);bp=.35;}
  else if(uPt==9){float r=vT.y/.8;float y=smoothstep(.60,.57,r);vec3 yk=mix(vec3(.96,.40,.022),vec3(.88,.26,.010),smoothstep(.45,.0,r));al=mix(uC,yk,y);al=mix(al,vec3(.60,.36,.16),smoothstep(.93,1.,r));wet=mix(.5,1.2,y);ro=mix(.25,.10,y);}
  else if(uPt==10){float m=smoothstep(.045,.0,abs(vT.y-.5)),s=smoothstep(.75,1.,sin((vT.x*wt*26.+abs(vT.y-.5)*9.)*6.2832)*.5+.5);al=mix(al,al*1.7+vec3(.02,.03,.0),max(m,s*.35));}
  else if(uPt==11){float s=sin(vT.y*wt+b*3.);al=mix(al,uD*.55,smoothstep(.3,1.,s)*.55);al=mix(al,vec3(.16,.045,.010),smoothstep(.60,.85,b)*smoothstep(-.2,.8,n.y)*.55);bp*=1.4;}
  else if(uPt==12){float s=smoothstep(.0,.8,sin(vT.y*wt*.34+a*1.5));al=mix(uC,uD,s);}
  else if(uPt==13){float s=texture(tN,vec3(vO.x*7.,vO.y*30.,vO.z*wt)).a;al=mix(uC,uD,smoothstep(.3,.7,s));al*=.75+.45*a;}
  else if(uPt==14){float e=smoothstep(.27,.30,vT.y)*smoothstep(.73,.70,vT.y),z=vT.y<.5?vT.y/.3:(1.-vT.y)/.3;float seg=smoothstep(.10,.03,abs(fract(vT.x*7.)-.5)*z);al=mix(mix(uC*.95,uD,max(seg*.6,smoothstep(.80,.92,z))),uC*.75,e);ss=.9;wet=.8;}
  else if(uPt==15){float t=smoothstep(.30,.70,b);al=mix(mix(uC,vec3(.86,.62,.28),.35*t),uD,smoothstep(.55,.85,b+.22*(a-.5)));al=mix(al,vec3(.20,.062,.014),smoothstep(.66,.90,b)*smoothstep(-.1,.8,n.y)*.6);}
  // bumps
  if(bp>0.){float e=.030;vec3 g=vec3(nz(q+vec3(e,0,0)),nz(q+vec3(0,e,0)),nz(q+vec3(0,0,e)))-a;g=(g-n*dot(g,n));float px=clamp(1.2-length(fwidth(q))*4.,0.,1.);n=normalize(n-g*bp*4.6*px);if(dot(n,v)<.02)n=normalize(n+v*.15);}
  float me=uRS.z,ao=occ(vO),kl=shad(vO+n*.0014,.0065);float nv=max(dot(n,v),.0),fr=pow(1.-nv,5.);vec3 r=reflect(-v,n);
  vec3 L=normalize(uKey-vP);float nl=dot(n,L),kd=mix(max(nl,0.)*kl,max(nl*.62+.38,0.)*mix(.30,1.,kl),ss*.75);
  vec3 amb=(mix(vec3(.060,.045,.038),vec3(.13,.15,.24),n.y*.5+.5)+uGlowC*.10*max(-n.z*.6+.4,0.)+uKeyC*vec3(.090,.078,.066)*(.8-.3*n.y))*ao;
  vec3 gl2=normalize(vec3(0.,.42,-1.));float gd=max(dot(n,gl2)*.75+.25,0.),rm=pow(max(dot(n,normalize(vec3(.75,.25,-.62)))*.7+.3,0.),2.);
  vec3 D=al*(1.-me)*(amb+uKeyC*kd*1.16+(uGlowC*gd*.34+vec3(1.4,.62,.28)*max(dot(n,uSun),0.)*.8+uKeyC*vec3(.42,.46,.60)*rm*.55)*mix(.3,1.,ao));
  D+=al*al*uKeyC*ss*.55*pow(max(dot(v,-normalize(L+n*.35)),0.),2.)*mix(.4,1.,ao); // light coming through
  float ab=ro*ro+.002;vec3 H=normalize(L+v);float nh=max(dot(n,H),0.),k=nh*nh*(ab*ab-1.)+1.;float sp=min(ab*ab/(PI*k*k),50.)*max(nl,0.)*kl*.24;
  vec3 f0=mix(vec3(.045),al,me);float w2=mix(.35,1.9,min(wet,1.));vec3 S=uKeyC*sp*f0*(me>.5?1.:w2*1.5);
  S+=env(r,ro)*(f0+(max(vec3(1.-ro),f0)-f0)*fr)*mix(w2,1.,me)*mix(.15,1.,ao);
  o=vec4(max(D+S,0.),1.);}`;
const DZ=HEAD+`in vec3 vP,vN,vO;in vec2 vT;flat in float vI;out vec4 o;uniform vec4 uAx;void main(){o=vec4(dot(vec4(vO,1.),uAx),1.,0.,1.);}`;
const DB=HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;void main(){vec4 c=texture(t,vUv);float s=0.,w=0.;for(int y=-3;y<=3;y++)for(int x=-3;x<=3;x++){vec4 q=texture(t,vUv+vec2(x,y)*1.6/512.);float k=exp(-float(x*x+y*y)*.16)*step(abs(q.r-c.r),.004+.0*q.g);s+=q.g*k;w+=k;}o=vec4(c.r,s/max(w,1e-3),0.,1.);}`;
const DA=HEAD+`in vec2 vUv;out vec4 o;uniform sampler2D t;void main(){float h=texture(t,vUv).r,s=0.,w=0.;for(int i=0;i<40;i++){float f=float(i),r=pow((f+.2+.9*ign(gl_FragCoord.yx+31.))/40.,.8)*.036,A=f*2.39996+ign(gl_FragCoord.xy)*6.283;vec2 d=vec2(cos(A),sin(A))*r;float k=clamp((texture(t,vUv+d/.34).r-h-.0006)/r,0.,1.6);s+=k*(1.-r/.05);w+=1.-r/.05;}o=vec4(h,1./(1.+3.6*s/w),0.,1.);}`;
/* confetti */
const CFV=HEAD+`uniform mat4 uVP;uniform float uT;uniform vec3 uC0,uC1,uC2,uR;out vec3 vC;out float vL;
void main(){float i=float(gl_InstanceID);vec3 r=h13(i+11.),q=h13(i*2.7+5.);float sd=r.x<.5?-1.:1.;float t=uT-r.y*.35;vec3 v0=vec3(-sd*(.25+q.x*1.1),1.5+q.y*1.5,(q.z-.5)*1.0);float dr=1.9;float e=(1.-exp(-t*dr))/dr;
 vec3 p=vec3(sd*.62,.72,.12+.1*(r.z-.5))+v0*e;p.y-=.20*max(0.,t-.2)*max(0.,t-.2)*.55+.05*t;p.x+=sin(t*2.3+i)*.03*t;p.z+=cos(t*1.9+i*2.)*.03*t;
 float a=t*(5.+q.x*7.)+i,b=t*(3.+q.y*6.)+i*2.;vec3 X=vec3(cos(a),sin(a)*.4,sin(a)*.9),Y=normalize(vec3(sin(b)*.5,cos(b),sin(b)));X=normalize(X);vec2 c=(vec2(gl_VertexID&1,gl_VertexID>>1)-.5)*vec2(.013,.008)*(.7+q.z);
 vec3 n=normalize(cross(X,Y));vL=.35+.75*abs(n.y)+.5*max(0.,n.z);vC=r.z<.4?uC0:r.z<.75?uC1:uC2;gl_Position=t>0.&&p.y>.0?uVP*vec4(p+X*c.x+Y*c.y,1.):vec4(2.,2.,2.,1.);}`;
const CFF=HEAD+`in vec3 vC;in float vL;out vec4 o;void main(){o=vec4(vC*vL,1.);}`;

class Table{
  constructor(G,N){this.G=G;this.p=G.prog(VS,FS.replace('//ENV',ENV).replace('//MAPS',MAPS));this.pd=G.prog(DV,DF.replace('//ENV',ENV).replace('//MAPS',MAPS));this.N=N;this.ps=G.prog(SMV,SMF);this.pc=G.prog(CFV,CFF);const g=m=>G.mesh(m),L=Mesh.lathe;
    this.cloth=g(Mesh.join(L([[.62,.74],[.001,.74]].map(p=>p),72),Mesh.grid(180,26,(u,v)=>{const a=-u*TAU,f=ss(0,.55,v),fold=Math.sin(a*11+Math.sin(a*3)*.8)*.5+.5*Math.sin(a*7+1.3);
      const r=.62+.012*Math.sin(Math.min(1,v*8)*Math.PI/2)+.075*f*fold+.05*f;return [Math.cos(a)*r,.74-.004*Math.min(1,v*10)-.62*v,Math.sin(a)*r];})));
    this.plate=g(L([[.001,.004],[.104,.004],[.116,.006],[.137,.0130],[.1395,.0148],[.137,.0148],[.116,.0088],[.104,.0065],[.001,.0065]],80));
    this.under=g(L([[.158,.001],[.160,.004],[.157,.005],[.12,.003],[.001,.003]],80));
    const cl=[];for(let k=0;k<=22;k++){const a=k/22*Math.PI/2;cl.push([Math.max(.0005,Math.cos(a)*.134),.012+Math.pow(Math.sin(a),.92)*.112]);}
    this.cloche=g(Mesh.join(L([[.137,.002],[.1405,.005],[.1385,.011],[.134,.012]],80),L(cl,80)));
    const kn=[];for(let k=0;k<=12;k++){const a=-Math.PI/2+k/12*Math.PI;kn.push([Math.max(.0004,Math.cos(a)*.0125),.146+Math.sin(a)*.0115]);}
    this.knob=g(Mesh.join(L([[.017,.121],[.0165,.1255],[.006,.128],[.0045,.133],[.007,.137]],40),L(kn,36)));
    this.grain=g(L([[.0004,-.0033],[.0009,-.0030],[.00135,-.0015],[.0015,0],[.00135,.0016],[.0008,.0031],[.0003,.0034]],6));
    this.stick=g(L([[.0011,.045],[.0011,.176],[.0004,.180]],10));
    this.flag=g(Mesh.grid(36,20,(u,v)=>[.0012+u*.112,.092+v*.080,0]));
    this.gBowl=g(L([[.0036,.004],[.0034,.075],[.012,.083],[.032,.102],[.040,.130],[.038,.165],[.034,.190]],48));this.gBase=g(L([[.036,.0005],[.034,.003],[.006,.006],[.0036,.010]],40));
    this.wine=g(Mesh.join(L([[.011,.0835],[.0312,.1025],[.0388,.1275]],44),L([[.0388,.1275],[.0005,.1275]],44)));
    this.cbase=g(L([[.045,.001],[.044,.006],[.014,.010],[.007,.022],[.007,.034],[.017,.040],[.016,.052],[.012,.052]],40));this.cstick=g(L([[.0095,.05],[.0095,.168],[.007,.171],[.001,.168]],28));
    this.flame=g(L([[.0006,0],[.0052,.007],[.0062,.013],[.0042,.024],[.0014,.036],[.0003,.041]],18));
    // folding bistro chair
    const T=(a,b,r=.011)=>{const d=v3.sub(b,a),l=v3.len(d),y=v3.norm(d),x=v3.norm(v3.cross(Math.abs(y[1])>.9?[1,0,0]:[0,1,0],y)),z=v3.cross(x,y);return Mesh.xf(L([[r,0],[r,l]],10),m4.basis(a,x,y,z));};
    const ch=[];for(const s of [-.19,.19])ch.push(T([s,0,.17],[s,.90,-.20]),T([s,0,-.20],[s,.46,.19]));for(const [y,z] of [[.86,-.183],[.76,-.142],[.66,-.10]])ch.push(Mesh.xf(Mesh.box(0,-.028,0,.38,.056,.014),m4.trs([0,y,z],[-.39,0,0])));for(let k=0;k<5;k++)ch.push(Mesh.box(0,.45,-.13+k*.075,.40,.016,.058));
    this.chair=g(Mesh.join(ch));
  }
  /* cook the country's dish and bake its own shadow and contact shading, once */
  serve(country){const G=this.G,gl=G.gl;this.clear();const d=this.dish=cook(G,country);this.bare=d.radius>=.115||d.kind==='couscous';this.sc=1;
    const mk=()=>G.target(512,512,{depth:true}),H=mk(),S=G.target(1024,1024,{depth:true}),A=G.target(512,512),B=G.target(512,512),pz=G.prog(DV,DZ),pa=G.prog(FSQ,DA);
    const L=v3.norm([-1.1,1.45,1.44]),x=v3.norm(v3.cross([0,1,0],L)),y=v3.cross(L,x),R=.19,D=.30,O=[0,.03,0];
    const vpT=new Float32Array([1/.17,0,0,0, 0,0,-1/.08,0, 0,1/.17,0,0, 0,0,.75,1]);
    const vpS=new Float32Array([x[0]/R,y[0]/R,-L[0]/D,0, x[1]/R,y[1]/R,-L[1]/D,0, x[2]/R,y[2]/R,-L[2]/D,0, -v3.dot(x,O)/R,-v3.dot(y,O)/R,v3.dot(L,O)/D,1]);
    const go=(o,vp,ax,bg)=>{G.bind(o);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);G.blend(null);gl.clearColor(bg,0,0,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.clearColor(0,0,0,1);G.use(pz,{uVP:vp,uM:m4.id(),uAx:ax});this.lay(pz);};
    go(H,vpT,[0,1,0,0],0);go(S,vpS,[...L,0],-9);gl.disable(gl.DEPTH_TEST);G.bind(B);G.use(pa,{t:H.tex});G.quad();G.bind(A);G.use(G.prog(FSQ,DB),{t:B.tex});G.quad();G.free(B);G.free(H);gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    // uSh: clip xy + plain distance along the light
    this.sVP=new Float32Array([vpS[0],vpS[1],L[0],0,vpS[4],vpS[5],L[1],0,vpS[8],vpS[9],L[2],0,vpS[12],vpS[13],0,1]);this.maps=[S,A];this.hAO=A.tex;this.sMap=S.tex;}
  clear(){if(!this.dish)return;clear(this.G,this.dish);this.maps.forEach(m=>this.G.free(m));this.dish=this.hAO=this.sMap=null;}
  /* every ingredient with the bound program */
  lay(pr,full){const G=this.G,d=this.dish;for(const {m,mt} of d.groups){G.set(pr,full?{uFx:0,uC:mt.c,uD:mt.d,uE:mt.e||[0,0,0],uNm:mt.n,uRS:[mt.r,mt.s,mt.m||0],uPt:mt.p}:{uFx:0});G.draw(m);}
    for(const g of d.rice){G.set(pr,{uFx:3,uR:g.R,uAt:g.at,uGr:[g.n,g.s,g.j,0],...(full?{uC:g.c,uD:g.c,uE:[g.spots,0,0],uNm:[60,.1,.4,1],uRS:[.34,.8,0],uPt:0}:{})});G.draw(this.grain,g.n);}
    G.set(pr,{uFx:0,...(full?{uC:d.rice[0]?d.rice[0].c.map(v=>v*.8):[0,0,0],uD:d.rice[0]?d.rice[0].c.map(v=>v*.7):[0,0,0],uPt:0}:{})});}
  food(cam,s,P,PY){const G=this.G,k=s.key,d=this.dish,y=PY+(this.bare?.0052:.0065),S=d.sc,M=m4.trs([P[0],y,P[2]],[0,0,0],S);
    G.use(this.pd,{uVP:cam.vp,uM:M,uCam:cam.pos,uSun:s.sun,uKey:[-1.1,2.2,1.5],uKeyC:[1.75*k,1.42*k,1.08*k],uGlowC:s.glow,uPl:[P[0],PY,P[2]],uCloudH:s.cloudH,tN:this.N,tH:this.hAO,tS:this.sMap,uSh:this.sVP});this.lay(this.pd,true);
    const up=s.flagUp??1;if(up>0){const F=m4.trs([P[0]+d.flagAt[0]*S,y+d.top*S-.050*up,P[2]+d.flagAt[1]*S-.004],[0,0,0],up);G.use(this.p,{uM:F,uEm:[0,0,0]});G.set(this.p,{uFx:0,uId:0,uCol:[.62,.44,.22],uMat:[0,.6,0,.3]});G.draw(this.stick);G.set(this.p,{uFx:2,uId:5,tA:s.flagTex});G.draw(this.flag);G.set(this.p,{uFx:0});}}
  /* s: {time,sun,lift(0‥1),key(0‥1),glow[rgb],cloudH,wind,flame,flagTex,riceCol,steam,conf,ca,cb,cc,open} */
  draw(cam,R,s){const G=this.G,gl=G.gl;G.over(s.blur||0);
    const pr=this.p,k=s.key,PY=.741;
    G.use(pr,{uVP:cam.vp,uCam:cam.pos,uSun:s.sun,uKey:[-1.1,2.2,1.5],uKeyC:[1.75*k,1.42*k,1.08*k],uGlowC:s.glow,uPl:[0,PY,.06],uTime:s.time,uLift:s.lift,uCloudH:s.cloudH,uWind:s.wind,uEm:[0,0,0],uFx:0});
    const f=(m,id,M,u={})=>{G.set(pr,{uM:M||m4.id(),uId:id,uFx:0,uEm:[0,0,0],...u});G.draw(m,u.inst||0);};
    const at=(x,y,z,ry=0,sc=1)=>m4.trs([x,y,z],[0,ry,0],sc),P=[0,PY,.06];
    f(this.chair,0,at(-.05,0,-.82,.18),{uCol:[.045,.05,.055],uMat:[.7,.45,0,0]});
    f(this.cloth,1,null,{uFx:1,uEm:[s.flame,0,0]});f(this.under,2,at(...P),{uMat:[1,.22,0,0]});const dk=this.dish&&(s.lift>0||s.open)?1:0;if(!(dk&&this.bare))f(this.plate,3,at(...P),{uDish:dk*(this.dish?this.dish.sc:1),tH:this.hAO,tS:this.sMap,uSh:this.sVP||m4.id()});
    const cy=s.rattle||0;
    f(R.fork,2,m4.mul(m4.trs([-.215,PY+.010,.06],[-Math.PI/2,0,.03+cy*.02],.058),m4.id()),{uMat:[1,.16,0,0]});
    f(R.knife,2,m4.trs([.205,PY+.008,.06],[-Math.PI/2,0,-.03-cy*.02],.058),{uMat:[1,.14,0,0]});f(R.spoon,2,m4.trs([.245,PY+.010,.065],[-Math.PI/2,0,-.05+cy*.03],.052),{uMat:[1,.16,0,0]});
    f(this.cbase,2,at(-.24,PY,-.16),{uMat:[1,.25,0,0]});f(this.cstick,0,at(-.24,PY,-.16),{uCol:[.82,.76,.62],uMat:[0,.45,0,.9],uEm:[.10*s.flame,.05*s.flame,.02*s.flame]});
    if((s.lift>0||s.open)&&this.dish)this.food(cam,s,P,PY);
    G.use(pr,{uM:m4.id()});
    if(s.lift<1){const l=s.lift,e=l*l*(3-2*l);const M=m4.trs([P[0]+.10*e*e+(s.jit||0)*.0012,PY+.0035+e*.92,P[2]-.10*e+(s.jit||0)*.0009],[-.42*e+(s.jit||0)*.006,.2,.30*e+(s.jit||0)*.005],1.13);f(this.cloche,2,M,{uMat:[1,.045,0,0]});f(this.knob,2,M,{uMat:[1,.06,0,0]});}
    // glass, wine, candle flame
    f(this.wine,7,at(.235,PY,-.10));G.blend('pre');gl.depthMask(false);f(this.gBowl,6,at(.235,PY,-.10));f(this.gBase,6,at(.235,PY,-.10));
    if(s.flame>.02)f(this.flame,8,m4.mul(at(-.24,PY+.170,-.16),m4.trs([0,0,0],[s.wind*.9+.05*Math.sin(s.time*7),0,.06*Math.sin(s.time*5.3)],[1,s.flame,1])),{uEm:[s.flame,0,0]});
    if(s.steam>0){G.use(this.ps,{uVP:cam.vp,uO:[(this.dish?this.dish.flagAt[0]*.5:0),PY+(this.dish?this.dish.top*.8*this.dish.sc:.05),.05],uR:cam.r,uU:cam.u,uT:s.time,uAmt:s.steam,uC:[.9+.5*k,.85+.4*k,.8+.3*k]});G.sprites(26);}
    G.blend(null);gl.depthMask(true);
    if(s.conf>0){G.use(this.pc,{uVP:cam.vp,uT:s.conf,uC0:s.ca,uC1:s.cb,uC2:s.cc});G.sprites(360);}
    G.done();
  }
}

return {Table};
})();
/* ===== film ===== */
const $film=(()=>{
/* ============================================================
   FILM — the launch, start to dessert. Every frame is a pure function
   of the clock, so it can be paused, skipped or rendered offline.
   ============================================================ */
const {camera,project,v3,m4,geo,mix,ss,clamp,ease,TAU,RAD,pic}=$gfx;
const {EU,LDN}=$globe;
const {Pad}=$pad;
const {buildRocket}=$rocket;
const {Space,frameM}=$space;
const {Impact}=$impact;
const {Table}=$table;

const PARK={lat:51.502,lon:.036};
/* cue sheet, seconds */
const T={dive:0,pad:2.9,ign:6.35,lift:7.35,river:9.05,space:12.1,stage:14.1,fairing:15.7,orbit:18.1,lock:22.5,entry:23.9,hush:26.5,boom:27.15,shock:29.45,key:32.2,lid:33.2,name:35.2,end:38.4};
const LOOP=[40.2,71.4];                                            // the restaurant waltz goes round between these two moments of the soundtrack
const DEFCON=[[0,5],[.55,4],[1.05,3],[1.5,2],[1.9,1]];

const nz=(t,s)=>{const i=Math.floor(t),f=t-i,u=f*f*(3-2*f),h=k=>{const x=Math.sin((k+s*57.3)*127.1)*43758.5453;return (x-Math.floor(x))*2-1;};return mix(h(i),h(i+1),u);};
const shake=(t,a,f=17)=>a>0?[nz(t*f,1)*a,nz(t*f,2)*a,nz(t*f,3)*a]:[0,0,0];
const L3=(a,b,k)=>v3.lerp(a,b,k);
const local=(p)=>{const U=geo(p.lat,p.lon),E=v3.norm(v3.cross([0,1,0],U)),N=v3.cross(U,E);return {U,E,N,w:q=>v3.add(v3.add(v3.mul(E,q[0]),v3.mul(U,q[1])),v3.mul(N,-q[2]))};};
const toLL=d=>({lat:Math.asin(clamp(d[1],-1,1))/RAD,lon:Math.atan2(d[0],d[2])/RAD});

/* ---------- country outline → texture (r = line, g = fill) ---------- */
function outline(G,B,c,size=512){
  const rings=[],src=B&&B[c.code];
  if(src)for(const r of src){let x=0,y=0;const p=[];for(let i=0;i<r.length;i+=2){x+=r[i];y+=r[i+1];p.push([x/50,y/50]);}
    let a=1e9,b=-1e9,s=1e9,n=-1e9;for(const q of p){a=Math.min(a,q[0]);b=Math.max(b,q[0]);s=Math.min(s,q[1]);n=Math.max(n,q[1]);}rings.push({p,a,b,s,n,ar:(b-a)*(n-s)});}
  const big=rings.reduce((m,r)=>Math.max(m,r.ar),0);
  let use=rings.filter(r=>{const x=(r.a+r.b)/2,y=(r.s+r.n)/2;return r.ar===big||(Math.abs(x-c.lon)<34&&Math.abs(y-c.lat)<26);});
  let b=[1e9,1e9,-1e9,-1e9];for(const r of use){if(r.ar<big*.002&&big>4)continue;b=[Math.min(b[0],r.a),Math.min(b[1],r.s),Math.max(b[2],r.b),Math.max(b[3],r.n)];}
  if(!use.length)b=[c.lon-.5,c.lat-.4,c.lon+.5,c.lat+.4];
  const cs=Math.max(.2,Math.cos((b[1]+b[3])/2*RAD));let w=Math.max(.7,(b[2]-b[0])*cs),h=Math.max(.7,b[3]-b[1]);const ext=Math.max(w,h)/2,mx=(b[0]+b[2])/2,my=(b[1]+b[3])/2,H=ext*1.18;
  const box=[mx-H/cs,my-H,mx+H/cs,my+H];
  const cv=document.createElement('canvas');cv.width=cv.height=size;const x=cv.getContext('2d'),X=l=>(l-box[0])/(box[2]-box[0])*size,Y=l=>(box[3]-l)/(box[3]-box[1])*size;
  x.fillStyle='#000';x.fillRect(0,0,size,size);x.lineJoin='round';x.beginPath();
  if(use.length)for(const r of use)r.p.forEach((q,i)=>i?x.lineTo(X(q[0]),Y(q[1])):x.moveTo(X(q[0]),Y(q[1])));else x.arc(size/2,size/2,size*.2,0,TAU);
  x.fillStyle='#0f0';x.fill('evenodd');x.globalCompositeOperation='lighter';x.strokeStyle='#500';x.lineWidth=size*.018;x.stroke();x.strokeStyle='#f00';x.lineWidth=size*.0055;x.stroke();
  return {tex:G.tex2D(cv,0,0,{aniso:4}),b:box,ext:ext*RAD,mid:{lat:my,lon:mx}};
}
/* night-lights close-up of the target, fetched from NASA GIBS while the film runs */
async function nightPatch(G,lat,lon,half,px){
  const cs=Math.max(.25,Math.cos(lat*RAD)),hy=half,hx=Math.min(half/cs,40);
  const la=clamp(lat,-90+hy,90-hy),lo=clamp(lon,-180+hx,180-hx),b=[lo-hx,la-hy,lo+hx,la+hy].map(v=>+v.toFixed(3));
  const i=await pic(`https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&STYLES=&FORMAT=image/jpeg&SRS=EPSG:4326&LAYERS=VIIRS_Black_Marble&BBOX=${b.join(',')}&WIDTH=${px}&HEIGHT=${px}`,true,2);
  const c=document.createElement('canvas');c.width=c.height=px;const x=c.getContext('2d',{willReadFrequently:true});x.drawImage(i,0,0);const d=x.getImageData(0,0,px,px).data,o=new Uint8Array(px*px),lut=new Uint8Array(256);
  for(let k=0;k<256;k++)lut[k]=Math.round(255*Math.pow(k/255,.8));
  for(let k=0;k<px*px;k++){const r=d[k*4],bl=d[k*4+2];o[k]=lut[Math.max(0,Math.min(255,Math.max((r-74)*1.409,(r-bl-3)*1.64)))|0];}
  const gl=G.gl;return {tex:G.tex2D(null,px,px,{ifmt:gl.R8,fmt:gl.RED,data:o,mip:true,aniso:4}),b};
}
/* three telling colours out of a flag */
function flagColours(img){
  const c=document.createElement('canvas');c.width=40;c.height=30;const x=c.getContext('2d',{willReadFrequently:true});x.drawImage(img,0,0,40,30);const d=x.getImageData(0,0,40,30).data,m=new Map();
  for(let i=0;i<d.length;i+=4){const k=(d[i]>>5)<<6|(d[i+1]>>5)<<3|d[i+2]>>5,e=m.get(k)||[0,0,0,0];e[0]++;e[1]+=d[i];e[2]+=d[i+1];e[3]+=d[i+2];m.set(k,e);}
  const l=[...m.values()].map(e=>({n:e[0],c:[e[1]/e[0],e[2]/e[0],e[3]/e[0]]})).sort((a,b)=>b.n-a.n),out=[];
  for(const e of l){if(e.n<24&&out.length)break;if(out.every(o=>Math.hypot(...v3.sub(o,e.c))>70))out.push(e.c);if(out.length===3)break;}
  while(out.length<3)out.push(out.length===1?[245,240,228]:[226,168,31]);
  return out.map(e=>e.map(v=>Math.pow(v/255,2.2)*.95));
}

class Film{
  constructor(G,E){this.G=G;this.E=E;this.noise=G.noise3D();this.R=buildRocket(G);
    this.pad=new Pad(G,this.noise,this.R);this.sp=new Space(G,this.R);this.im=new Impact(G,this.noise);this.tb=new Table(G,this.noise);this.L=local(PARK);this.isun=v3.norm([-.62,.24,-.70]);}
  /* o:{target,pool,flag(Image),borders,from:{lat,lon,alt},sun} */
  arm(o){
    const G=this.G,gl=G.gl;this.disarm();this.o=o;const c=o.target;this.key=(this.key||0)+1;const key=this.key;
    this.flag=G.tex2D(o.flag,0,0,{mip:true,aniso:8});this.fc=flagColours(o.flag);
    this.B=outline(G,o.borders,c,1024);this.F=local(c);this.tb.serve(c);this.look=null;
    // the flight: once round the world like a roulette ball, then down on the target
    const D=geo(c.lat,c.lon);let turn=((c.lon-PARK.lon)%360+360)%360;if(turn<290)turn+=360;
    const dir=s=>{const mid=14+9*Math.sin(s*5.2+.6),la=mix(mix(PARK.lat,mid,ss(0,.24,s)),c.lat,ss(.66,1,s));return geo(la,PARK.lon+turn*s);};
    this.dir=dir;this.sp.setArc(s=>v3.mul(dir(clamp(s)),1.002+.17*ss(0,.07,s)*(1-ss(.84,1,s))));
    // stops of the wheel: gaps grow until the last one
    const D0=T.lock-T.orbit;this.prog=x=>{const k=clamp(x/D0);return 1-Math.pow(1-k,2.15);};
    const pool=(o.pool&&o.pool.length>4?o.pool:o.all||o.pool).filter(p=>p.code!==c.code),hops=[];let t=.18,g=.135,last=null;
    while(t+g*1.15<D0-.05){const d=dir(this.prog(t+g*.5));let best=null,bd=-2;for(const p of pool){if(p===last||hops.slice(-4).some(h=>h.c===p))continue;const q=v3.dot(d,geo(p.lat,p.lon));if(q>bd){bd=q;best=p;}}
      if(best){hops.push({t,c:best,d:geo(best.lat,best.lon)});last=best;}t+=g;g*=1.15;}
    hops.push({t:D0,c,d:D,m:this.B});this.hops=hops;let k=0;hops.forEach(h=>{if(!h.m)h.m=outline(G,o.borders,h.c,384);});
    this.sp.setDots((o.pool||o.all).map(p=>({lat:p.lat,lon:p.lon,col:[1,.52,.14]})));
    // light: the globe is lit from the side of the target; the plunge looks into the last of the sunset
    const TE=this.F;this.sunH=v3.norm(v3.add(v3.add(v3.mul(TE.U,-.11),TE.E),v3.mul(TE.N,c.lat>0?-.38:.38)));
    this.hd=v3.norm(TE.w([-3.4,0,-4.4]));this.sunE=v3.norm(v3.add(v3.mul(this.hd,1),v3.mul(TE.U,-.10)));
    this.p1=this.p2=null;const got=(k)=>p=>{if(this.key===key)this[k]=p;else gl.deleteTexture(p.tex);};
    if(!o.dry&&navigator.onLine!==false){nightPatch(G,c.lat,c.lon,9,1024).then(got('p1')).catch(()=>{});nightPatch(G,c.lat,c.lon,2.4,1024).then(got('p2')).catch(()=>{});}
  }
  disarm(){const gl=this.G.gl;if(this.flag)gl.deleteTexture(this.flag);(this.hops||[]).forEach(h=>gl.deleteTexture(h.m.tex));['p1','p2'].forEach(k=>{if(this[k])gl.deleteTexture(this[k].tex);this[k]=null;});this.flag=null;this.hops=null;}
  /* draw every scene once at postage-stamp size so nothing compiles mid-flight */
  warm(q){[1,4.5,8.6,10,13,15,17,20,25,28,35].forEach(t=>this.frame(t,q));}
  hopAt(x){let i=0;while(i<this.hops.length-1&&this.hops[i+1].t<=x)i++;return i;}
  earth(cam,o){const E=this.E;this.G.bind(this.G.scene);E.draw(cam,{p0:E.t.eu,b0:EU,k0:[1,0],p1:E.t.ldn,b1:LDN,k1:[1,0],...o});}

  frame(t,q={}){
    const G=this.G;q={steps:48,sparks:600,frame:0,calm:false,...q};const P={time:t,grain:.045};
    const s=t<T.pad?'dive':t<T.space?'park':t<T.orbit?'bird':t<T.entry?'wheel':t<T.hush?'entry':t<T.boom?'hush':'feast';
    this[s](t,q,P);if(q.calm)P.ring=null;G.post(P);return s;
  }
  /* --- 1. down to London, dusk falling as we go --- */
  dive(t,q,P){const o=this.o,k=clamp(t/T.pad),f=o.from,e=ease.io(clamp(k*1.04)),a=geo(f.lat,f.lon),L=this.L.U;
    const d=v3.slerp(a,L,ss(0,.72,k)),alt=Math.exp(mix(Math.log(f.alt),Math.log(.0135),Math.pow(k,1.35)*(.35+.65*k)));
    const tilt=ss(.45,1,k)*.55*alt,up=v3.norm(v3.lerp([0,1,0],v3.add(this.L.N,[0,.6,0]),ss(.05,.6,k)));const pos=v3.sub(v3.mul(d,1+alt),v3.mul(this.L.N,tilt));
    const cam=camera(pos,v3.lerp(v3.mul(f.at||[0,0,0],1-ss(0,.4,k)),v3.mul(d,.999),ss(.3,.75,k)),{up,fov:mix(f.fov||36,44,k),roll:mix(0,-.10,k)+nz(t*3,5)*.004,aspect:this.G.aspect,near:.0005,far:20});
    const sun=v3.slerp(o.sun,v3.norm(v3.add(v3.mul(this.L.U,-.13),v3.sub(v3.mul(this.L.N,-.2),this.L.E))),ss(0,.62,k));this.earth(cam,{sun,time:t,cloud:mix(1,.55,ss(.5,.9,k)),night:1+k*.4,state:o.state,stateA:1-ss(.25,.6,k),
      ret:[...L,mix(.16,.0016,Math.pow(k,.42))],ret2:[ss(.05,.25,k)*(1-ss(.93,1,k)),t*.12,(t*1.6)%1,0],retC:[1,.42,.10]});if(o.flags)o.flags.draw(cam,sun,o.ft+t,(this.G.aspect<1?1.45:1)*(1-ss(.04,.30,k)));if(o.blasts&&k<.6)o.blasts(cam);
    P.exposure=mix(1,1.25,k)+Math.pow(ss(.90,1,k),2)*2.6;P.streak=ss(.6,1,k)*.6;P.ca=.009+.05*ss(.85,1,k);P.fade=ss(-.01,.08,k);}
  /* --- 2. the park --- */
  park(t,q,P){const G=this.G,x=t-T.pad,li=T.lift-T.pad,ig=T.ign-T.pad,u=Math.max(0,t-T.lift);
    const rise=ease.io(clamp((x-.75)/1.75)),my0=mix(-23.5,1.7,rise),my=u>0?1.7+1.2*u+6.2*u*u:my0+(x>ig?nz(t*22,3)*.02:0);
    const door=ease.io(clamp((x-.12)/.95)),fire=x<ig?0:ss(0,.30,x-ig)*.8+.2*ss(.6,1.1,x-ig),tl=x<ig?0:.03+.62*Math.pow(x-ig,1.5)/(1+.28*(x-ig));
    let pos,at,fov,sh=0,ex=1,near=.3,wide=G.aspect>1;
    if(x<2.05){const k=x/2.05,e=ease.out(k);pos=L3([-3,19,140],[1.5,9.5,92],e);at=L3([0,5,-60],[0,8,-20],e);fov=mix(33,26,e);ex=1.32;}                         // down the Green Dock to the Barrier
    else if(t<T.lift){const k=(x-2.05)/(li-2.05);pos=L3([-16.8,1.1,2.2],[-14.6,1.35,3.2],k);at=L3([.4,7.7,1.5],[.4,8.8,1.3],k);fov=mix(56,52,k);sh=.05*ss(0,.5,x-ig);ex=1.12;}   // looking west: Barrier Point, the last of the sun
    else if(t<T.river){const k=u/(T.river-T.lift);pos=L3([-9,6.4,58],[-12,4.8,66],k);at=[mix(2.4,0,ss(.2,.9,k)),mix(13,my+9,ss(.25,1,k)),mix(-14,0,ss(.2,.9,k))];fov=mix(42,46,k);sh=.62*(.4+.6*ss(0,.5,u));ex=1.1;}
    else{const k=(t-T.river)/(T.space-T.river),e=ss(.05,1,k),b=mix(wide?285.4:282.4,wide?286.6:287.3,ss(0,.55,k))*RAD-150*RAD,el=mix(wide?2.0:1.7,wide?4.6:5.2,e)*RAD;                 // the news camera, a mile down river: hoods, dome and Canary Wharf in one long lens
      pos=[-981.8,1.5,-1123.4];at=v3.add(pos,[Math.sin(b)*900,Math.tan(el)*900,-Math.cos(b)*900]);fov=mix(wide?7.5:8.2,wide?13:12.4,e);sh=5*(1-k*.6);ex=.66;near=5;}
    const S=shake(t,q.calm?0:sh*.5);const cam=camera(v3.add(pos,v3.mul(S,near>1?0:.5)),v3.add(at,S),{fov,aspect:G.aspect,near,far:9000,roll:q.calm||near>1?0:nz(t*9,7)*.012*sh});
    this.pad.draw(cam,{time:t,my,door,far:near>1,glow:1-.4*ss(ig-.2,ig+.3,x),fire,tl,steam:(1-ss(ig,ig+.8,x))*ss(.1,.7,x),dusk:1,spark:x>ig?x-ig:0,spin:-.55+.1*rise},q);
    const b=project(cam,[0,my-4,0]);P.exposure=ex*(1-.10*fire);P.bloom=1+.25*fire;P.streak=fire*.8;if(fire>0&&!q.calm){P.heat=.006*fire;P.heatC=[b.x,1-b.y];}
    if(x<.22)P.flash=v3.mul([1,.72,.42],(1-x/.22)*.8*(q.calm?.2:1));
    const o=ss(T.space-.32,T.space,t);P.flash=o>0?v3.mul([.85,.92,1],o*o*(q.calm?.4:1.5)):P.flash;}
  /* --- 3. over Europe at the edge of morning --- */
  bird(t,q,P){const G=this.G;let F,alt,pos,at,dir,fov,sun,b={sep:0,open:0,burn:1,spark:0},roll=0,face=null,key=[0,0,0],kd=[0,1,0];
    if(t<T.stage){const x=t-T.space,k=x/(T.stage-T.space);F=local({lat:50+.5*k,lon:1.2+2.2*k});alt=.040+.006*k;sun=geo(-8,104);
      pos=L3([-25,7,-20],[-15,10.5,-27],k);at=L3([1,-1,2],[4.5,-3.5,4],k);dir=[1,.14,.15];fov=mix(50,45,k);roll=.35+k*.25;}
    else if(t<T.fairing){const x=t-T.stage,k=x/(T.fairing-T.stage);F=local({lat:49,lon:4+2*k});alt=.05;sun=geo(-6,104);
      const e=ss(.12,1,k);pos=L3([-33,7.5,8.5],[-37,10.5,12],e);at=L3([6,-1,0],[11,-1,-1],e);dir=[1,.15,0];fov=40;b.sep=clamp((x-.28)/2.5);b.burn=x<.12?1:x<.5?0:ss(.5,.66,x);b.spark=x>.30?x-.30:0;roll=.4;}
    else{const x=t-T.fairing,k=x/(T.orbit-T.fairing);F=local({lat:46,lon:10+1.5*k});alt=.05;sun=geo(-1,101);b.sep=1;b.burn=.28*(1-ss(.1,.6,x));b.open=ease.io(clamp((x-.12)/1.15));if(b.open>=1)b.open=1;b.spread=ease.io(clamp((x-.62)/1.7));
      pos=L3([7.4,6.4,-12.5],[6.7,8.6,-8.8],ease.io(k));at=L3([4.4,6.6,0],[5.1,8.7,0],ease.io(k));dir=[.5,.86,0];fov=G.aspect>1.2?62:46;key=[1.15,1.03,.90];kd=[-2,5,0];roll=mix(-.16,.10,k);}
    const p=F.w(pos),a=F.w(at),S=q.calm?[0,0,0]:shake(t,b.burn>.5&&b.sep<=0?.10:.02),up=F.w([0,1,0]),c=v3.add(p,S),cam=camera(c,a,{up,fov,aspect:G.aspect,near:.1,far:600}),g0=v3.mul(F.U,1+alt),gc=camera(g0,v3.add(g0,v3.sub(a,c)),{up,fov,aspect:G.aspect,near:.0005,far:10});
    this.earth(gc,{sun,time:t,cloud:.8,night:1.05});
    this.sp.bird(cam,{M:frameM(F.w(dir),v3.sub(p,t<T.fairing?[0,0,0]:F.w([0,0,0])),10,roll),sun,ear:v3.mul(F.U,-1),k:v3.norm(v3.add(v3.sub(p,a),F.w(kd))),kc:key,time:t,...b});
    P.exposure=1;P.streak=.7;const i=1-ss(0,.3,t-T.space);if(i>0)P.flash=v3.mul([.85,.92,1],i*i*(q.calm?.3:1.5));
    if(t>T.stage)P.fade=mix(.0,1,ss(0,.05,t-T.stage+.03));const o=ss(T.orbit-.16,T.orbit,t);P.fade=(P.fade??1)*(1-o);}
  /* --- 4. the wheel --- */
  wheel(t,q,P){const G=this.G,x=t-T.orbit,D0=T.lock-T.orbit,s=this.prog(x),i=this.hopAt(x),h=this.hops[i],pv=this.hops[Math.max(0,i-1)],lk=ss(D0-.15,D0+1.1,x),done=x>=D0;
    const cd=v3.slerp(this.dir(this.prog(Math.max(0,x-.16))),this.F.U,ss(D0-.8,D0+.1,x)),fr=clamp(this.B.ext*2.7,.30,.85),alt=mix(mix(2.35,1.75,ss(0,1,x/D0)),fr,ease.io(lk));
    const up=[0,1,0],off=mix(.34,0,ss(D0-1.0,D0+.5,x)),pos=v3.mul(v3.norm(v3.add(cd,[0,off,0])),1+alt),cam=camera(pos,[0,0,0],{up,fov:40,aspect:G.aspect,near:.01,far:20,roll:nz(t*2,4)*.004});
    const sl=ss(0,.09,x-h.t),rd=i?v3.slerp(pv.d,h.d,sl):h.d,R=done?mix(.20,clamp(this.B.ext*.8,.03,.34),ease.out(clamp((x-D0)/.45))):.085;
    const mk=ss(0,.07,x-h.t),gap=(this.hops[i+1]?.t??1e9)-h.t;
    this.earth(cam,{sun:this.sunH,time:t,cloud:0,amb:3.2,night:1.1,mark:h.m.tex,bm:h.m.b,markA:mk*(done?1.25+.35*Math.sin((x-D0)*7)*(1-ss(.5,1.2,x-D0)):.95*(1-.5*clamp((x-h.t)/gap))),
      ret:[...rd,R],ret2:[ss(0,.15,x),x*(done?.05:.35),done?clamp((x-D0)/.8):clamp((x-h.t)/.35),0],retC:done?[1,.16,.05]:[1,.50,.12],k0:[1,0],k1:[1,0]});
    this.sp.drawDots(cam,{px:4.2*G.W/375*(1+lk*.4),a:.55*ss(0,.4,x)*(1-lk*.55),time:t});
    this.sp.drawTrail(cam,{w:.0052,head:s,tail:mix(.10,.22,s),time:t,c:[1,.40,.10]});
    P.fade=ss(0,.16,x);P.exposure=1;P.streak=.45;if(done){const f=1-ss(0,.35,x-D0);P.flash=v3.mul([1,.22,.05],f*f*.22);P.ca=.009+.05*f*(q.calm?0:1);}
    const o=ss(T.entry-.14,T.entry,t);P.fade*=1-o;}
  /* --- 5. coming down --- */
  entry(t,q,P){const G=this.G,x=t-T.entry,D0=T.hush-T.entry,k=x/D0,F=this.F,alt=Math.exp(mix(Math.log(.135),Math.log(.010),Math.pow(k,1.25)));
    const heat=ss(.02,.62,k),sh=heat*heat*.10+ss(.8,1,k)*.16,S=shake(t,q.calm?0:sh,23);
    const pos=v3.add(L3([3.2,4.7,4.3],[2.5,3.5,3.3],ease.io(k)),S),at=v3.add(L3([-.5,.5,-.5],[-.3,-.2,-.35],k),v3.mul(S,.6)),up=F.w([0,1,0]),p=F.w(pos),a=F.w(at),fov=mix(48,56,k*k);
    const cam=camera(p,a,{up,fov,aspect:G.aspect,near:.05,far:300,roll:mix(-.10,.12,k)});
    const g0=v3.mul(v3.norm(v3.mad(F.U,this.hd,-alt*1.45)),1+alt),gu=v3.norm(g0),gc=camera(g0,v3.add(g0,v3.sub(a,p)),{up:gu,fov,aspect:G.aspect,near:.0003,far:10,roll:mix(-.10,.12,k)});
    const o={sun:this.sunE,time:t,cloud:.75,night:1.25,k0:[0,0],k1:[0,0],mark:this.B.tex,bm:this.B.b,markA:.55*(1-ss(.16,.52,k)),retC:[1,.18,.05],amb:1.6};
    if(this.p1){o.p0=this.p1.tex;o.b0=this.p1.b;o.k0=[1,0];}if(this.p2){o.p1=this.p2.tex;o.b1=this.p2.b;o.k1=[1,0];}
    this.earth(gc,o);
    this.sp.plunge(cam,{M:frameM(F.w([-.35,-1,-.3]),p,0,.18*Math.sin(x*2.1)),sun:this.sunE,ear:v3.mul(F.U,-1),k:v3.norm(v3.add(v3.sub(p,a),F.w([0,3,0]))),kc:[.42,.46,.55],time:t,heat:heat*1.05,spin:.25*Math.sin(x*1.7)});
    P.fade=ss(0,.12,x);P.exposure=1.05;P.streak=.6;P.ca=.009+.07*heat*k*(q.calm?0:1);if(!q.calm){P.heat=.004*heat;P.heatC=[.5,.45];}
    const w=ss(.90,1,k);P.flash=v3.mul([1,.80,.60],w*w*(q.calm?.5:2.4));}
  /* --- 6. nothing at all --- */
  hush(t,q,P){const G=this.G,gl=G.gl;G.bind(G.scene);gl.clearColor(0,0,0,1);gl.clear(gl.COLOR_BUFFER_BIT);const x=t-T.hush;P.flash=v3.mul([1,.8,.6],Math.pow(1-ss(0,.16,x),2)*(q.calm?.3:1.6));P.grain=.03;}
  /* --- 7. a table for one, two or three --- */
  feast(t,q,P){const G=this.G,x=t-T.boom,ct=x<7?x:7+11*(1-Math.exp(-(x-7)/26)),sx=t-T.shock,hit=sx>0?Math.exp(-sx*1.25)*ss(0,.06,sx):0;
    const key=ss(T.key-.02,T.key+.10,t)*(1-.45*(1-ss(T.key+.1,T.key+.5,t))),lift=clamp((t-T.lid)/1.7),lf=ease.io(lift);
    // one continuous move: wide on the blast, then in to the plate
    const a=ease.io(clamp((x-2.9)/3.4)),h=ease.io(clamp((t-T.lid+.55)/1.5)),b=ease.io(clamp((t-T.name+.60)/1.7)),id=Math.max(0,t-T.end),dr=q.calm?0:1;
    let pos=L3([.42,1.16,3.15],[.12,1.13,1.12],a),at=L3([.05,1.62,0],[0,1.045,0],a);pos=L3(pos,[-.075,1.045,.485],h);at=L3(at,[.004,.808,.055],h);pos=L3(pos,[.07,1.19,.89],b);at=L3(at,[0,1.035,.02],b);
    const wide=G.aspect>1?ss(1,1.8,G.aspect):0;if(wide){at[1]+=.075*wide*b;at[1]-=.30*wide*(1-a);}else at[1]-=.115*ss(.45,.585,G.aspect)*b;   // short phones: lift the plate clear of the words
    pos=v3.add(pos,[dr*(.018*Math.sin(t*.31)*(1-a*.3)+.035*Math.sin(id*.16)*ss(0,4,id)),dr*.010*Math.sin(t*.23+1),0]);
    const S=shake(t,q.calm?0:.075*Math.exp(-x*1.5)*ss(0,.08,x)+hit*.085,21);pos=v3.add(pos,v3.mul(S,.45));at=v3.add(at,S);
    // the guest leans in and looks around
    const Lk=this.look;if(Lk){const pv=[0,.80,.05],c=Math.cos(Lk.yaw),s=Math.sin(Lk.yaw),ry=p=>[pv[0]+(p[0]-pv[0])*c+(p[2]-pv[2])*s,p[1],pv[2]-(p[0]-pv[0])*s+(p[2]-pv[2])*c];
      const k=clamp(Math.max(Math.abs(Lk.pitch)*1.3,(1-Lk.zoom)*1.6));at=L3(at,[pv[0],pv[1]+.02,pv[2]],k*.85);let d=v3.sub(ry(pos),pv);const r=v3.len(d)*Lk.zoom,e=clamp(Math.asin(clamp(d[1]/v3.len(d),-1,1))+Lk.pitch,.045,1.38),az=Math.atan2(d[0],d[2]);pos=[pv[0]+Math.sin(az)*Math.cos(e)*r,pv[1]+Math.sin(e)*r,pv[2]+Math.cos(az)*Math.cos(e)*r];at=ry(at);}
    const hero=h*(1-b),op={fov:mix(41,42,a)*mix(1,mix(mix(1.34,1.44,b),1.02,hero),wide),aspect:G.aspect,roll:q.calm?0:S[0]*.25},cam=camera(pos,at,{...op,near:.02,far:60}),m=p=>[p[0]*.1,p[1]*.1,7.4+p[2]*.1],cc=camera(m(pos),m(at),{...op,near:.01,far:200});
    const tint=.42*ss(T.name-.25,T.name+1.6,t),[ca,cb,c3]=this.fc;
    this.im.draw(cc,{t:Math.max(.02,ct),time:t,sun:this.isun,tint,ca,cb},q);
    const g=5*Math.exp(-ct*.34)+7*Math.exp(-x*2.2)+.10,ri=hit*Math.sin(sx*46);
    this.tb.draw(cam,this.R,{blur:hero>.02?.020*hero*Math.min(1,G.aspect*1.5):0,time:t,sun:this.isun,lift:lf,key,glow:[g,g*.44,g*.16],cloudH:.42,wind:Math.min(1.25,hit*1.5),flame:t<T.boom+.0?1:Math.max(.12,1-hit*1.4),flagTex:this.flag,flagUp:q.calm?ss(T.name-.2,T.name+.1,t):t<T.name-.15?0:Math.max(0,ease.outBack(clamp((t-T.name+.15)/.55))),steam:this.tb.dish&&this.tb.dish.cold?0:ss(T.lid+.05,T.lid+.6,t)*mix(1.5,1,ss(T.lid+1,T.name+1.5,t)),conf:Math.max(0,t-T.name+.12)*(q.calm?0:1),ca,cb,cc:c3,open:t>T.lid?1:0,rattle:ri,jit:ri*1.4});
    const c0=project(cc,[0,.55,0]);if(x<3&&!q.calm){const r=.04+.42*Math.pow(x,1.15);P.ring=[c0.x,1-c0.y,r,.030*Math.exp(-x*.9)*ss(0,.1,x)];P.ringW=.03+.05*x;}
    P.flash=v3.mul([1,.93,.84],(q.calm?.35:3.4)*Math.exp(-x*6.2));P.exposure=mix(.55,1.0,ss(.8,5,x));P.streak=.55*Math.exp(-x*1.3)+.06;P.bloom=mix(.75,1.05,ss(1,5,x));P.vignette=mix(.8,1,key);P.sat=1.07;P.ca=.009+.03*hit*(q.calm?0:1);}
}

return {PARK,T,LOOP,DEFCON,outline,flagColours,Film};
})();
/* ===== flags ===== */
const $flags=(()=>{
/* ============================================================
   FLAGS — one on the globe for every country eaten, and the map
   that colours them in
   ============================================================ */
const {HEAD,geo,v3,clamp,ease,RAD,TAU}=$gfx;

const VS=`#version 300 es
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec2 aT;
uniform mat4 uVP;uniform vec3 uR,uUp,uCam;uniform float uTime,uAll;uniform vec2 uPop;out vec3 vP,vN;out vec2 vT;out float vW;
void main(){vec3 O=normalize(aP),U=normalize(O+uUp*1.35*max(dot(O,normalize(uCam-O)),0.)),E=normalize(uR-U*dot(uR,U)),F=cross(E,U);float id=floor(aN.z),s=fract(aN.z)*2.*uAll;if(abs(id-uPop.x)<.5)s*=uPop.y;
  float x=aN.x,y=aN.y,w=aT.x<-.5?0.:clamp(x/.085,0.,1.);float ph=x*62.-uTime*4.6+id*1.7,a=.0068*w;vW=cos(ph)*w;
  vec3 p=O*1.0005+U*(y-.004*w*w)*s+E*x*s+F*sin(ph)*a*s;vP=p;vN=normalize(F-E*cos(ph)*.42*w);vT=aT;gl_Position=uVP*vec4(p,1.);}`;
const FS=HEAD+`in vec3 vP,vN;in vec2 vT;in float vW;out vec4 o;uniform sampler2D tA;uniform vec3 uCam,uSun;
void main(){vec3 d=vP-uCam;float L=length(d);d/=L;float b=dot(uCam,d),c=dot(uCam,uCam)-.999,h=b*b-c;if(h>0.&&-b-sqrt(h)<L-.0005)discard;
  vec3 u=normalize(vP);float day=smoothstep(-.12,.18,dot(u,uSun));vec3 al=vT.x<-.5?vec3(.80,.78,.72):pow(texture(tA,vT).rgb,vec3(2.2));
  float sh=.74+.26*vW;o=vec4(al*sh*mix(vec3(.46,.48,.58),vec3(1.30,1.22,1.10),day),1.);}`;

class Flags{
  /* sheet: every flag in one picture, 14 across, in order of country code */
  constructor(G,sheet,codes){this.G=G;this.p=G.prog(VS,FS);this.pop=null;this.key='';this.m=null;this.idx=new Map(codes.map((c,i)=>[c,i]));this.rows=Math.ceil(codes.length/14);this.tex=sheet?G.tex2D(sheet,0,0,{mip:true,aniso:4}):null;}
  /* list: [{code,lat,lon}] */
  set(all){
    if(!this.tex)return;const list=all.filter(c=>this.idx.has(c.code)),key=list.map(c=>c.code+c.lat+c.lon).join();if(key===this.key)return;this.free();this.key=key;const G=this.G;if(!list.length)return;
    const D=list.map(c=>geo(c.lat,c.lon)),out={v:[],i:[]};
    list.forEach((c,k)=>{let near=1;D.forEach((d,j)=>{if(j!==k)near=Math.min(near,Math.acos(clamp(v3.dot(d,D[k]),-1,1)));});const s=clamp(near/.10,.46,1),W=.085,H=W*.70,P=.135,put=(px,py,u,v)=>out.v.push(...D[k],px,py,k+s*.499,u,v);
      let b=out.v.length/8;const r=.0021;put(-r,0,-1,0);put(r,0,-1,0);put(-r,P,-1,0);put(r,P,-1,0);out.i.push(b,b+1,b+2,b+2,b+1,b+3);
      b=out.v.length/8;const nx=8,ny=2,q=this.idx.get(c.code),u0=(q%14+.015)/14,u1=(q%14+.985)/14,v0=((q/14|0)+.02)/this.rows,v1=((q/14|0)+.98)/this.rows;
      for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++)put(r+W*i/nx,P-H*j/ny,u0+(u1-u0)*i/nx,v0+(v1-v0)*j/ny);
      for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){const a=b+j*(nx+1)+i,e=a+nx+1;out.i.push(a,a+1,e,e,a+1,e+1);}});
    this.m=G.mesh(out);this.codes=list.map(c=>c.code);
  }
  free(){const gl=this.G.gl;if(this.m){gl.deleteVertexArray(this.m.vao);this.m.bufs.forEach(b=>gl.deleteBuffer(b));}this.m=null;}
  plant(code){this.pop={code,t:-1};}
  draw(cam,sun,time,all=1){
    if(!this.m||all<=.01)return;const G=this.G;let pi=-9,ps=1;
    if(this.pop){const k=this.codes.indexOf(this.pop.code);if(k>=0){if(this.pop.t<0)this.pop.t=time;const a=time-this.pop.t-.7;pi=k;ps=a<0?0:a>1?1:ease.outBack(a);if(a>1.2)this.pop=null;}}
    G.over();G.use(this.p,{uVP:cam.vp,uR:cam.r,uUp:cam.u,uCam:cam.pos,uSun:sun,uTime:time,uAll:all,uPop:[pi,ps],tA:this.tex});G.draw(this.m);G.done();}
}

/* ---------- which country is where ---------- */
const rings=(B,code)=>(B&&B[code]||[]).map(r=>{let x=0,y=0;const p=[];for(let i=0;i<r.length;i+=2){x+=r[i];y+=r[i+1];p.push([x/50,y/50]);}return p;});
function paint(x,W,H,rs){x.beginPath();for(const p of rs)for(const o of [0,-360,360]){if(o&&!p.some(q=>q[0]+o>=-180&&q[0]+o<=180))continue;p.forEach((q,i)=>{const X=(q[0]+o+180)/360*W,Y=(90-q[1])/180*H;i?x.lineTo(X,Y):x.moveTo(X,Y);});x.closePath();}}
class Atlas{
  constructor(G,borders,all){this.G=G;this.B=borders;this.all=all;this.tex=null;this.key='';}
  /* ground tint: gold where we have eaten, ink where a country is off the list */
  state(eaten,off){const key=[...eaten].join()+'|'+[...off].join();if(key===this.key)return;this.key=key;const G=this.G;if(this.tex){G.gl.deleteTexture(this.tex);this.tex=null;}if(!eaten.size&&!off.size)return;
    const W=2048,H=1024,c=document.createElement('canvas');c.width=W;c.height=H;const x=c.getContext('2d');x.lineJoin='round';
    const dot=(code,f)=>{const s=this.all.find(q=>q.code===code);if(!s)return;x.beginPath();x.arc((s.lon+180)/360*W,(90-s.lat)/180*H,3.2,0,TAU);x.fillStyle=f;x.fill();};
    for(const [set,f,l] of [[off,'rgba(6,8,16,.80)','rgba(90,110,150,.55)'],[eaten,'rgba(255,170,40,.62)','rgba(255,214,120,1)']])for(const code of set){const r=rings(this.B,code);if(!r.length){dot(code,f);continue;}paint(x,W,H,r);x.fillStyle=f;x.fill('evenodd');x.strokeStyle=l;x.lineWidth=1.1;x.stroke();}
    this.tex=G.tex2D(c,0,0,{mip:true,aniso:4,wrapS:G.gl.REPEAT});}
  at(lat,lon){const W=1440,H=720;if(!this.pickC){const c=document.createElement('canvas');c.width=W;c.height=H;const x=c.getContext('2d',{willReadFrequently:true});this.pickC=x;
      this.all.forEach((s,i)=>{const r=rings(this.B,s.code);if(!r.length)return;paint(x,W,H,r);const k=(i+1)*9;x.fillStyle=`rgb(${k>>8&255},${k&255},${(i*37)%256})`;x.fill('evenodd');});}
    const d=this.pickC.getImageData(clamp((lon+180)/360*W|0,0,W-1),clamp((90-lat)/180*H|0,0,H-1),1,1).data;if(d[3]>250){const k=((d[0]<<8|d[1])/9)-1,s=this.all[k];if(s&&Number.isInteger(k)&&d[2]===(k*37)%256)return s;}
    const p=geo(lat,lon);let best=null,bd=Math.cos(3.2*RAD);for(const s of this.all){const q=v3.dot(p,geo(s.lat,s.lon));if(q>bd){bd=q;best=s;}}return best;}
}

return {Flags,Atlas};
})();
/* ===== blast ===== */
const $blast=(()=>{
/* ============================================================
   BLAST — a mushroom cloud wherever a finger lands on the globe
   ============================================================ */
const {HEAD,Mesh,v3,mix,ss,clamp,TAU}=$gfx;
const {VCOMP}=$pad;

const LIFE=9,MAX=7;
/* cloud time against wall time: up in a hurry, then slow */
const clock=a=>3.3*(1-Math.exp(-a*.8))+.72*a;
const size=u=>({rise:.30+4.1*(1-Math.exp(-u*.52)),mr:.10+1.02*(1-Math.exp(-u*.48)),ma:.42+.72*(1-Math.exp(-u*.75)),rb:.5+1.25*(1-Math.exp(-u*.5))});

const GLOW=`float glow(float t){return 34.*exp(-t*1.15)+5.*exp(-t*.30);}
vec3 sunC(float mu){return mix(vec3(2.3,.85,.34),vec3(2.5,2.25,1.95),smoothstep(-.02,.34,mu))*smoothstep(-.13,.05,mu);}`;
/* on the ground: light, scorch and the ring running outwards */
const GV=`#version 300 es
layout(location=0) in vec3 aP;uniform mat4 uVP;uniform vec3 uO,uE,uF;uniform float uR;out vec3 vN;out vec2 vG;
void main(){float a=aP.z*uR;vec3 n=uO*cos(a)+(uE*aP.x+uF*aP.y)*sin(a);vN=n;vG=aP.xy*aP.z;gl_Position=uVP*vec4(n*1.0008,1.);}`;
const GF=HEAD+GLOW+`in vec3 vN;in vec2 vG;out vec4 o;uniform vec3 uCam,uSun;uniform float uT,uAge,uFade,uR,uS,uSeed;
void main(){vec3 n=normalize(vN),v=uCam-n;float f=dot(n,normalize(v));if(f<=0.)discard;f=smoothstep(0.,.22,f);
  f*=smoothstep(1.,.62,length(vG));float r=length(vG)*uR/uS,mu=dot(n,uSun),G=glow(uT);vec2 q=vG*uR/uS;float a=fbm(q*1.6+uSeed),b=fbm(q*4.5-uSeed);
  float Rs=.5+5.6*(1.-exp(-uAge*.95)),w=.16+.34*uAge,s=(r-Rs)/w;float front=exp(-s*s)*exp(-uAge*1.25)*(.35+1.1*b)*smoothstep(.0,.12,uAge);
  float in_=smoothstep(Rs,Rs-2.4,r)*exp(-uAge*1.5)*.35;
  float sc=exp(-r*r*(.62+.5*a))*smoothstep(0.,.5,uT)*(1.-uFade);
  vec3 c=vec3(1.,.50,.18)*G*.075/(.34+r*r*.95)*(.55+.9*a);
  c+=(sunC(mu)*.55+vec3(.05,.06,.10)+vec3(1.,.55,.24)*G*.055)*(front+in_*.4*b);
  c+=vec3(1.,.26,.045)*sc*2.6*exp(-uT*.34)*smoothstep(.46,.74,b);
  o=vec4(c*f,clamp(sc*.62+front*.55,0.,.92)*f);}`;
/* the cloud itself, marched in its own space: y runs up the stalk, one unit is uS earth radii */
const CV=`#version 300 es
uniform vec4 uRect;out vec2 vUv;void main(){vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1);vec2 q=mix(uRect.xy,uRect.zw,p);vUv=q;gl_Position=vec4(q,0.,1.);}`;
const CF=HEAD+GLOW+`in vec2 vUv;out vec4 o;uniform vec3 uPos,uRt,uUp,uFw,uSun,uC;uniform sampler3D tN;uniform float uT,uS,uMu,uFade,uJ,uSeed,uLod;uniform int uSteps;
vec3 bb(float h){return vec3(1.,.20,.035)*smoothstep(.02,.30,h)*1.5*h+vec3(1.,.50,.12)*smoothstep(.25,.62,h)*3.6*h+vec3(1.,.86,.62)*smoothstep(.6,1.05,h)*13.*h;}
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}
float RISE,MR,MA,RB,HB,ST,NT;
void setup(){float t=uT;RISE=.30+4.1*(1.-exp(-t*.52));MR=.10+1.02*(1.-exp(-t*.48));MA=.42+.72*(1.-exp(-t*.75));RB=.5+1.25*(1.-exp(-t*.5));HB=.18+.24*(1.-exp(-t*.6));ST=smoothstep(.25,1.3,t);NT=1.-smoothstep(-.12,.25,uMu);}
/* density; heat for the fire; n.xyz the outward normal of the smooth shape, n.w how open the spot is (low in the cracks between billows) */
float dens(vec3 p,out float heat,out vec4 n){
  float t=uT,r=length(p.xz);heat=0.;n=vec4(0.,1.,0.,1.);vec2 dir=p.xz/max(r,1e-4);float alt=length(p-uC)-1./uS;if(alt<0.)return 0.;
  // cap: a ring rolling over itself and a low dome over its hole; the roll fades out towards the axis, where the rolled lookup would tear into a pinwheel
  vec2 q=vec2(r-MR,p.y-RISE);float l=length(q*vec2(1.,1.25));
  float ang=(t*.42+2.1*(1.-exp(-t*.8)))*smoothstep(1.9,.9,l/MA)*smoothstep(0.,MR,r);vec2 qr=rot(ang)*q;
  vec3 pc=vec3(dir.x*(MR+qr.x),qr.y,dir.y*(MR+qr.x));
  float cap=1.-l/MA,hy=p.y-RISE-.1*MA,sy=MA*(hy>0.?1.:.72),sx=MR+MA*.55;vec2 dm=vec2(r/sx,hy/sy),cn=vec2(q.x,q.y*1.56);float dome=1.-length(dm);
  pc=mix(pc,vec3(p.x,p.y-RISE,p.z),smoothstep(-.1,.1,dome-cap));if(dome>cap){cap=dome;cn=dm/vec2(sx,sy);}   // the dome is not rolled at all: no shear swirl on top
  float sr=.46+.022*t+.62*exp(-alt*1.9)+.34*smoothstep(RISE-1.5,RISE-.1,p.y);float stem=(1.-r/sr)*smoothstep(RISE+.1,RISE-.35,p.y)*smoothstep(-.7,-.1,p.y)*ST*1.25;
  vec3 ps=vec3(p.x,p.y*.8-t*.72,p.z);ps.xz=rot(p.y*.7-t*.22)*ps.xz;
  // the skirt hugs the round ground: height is alt, not y
  float bx=max(r-RB*.45,0.)/(RB*.55+.10),by=(alt-HB*.25)/HB;float base=(1.-sqrt(bx*bx+by*by))*smoothstep(.1,.8,t)*.95;
  float D=cap;vec3 pn=pc;float isCap=1.;vec2 nn=cn;if(stem>D){D=stem;pn=ps;isCap=0.;nn=vec2(1.,0.);}
  if(base>D){D=base;pn=vec3(p.x,alt*1.15-t*.05,p.z)-vec3(dir.x,0.,dir.y)*(t*.16+RB*.55)*smoothstep(0.,.6,r);isCap=0.;nn=vec2(bx,by);}
  if(D<=0.)return 0.;pn+=uSeed;
  // big round lobes on the cap (a lower first octave, its cones rounded off) so the outline is bumpy and the self-shadow has relief to work on
  vec4 a=textureLod(tN,pn*mix(.27,.19,isCap)+.13,uLod*.2),b=textureLod(tN,pn*.62+a.x*.16,uLod*.6),c=textureLod(tN,pn*1.55+b.x*.12,uLod);float lo=1.-(1.-a.g)*(1.-a.g),f=lo*mix(.44,.54,isCap)+b.g*mix(.36,.30,isCap)+c.g*mix(.20,.16,isCap);f=clamp((f-mix(.53,.56,isCap))/.30,0.,1.);
  float e=min(D,.95)*1.28-(1.-f)*mix(mix(1.02,.86,isCap),.34,exp(-t*1.4))-uFade*(.55+.75*(1.-f));float d=clamp(e*11.,0.,1.)*(1.-uFade*.6);
  // at night the fire is all there is to see, so it dies more slowly there
  float deep=clamp(D*1.5,0.,1.),cool=exp(-t*mix(.27,.235,isCap)*(1.-.36*NT)),crack=smoothstep(.38,.0,f);
  // crusts on the billows cool first, the cracks between them stay on fire
  heat=cool*(.02+1.4*crack*smoothstep(.06,.4,D)+.3*deep*crack)*mix(.85,1.1,isCap)*(1.+(.2+.45*NT)*smoothstep(.1,-.6,(p.y-RISE)/MA)*isCap)*(1.-.7*smoothstep(MR-.2*MA,MR+.8*MA,r)*smoothstep(-.4,.2,q.y/MA)*isCap)+exp(-t*2.1)*(.15+.85*crack)+NT*cool*(1.-isCap)*.13*smoothstep(.1,.6,D)*(.2+crack);
  heat=min(heat,mix(9.,.6,NT*smoothstep(1.4,2.6,t)));   // night: red and orange fire once the flash is over, never an even white-yellow glow
  heat*=mix(1.,0.,step(.5,base/max(D,1e-3))*smoothstep(.5,1.2,t));n=vec4(dir.x*nn.x,nn.y,dir.y*nn.x,mix(.2,1.,smoothstep(.1,.8,f)));return d;}
vec2 ball(vec3 ro,vec3 rd,vec3 c,float r){vec3 q=ro-c;float b=dot(q,rd),h=b*b-dot(q,q)+r*r;if(h<0.)return vec2(1e9,-1e9);h=sqrt(h);return vec2(-b-h,-b+h);}
void main(){setup();vec3 ro=uPos,rd=normalize(uFw+uRt*vUv.x+uUp*vUv.y);o=vec4(0.,0.,0.,1.);
  vec2 A=ball(ro,rd,vec3(0.,RISE,0.),MR+MA*1.06),B=ball(ro,rd,vec3(0.),RB*1.10+.2),W=ball(ro,rd,uC,1./uS);
  float t0=max(min(A.x,B.x),0.),t1=max(A.y,B.y);{vec2 C=ball(ro,rd,vec3(0.,RISE*.5,0.),RISE*.5+.5);t0=min(t0,max(C.x,0.));t1=max(t1,C.y);}
  if(W.y>W.x&&W.x>0.)t1=min(t1,W.x);if(t1<=t0)return;
  float ds=clamp((t1-t0)/float(uSteps),.07,.17),tr=1.;vec3 S=vec3(0.);float t=t0+ds*fract(ign(gl_FragCoord.xy)+uJ),was=0.,G=glow(uT),dum;vec4 nf,dn;vec3 lc=vec3(0.,RISE,0.),sc=sunC(uMu);float day=smoothstep(-.12,.25,uMu);
  for(int i=0;i<uSteps*2;i++){if(t>t1||tr<.02)break;vec3 p=ro+rd*t;float H,d=dens(p,H,nf);
    if(d>.01&&was<.5){float a=t-ds*1.25,b=t;for(int k=0;k<2;k++){float m=(a+b)*.5;if(dens(ro+rd*m,H,nf)>.01)b=m;else a=m;}t=max(b,t0)+ds*.08;p=ro+rd*t;d=max(dens(p,H,nf),.02);was=1.;}
    if(d>.01){vec3 n=normalize(nf.xyz+vec3(0.,1e-4,0.));float s1=dens(p+uSun*.16,dum,dn),s2=dens(p+uSun*.55,dum,dn);float sh=exp(-(s1*2.1+s2*4.2)*1.05);
      // occlusion: whatever lies just outside along the smooth normal, so creases between billows and the rolled rim go dark
      float oc=dens(p+n*.30,dum,dn),ao=exp(-oc*1.7)*nf.w,lit=.08+1.15*ao*(.55+.45*n.y),edge=.4+.6*smoothstep(.05,.6,abs(dot(n,rd)));vec3 al=mix(vec3(.34,.27,.235),vec3(.52,.455,.42),smoothstep(1.,7.5,uT)),lv=lc-p;float d2=dot(lv,lv);
      // sky and the fireball's light both fall off into the creases, so each billow reads round
      vec3 col=al*(sc*sh*.92*mix(.55,1.,nf.w)+(mix(vec3(.13,.125,.14),vec3(.17,.21,.30),day)+vec3(1.,.40,.12)*G*.20*(1.+.8*NT)/(.35+d2*.75)*mix(1.,.5,nf.w))*lit);
      // night: a cool moon and starlight from high on one side, and a rim along the outline so the smoke stands out against black space
      float mo=max(dot(n,normalize(vec3(-.6,.65,-.45))),0.),fr=1.-abs(dot(n,rd));col+=al*NT*vec3(.29,.30,.36)*(mo*.6+fr*fr*(.35+mo)*1.4)*exp(-oc*1.2);
      col+=vec3(1.,.40,.12)*G*.020*(1.+2.5*NT)*exp(-max(p.y,0.)*3.)*smoothstep(2.5,.2,length(p.xz));
      col+=bb(H*mix(1.,.80,smoothstep(.5,2.2,uT))*edge)*1.05;float al_=1.-exp(-d*ds*13.);S+=tr*al_*col;tr*=1.-al_;t+=ds;}
    else{t+=ds*1.25;was=0.;}}
  o=vec4(S,tr);}`;

class Blasts{
  constructor(G,noise){this.G=G;this.noise=noise;this.pg=G.prog(GV,GF);this.pc=G.prog(CV,CF);this.po=G.prog(CV,VCOMP.replace('uniform sampler2D t;uniform vec2 px;void main(){','uniform sampler2D t;uniform vec2 px;void main(){vec2 vUv=vUv*.5+.5;'));
    const m={v:[],i:[]},n=56,k=9;for(let j=0;j<=k;j++)for(let i=0;i<=n;i++)m.v.push(Math.cos(i/n*TAU),Math.sin(i/n*TAU),j/k,0,0,0,0,0);for(let j=0;j<k;j++)for(let i=0;i<n;i++){const a=j*(n+1)+i,b=a+n+1;m.i.push(a,a+1,b,b,a+1,b+1);}
    this.disc=G.mesh(m);this.list=[];this.low=0;this.late=[];this.fr=0;}
  get live(){return this.list.length>0;}
  add(dir,now){const L=this.list;while(L.length>=MAX)L.shift();if(L.length>=MAX-2)L[0].off=Math.min(L[0].off,now+.1);L.push({o:v3.norm(dir),t:now,off:now+LIFE-3,seed:Math.random()*7,big:.9+Math.random()*.22});}
  /* frames arriving late: coarser clouds from here on */
  pace(ms){if(ms>200)return;this.late.push(ms);if(this.late.length<20)return;const m=this.late.sort((a,b)=>a-b)[10];this.late=[];if(m>24&&this.low<1||m>40&&this.low<2)this.low++;}
  target(){const G=this.G,d=2+this.low,w=Math.ceil(G.W/d),h=Math.ceil(G.H/d);if(!this.rt||this.rt.w!==w||this.rt.h!==h){G.free(this.rt);this.rt=G.target(w,h);}return this.rt;}
  /* returns what the lens should do: a ring through the picture and a short flash */
  draw(cam,sun,now,scale=1){
    this.list=this.list.filter(b=>now<b.off+3&&now>=b.t-.5);if(!this.list.length)return null;
    const G=this.G,gl=G.gl,rt=this.target(),steps=[40,30,22][this.low];this.fr++;const jobs=[];let lens=null;gl.disable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);
    for(const b of this.list){const O=b.o,see=v3.dot(O,cam.pos),age=Math.max(0,now-b.t);if(see<.55)continue;
      const u=clock(age)+.03,s=scale*b.big,z=size(u),fade=ss(b.off,b.off+3,now),up=O;
      // cloud space: y is O, so the ground frame and the cloud frame are one
      const X=v3.norm(v3.mad(cam.r,up,-v3.dot(cam.r,up))),Z=v3.cross(X,up),to=a=>[v3.dot(a,X),v3.dot(a,up),v3.dot(a,Z)],mu=v3.dot(O,sun),R=Math.min(1.1,8.2*s);
      if(see>.8){G.blend('pre');G.use(this.pg,{uVP:cam.vp,uO:O,uE:X,uF:Z,uR:R,uS:s,uCam:cam.pos,uSun:sun,uT:u,uAge:age,uFade:fade,uSeed:b.seed});G.draw(this.disc);}
      let x0=1,y0=1,x1=-1,y1=-1;for(const [h,r] of [[0,z.rb*1.1+.2],[z.rise,z.mr+z.ma*1.06]]){const p=v3.mad(O,up,h*s),d=v3.sub(p,cam.pos),w=v3.dot(d,cam.f);if(w<=.02)continue;const cx=v3.dot(d,cam.r)/w/cam.tx,cy=v3.dot(d,cam.u)/w/cam.ty,q=r*s/w*1.1;x0=Math.min(x0,cx-q/cam.tx);x1=Math.max(x1,cx+q/cam.tx);y0=Math.min(y0,cy-q/cam.ty);y1=Math.max(y1,cy+q/cam.ty);}
      x0=clamp(x0,-1,1);x1=clamp(x1,-1,1);y0=clamp(y0,-1,1);y1=clamp(y1,-1,1);if(x1<=x0||y1<=y0)continue;
      jobs.push({far:-v3.dot(v3.sub(O,cam.pos),cam.f),rect:[x0,y0,x1,y1],set:{uPos:v3.mul(to(v3.sub(cam.pos,O)),1/s),uRt:to(cam.rt),uUp:to(cam.up),uFw:to(cam.f),uSun:to(sun),uC:v3.mul(to(O),-1/s),uT:u,uS:s,uMu:mu,uFade:fade,uSeed:b.seed}});
      if(age<1.1&&see>1){const d=v3.sub(O,cam.pos),w=v3.dot(d,cam.f);lens={at:[v3.dot(d,cam.r)/w/cam.tx*.5+.5,v3.dot(d,cam.u)/w/cam.ty*.5+.5],age};}}
    if(jobs.length){jobs.sort((a,b)=>a.far-b.far);const U=jobs.reduce((a,j)=>[Math.min(a[0],j.rect[0]),Math.min(a[1],j.rect[1]),Math.max(a[2],j.rect[2]),Math.max(a[3],j.rect[3])],[1,1,-1,-1]),px=[1/rt.w,1/rt.h];
      G.bind(rt);G.blend(null);gl.clearColor(0,0,0,1);gl.clear(gl.COLOR_BUFFER_BIT);gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.ONE,gl.SRC_ALPHA,gl.ZERO,gl.SRC_ALPHA);
      for(const j of jobs){G.use(this.pc,{...j.set,uRect:j.rect,tN:this.noise,uSteps:steps,uJ:this.fr*.61803%1,uLod:.9+this.low*.5});G.sprites(1);}
      G.bind(G.scene);G.blend('vol');G.use(this.po,{t:rt.tex,px,uRect:[Math.max(-1,U[0]-4*px[0]),Math.max(-1,U[1]-4*px[1]),Math.min(1,U[2]+4*px[0]),Math.min(1,U[3]+4*px[1])]});G.sprites(1);G.blend(null);}
    G.blend(null);return lens;
  }
}

return {Blasts};
})();
/* ===== data ===== */
const $data=(()=>{
/* the world: 197 kitchens, capital coordinates */
const SEED=[
 // ——— AFRICA ———
 {name:'Algeria',code:'DZ',lat:36.75,lon:3.04,dish:'COUSCOUS · CHAKHCHOUKHA',cont:'AFRICA'},
 {name:'Angola',code:'AO',lat:-8.84,lon:13.23,dish:'MUAMBA DE GALINHA · FUNGE',cont:'AFRICA'},
 {name:'Benin',code:'BJ',lat:6.50,lon:2.60,dish:'KULI-KULI · AKASSA',cont:'AFRICA'},
 {name:'Botswana',code:'BW',lat:-24.65,lon:25.91,dish:'SESWAA · BOGOBE',cont:'AFRICA'},
 {name:'Burkina Faso',code:'BF',lat:12.37,lon:-1.52,dish:'RIZ GRAS · TÔ',cont:'AFRICA'},
 {name:'Burundi',code:'BI',lat:-3.43,lon:29.93,dish:'BOKO BOKO · BEANS & PLANTAIN',cont:'AFRICA'},
 {name:'Cabo Verde',code:'CV',lat:14.92,lon:-23.51,dish:'CACHUPA · PASTÉIS',cont:'AFRICA'},
 {name:'Cameroon',code:'CM',lat:3.85,lon:11.50,dish:'NDOLÉ · POULET DG',cont:'AFRICA'},
 {name:'Central African Republic',code:'CF',lat:4.39,lon:18.56,dish:'KANDA TI NYMA · GOZO',cont:'AFRICA'},
 {name:'Chad',code:'TD',lat:12.11,lon:15.05,dish:'LA BOULE · DARABA',cont:'AFRICA'},
 {name:'Comoros',code:'KM',lat:-11.70,lon:43.26,dish:'LANGOUSTE À LA VANILLE · MKATRA',cont:'AFRICA'},
 {name:'Republic of the Congo',code:'CG',lat:-4.27,lon:15.27,dish:'POULET MOAMBÉ · SAKA SAKA',cont:'AFRICA'},
 {name:'DR Congo',code:'CD',lat:-4.32,lon:15.31,dish:'POULET MOAMBÉ · FUFU',cont:'AFRICA'},
 {name:"Côte d'Ivoire",code:'CI',lat:6.83,lon:-5.29,dish:'ATTIÉKÉ · KEDJENOU',cont:'AFRICA'},
 {name:'Djibouti',code:'DJ',lat:11.59,lon:43.15,dish:'SKOUDEHKARIS · FAH-FAH',cont:'AFRICA'},
 {name:'Egypt',code:'EG',lat:30.04,lon:31.24,dish:'KOSHARI · FUL MEDAMES',cont:'AFRICA'},
 {name:'Equatorial Guinea',code:'GQ',lat:3.75,lon:8.78,dish:'SUCCOTASH · PEPE SOUP',cont:'AFRICA'},
 {name:'Eritrea',code:'ER',lat:15.34,lon:38.93,dish:'ZIGNI · INJERA',cont:'AFRICA'},
 {name:'Eswatini',code:'SZ',lat:-26.32,lon:31.13,dish:'SISHWALA · EMASI',cont:'AFRICA'},
 {name:'Ethiopia',code:'ET',lat:9.03,lon:38.74,dish:'DORO WAT · INJERA',cont:'AFRICA'},
 {name:'Gabon',code:'GA',lat:0.42,lon:9.47,dish:'POULET NYEMBWE · ATANGA',cont:'AFRICA'},
 {name:'Gambia',code:'GM',lat:13.45,lon:-16.58,dish:'DOMODA · BENACHIN',cont:'AFRICA'},
 {name:'Ghana',code:'GH',lat:5.60,lon:-0.19,dish:'JOLLOF · WAAKYE · FUFU',cont:'AFRICA'},
 {name:'Guinea',code:'GN',lat:9.64,lon:-13.58,dish:'POULET YASSA · FONIO',cont:'AFRICA'},
 {name:'Guinea-Bissau',code:'GW',lat:11.86,lon:-15.60,dish:'JOLLOF · CALDO',cont:'AFRICA'},
 {name:'Kenya',code:'KE',lat:-1.29,lon:36.82,dish:'NYAMA CHOMA · UGALI',cont:'AFRICA'},
 {name:'Lesotho',code:'LS',lat:-29.31,lon:27.48,dish:'PAPA · MOROHO',cont:'AFRICA'},
 {name:'Liberia',code:'LR',lat:6.30,lon:-10.80,dish:'JOLLOF · PALM BUTTER',cont:'AFRICA'},
 {name:'Libya',code:'LY',lat:32.89,lon:13.19,dish:'BAZIN · COUSCOUS',cont:'AFRICA'},
 {name:'Madagascar',code:'MG',lat:-18.88,lon:47.51,dish:'ROMAZAVA · RAVITOTO',cont:'AFRICA'},
 {name:'Malawi',code:'MW',lat:-13.96,lon:33.79,dish:'NSIMA · CHAMBO',cont:'AFRICA'},
 {name:'Mali',code:'ML',lat:12.64,lon:-8.00,dish:'TIGUADÈGUÈNA · JOLLOF',cont:'AFRICA'},
 {name:'Mauritania',code:'MR',lat:18.08,lon:-15.98,dish:'THIEBOUDIENNE · MÉCHOUI',cont:'AFRICA'},
 {name:'Mauritius',code:'MU',lat:-20.16,lon:57.50,dish:'DHOLL PURI · ROUGAILLE',cont:'AFRICA'},
 {name:'Morocco',code:'MA',lat:34.02,lon:-6.84,dish:'LAMB TAGINE · COUSCOUS ROYALE',cont:'AFRICA'},
 {name:'Mozambique',code:'MZ',lat:-25.97,lon:32.58,dish:'PERI-PERI CHICKEN · MATAPA',cont:'AFRICA'},
 {name:'Namibia',code:'NA',lat:-22.56,lon:17.08,dish:'KAPANA · POTJIEKOS',cont:'AFRICA'},
 {name:'Niger',code:'NE',lat:13.51,lon:2.11,dish:'DAMBOU · TÔ',cont:'AFRICA'},
 {name:'Nigeria',code:'NG',lat:9.06,lon:7.49,dish:'JOLLOF RICE · SUYA',cont:'AFRICA'},
 {name:'Rwanda',code:'RW',lat:-1.94,lon:30.06,dish:'BROCHETTES · UBUGALI',cont:'AFRICA'},
 {name:'São Tomé and Príncipe',code:'ST',lat:0.34,lon:6.73,dish:'CALULU · BANANA',cont:'AFRICA'},
 {name:'Senegal',code:'SN',lat:14.72,lon:-17.47,dish:'THIEBOUDIENNE · YASSA',cont:'AFRICA'},
 {name:'Seychelles',code:'SC',lat:-4.62,lon:55.45,dish:'OCTOPUS CURRY · GRILLED FISH',cont:'AFRICA'},
 {name:'Sierra Leone',code:'SL',lat:8.48,lon:-13.23,dish:'CASSAVA LEAF · JOLLOF',cont:'AFRICA'},
 {name:'Somalia',code:'SO',lat:2.05,lon:45.34,dish:'BARIIS · SUQAAR',cont:'AFRICA'},
 {name:'South Africa',code:'ZA',lat:-25.75,lon:28.19,dish:'BRAAI · BUNNY CHOW',cont:'AFRICA'},
 {name:'South Sudan',code:'SS',lat:4.85,lon:31.58,dish:'KISRA · ASSEEDA',cont:'AFRICA'},
 {name:'Sudan',code:'SD',lat:15.50,lon:32.56,dish:'FUL MEDAMES · KISRA',cont:'AFRICA'},
 {name:'Tanzania',code:'TZ',lat:-6.16,lon:35.75,dish:'UGALI · NYAMA CHOMA',cont:'AFRICA'},
 {name:'Togo',code:'TG',lat:6.13,lon:1.22,dish:'FUFU · AKUME',cont:'AFRICA'},
 {name:'Tunisia',code:'TN',lat:36.81,lon:10.18,dish:'COUSCOUS · BRIK',cont:'AFRICA'},
 {name:'Uganda',code:'UG',lat:0.35,lon:32.58,dish:'MATOOKE · ROLEX',cont:'AFRICA'},
 {name:'Zambia',code:'ZM',lat:-15.42,lon:28.28,dish:'NSHIMA · KAPENTA',cont:'AFRICA'},
 {name:'Zimbabwe',code:'ZW',lat:-17.83,lon:31.05,dish:'SADZA · NYAMA',cont:'AFRICA'},
 // ——— ASIA ———
 {name:'Afghanistan',code:'AF',lat:34.53,lon:69.17,dish:'KABULI PULAO · MANTU',cont:'ASIA'},
 {name:'Armenia',code:'AM',lat:40.18,lon:44.51,dish:'KHOROVATS · DOLMA',cont:'ASIA'},
 {name:'Azerbaijan',code:'AZ',lat:40.41,lon:49.87,dish:'PLOV · DOLMA',cont:'ASIA'},
 {name:'Bahrain',code:'BH',lat:26.23,lon:50.59,dish:'MACHBOOS · MUHAMMAR',cont:'ASIA'},
 {name:'Bangladesh',code:'BD',lat:23.81,lon:90.41,dish:'KACCHI BIRYANI · HILSA CURRY',cont:'ASIA'},
 {name:'Bhutan',code:'BT',lat:27.47,lon:89.64,dish:'EMA DATSHI · RED RICE',cont:'ASIA'},
 {name:'Brunei',code:'BN',lat:4.89,lon:114.94,dish:'AMBUYAT · NASI KATOK',cont:'ASIA'},
 {name:'Cambodia',code:'KH',lat:11.56,lon:104.92,dish:'FISH AMOK · LOK LAK',cont:'ASIA'},
 {name:'China',code:'CN',lat:39.90,lon:116.40,dish:'PEKING DUCK · MAPO TOFU',cont:'ASIA'},
 {name:'Cyprus',code:'CY',lat:35.17,lon:33.36,dish:'HALLOUMI · SOUVLA',cont:'ASIA'},
 {name:'Georgia',code:'GE',lat:41.72,lon:44.83,dish:'KHACHAPURI · KHINKALI',cont:'ASIA'},
 {name:'India',code:'IN',lat:28.61,lon:77.21,dish:'BUTTER CHICKEN · DOSA',cont:'ASIA'},
 {name:'Indonesia',code:'ID',lat:-6.21,lon:106.85,dish:'NASI GORENG · RENDANG',cont:'ASIA'},
 {name:'Iran',code:'IR',lat:35.69,lon:51.39,dish:'GHORMEH SABZI · KOOBIDEH',cont:'ASIA'},
 {name:'Iraq',code:'IQ',lat:33.31,lon:44.36,dish:'MASGOUF · DOLMA',cont:'ASIA'},
 {name:'Israel',code:'IL',lat:31.77,lon:35.22,dish:'SHAKSHUKA · SABICH',cont:'ASIA'},
 {name:'Japan',code:'JP',lat:35.68,lon:139.69,dish:'TONKOTSU RAMEN · OMAKASE SUSHI',cont:'ASIA'},
 {name:'Jordan',code:'JO',lat:31.95,lon:35.93,dish:'MANSAF · MAQLUBA',cont:'ASIA'},
 {name:'Kazakhstan',code:'KZ',lat:51.17,lon:71.45,dish:'BESHBARMAK · KAZY',cont:'ASIA'},
 {name:'Kuwait',code:'KW',lat:29.38,lon:47.99,dish:'MACHBOOS · GERS OGAILY',cont:'ASIA'},
 {name:'Kyrgyzstan',code:'KG',lat:42.87,lon:74.59,dish:'BESHBARMAK · LAGMAN',cont:'ASIA'},
 {name:'Laos',code:'LA',lat:17.97,lon:102.63,dish:'LARB · KHAO NIAW',cont:'ASIA'},
 {name:'Lebanon',code:'LB',lat:33.89,lon:35.50,dish:'MEZZE · SHAWARMA',cont:'ASIA'},
 {name:'Malaysia',code:'MY',lat:3.14,lon:101.69,dish:'NASI LEMAK · LAKSA',cont:'ASIA'},
 {name:'Maldives',code:'MV',lat:4.17,lon:73.51,dish:'MAS HUNI · GARUDHIYA',cont:'ASIA'},
 {name:'Mongolia',code:'MN',lat:47.89,lon:106.91,dish:'BUUZ · KHORKHOG',cont:'ASIA'},
 {name:'Myanmar',code:'MM',lat:19.76,lon:96.08,dish:'MOHINGA · LAPHET THOKE',cont:'ASIA'},
 {name:'Nepal',code:'NP',lat:27.72,lon:85.32,dish:'MOMO · DAL BHAT',cont:'ASIA'},
 {name:'North Korea',code:'KP',lat:39.04,lon:125.76,dish:'NAENGMYEON · KIMCHI',cont:'ASIA'},
 {name:'Oman',code:'OM',lat:23.59,lon:58.41,dish:'SHUWA · MAJBOOS',cont:'ASIA'},
 {name:'Pakistan',code:'PK',lat:33.68,lon:73.05,dish:'NIHARI · SEEKH KEBAB',cont:'ASIA'},
 {name:'Palestine',code:'PS',lat:31.90,lon:35.20,dish:'MAQLUBA · MUSAKHAN',cont:'ASIA'},
 {name:'Philippines',code:'PH',lat:14.60,lon:120.98,dish:'ADOBO · SISIG',cont:'ASIA'},
 {name:'Qatar',code:'QA',lat:25.29,lon:51.53,dish:'MACHBOOS · BALALEET',cont:'ASIA'},
 {name:'Saudi Arabia',code:'SA',lat:24.71,lon:46.68,dish:'KABSA · JAREESH',cont:'ASIA'},
 {name:'Singapore',code:'SG',lat:1.35,lon:103.82,dish:'CHILLI CRAB · HAINANESE CHICKEN RICE',cont:'ASIA'},
 {name:'South Korea',code:'KR',lat:37.57,lon:126.98,dish:'KOREAN BBQ · KIMCHI JJIGAE',cont:'ASIA'},
 {name:'Sri Lanka',code:'LK',lat:6.90,lon:79.86,dish:'RICE & CURRY · HOPPERS',cont:'ASIA'},
 {name:'Syria',code:'SY',lat:33.51,lon:36.29,dish:'KIBBEH · FATTOUSH',cont:'ASIA'},
 {name:'Taiwan',code:'TW',lat:25.03,lon:121.57,dish:'BEEF NOODLE SOUP · XIAO LONG BAO',cont:'ASIA'},
 {name:'Tajikistan',code:'TJ',lat:38.56,lon:68.79,dish:'QURUTOB · OSH',cont:'ASIA'},
 {name:'Thailand',code:'TH',lat:13.76,lon:100.50,dish:'PAD KRAPOW · KHAO SOI',cont:'ASIA'},
 {name:'Timor-Leste',code:'TL',lat:-8.56,lon:125.56,dish:'IKAN SABUKO · BATAR DAAN',cont:'ASIA'},
 {name:'Turkey',code:'TR',lat:39.93,lon:32.86,dish:'ISKENDER KEBAB · LAHMACUN',cont:'ASIA'},
 {name:'Turkmenistan',code:'TM',lat:37.96,lon:58.33,dish:'PLOV · DOGRAMA',cont:'ASIA'},
 {name:'United Arab Emirates',code:'AE',lat:24.45,lon:54.38,dish:'MACHBOOS · HAREES',cont:'ASIA'},
 {name:'Uzbekistan',code:'UZ',lat:41.30,lon:69.24,dish:'PLOV · SAMSA',cont:'ASIA'},
 {name:'Vietnam',code:'VN',lat:21.03,lon:105.85,dish:'PHỞ BÒ · BÁNH MÌ',cont:'ASIA'},
 {name:'Yemen',code:'YE',lat:15.37,lon:44.19,dish:'SALTAH · MANDI',cont:'ASIA'},
 // ——— EUROPE ———
 {name:'Albania',code:'AL',lat:41.33,lon:19.82,dish:'TAVË KOSI · BYREK',cont:'EUROPE'},
 {name:'Andorra',code:'AD',lat:42.51,lon:1.52,dish:'TRINXAT · ESCUDELLA',cont:'EUROPE'},
 {name:'Austria',code:'AT',lat:48.21,lon:16.37,dish:'WIENER SCHNITZEL · SACHERTORTE',cont:'EUROPE'},
 {name:'Belarus',code:'BY',lat:53.90,lon:27.57,dish:'DRANIKI · MACHANKA',cont:'EUROPE'},
 {name:'Belgium',code:'BE',lat:50.85,lon:4.35,dish:'MOULES-FRITES · WAFFLES',cont:'EUROPE'},
 {name:'Bosnia and Herzegovina',code:'BA',lat:43.86,lon:18.41,dish:'ĆEVAPI · BUREK',cont:'EUROPE'},
 {name:'Bulgaria',code:'BG',lat:42.70,lon:23.32,dish:'BANITSA · SHOPSKA SALAD',cont:'EUROPE'},
 {name:'Croatia',code:'HR',lat:45.81,lon:15.98,dish:'PEKA · ČEVAPI',cont:'EUROPE'},
 {name:'Czechia',code:'CZ',lat:50.08,lon:14.44,dish:'SVÍČKOVÁ · TRDELNÍK',cont:'EUROPE'},
 {name:'Denmark',code:'DK',lat:55.68,lon:12.57,dish:'SMØRREBRØD · FRIKADELLER',cont:'EUROPE'},
 {name:'Estonia',code:'EE',lat:59.44,lon:24.75,dish:'VERIVORST · MULGIPUDER',cont:'EUROPE'},
 {name:'Finland',code:'FI',lat:60.17,lon:24.94,dish:'KARJALANPIIRAKKA · SALMON SOUP',cont:'EUROPE'},
 {name:'France',code:'FR',lat:48.86,lon:2.35,dish:'CONFIT DE CANARD · STEAK FRITES',cont:'EUROPE'},
 {name:'Germany',code:'DE',lat:52.52,lon:13.40,dish:'SCHNITZEL · CURRYWURST',cont:'EUROPE'},
 {name:'Greece',code:'GR',lat:37.98,lon:23.73,dish:'SOUVLAKI · MOUSSAKA',cont:'EUROPE'},
 {name:'Hungary',code:'HU',lat:47.50,lon:19.04,dish:'GOULASH · LÁNGOS',cont:'EUROPE'},
 {name:'Iceland',code:'IS',lat:64.15,lon:-21.94,dish:'LAMB SOUP · PLOKKFISKUR',cont:'EUROPE'},
 {name:'Ireland',code:'IE',lat:53.35,lon:-6.26,dish:'IRISH STEW · BOXTY',cont:'EUROPE'},
 {name:'Italy',code:'IT',lat:41.90,lon:12.50,dish:'CACIO E PEPE · WOOD-FIRED PIZZA',cont:'EUROPE'},
 {name:'Kosovo',code:'XK',lat:42.66,lon:21.16,dish:'FLIA · PETULLA',cont:'EUROPE'},
 {name:'Latvia',code:'LV',lat:56.95,lon:24.11,dish:'GREY PEAS · RUPJMAIZE',cont:'EUROPE'},
 {name:'Liechtenstein',code:'LI',lat:47.14,lon:9.52,dish:'KÄSKNÖPFLE · RIBEL',cont:'EUROPE'},
 {name:'Lithuania',code:'LT',lat:54.69,lon:25.28,dish:'CEPELINAI · ŠALTIBARŠČIAI',cont:'EUROPE'},
 {name:'Luxembourg',code:'LU',lat:49.61,lon:6.13,dish:'JUDD MAT GAARDEBOUNEN',cont:'EUROPE'},
 {name:'Malta',code:'MT',lat:35.90,lon:14.51,dish:'FENKATA · PASTIZZI',cont:'EUROPE'},
 {name:'Moldova',code:'MD',lat:47.01,lon:28.86,dish:'MĂMĂLIGĂ · SARMALE',cont:'EUROPE'},
 {name:'Monaco',code:'MC',lat:43.74,lon:7.42,dish:'BARBAGIUAN · SOCCA',cont:'EUROPE'},
 {name:'Montenegro',code:'ME',lat:42.44,lon:19.26,dish:'NJEGUŠKI PRŠUT · KAČAMAK',cont:'EUROPE'},
 {name:'Netherlands',code:'NL',lat:52.37,lon:4.90,dish:'STAMPPOT · BITTERBALLEN',cont:'EUROPE'},
 {name:'North Macedonia',code:'MK',lat:41.99,lon:21.43,dish:'TAVČE GRAVČE · AJVAR',cont:'EUROPE'},
 {name:'Norway',code:'NO',lat:59.91,lon:10.75,dish:'FÅRIKÅL · LUTEFISK',cont:'EUROPE'},
 {name:'Poland',code:'PL',lat:52.23,lon:21.01,dish:'PIEROGI · ŻUREK',cont:'EUROPE'},
 {name:'Portugal',code:'PT',lat:38.72,lon:-9.14,dish:'BACALHAU · FRANCESINHA',cont:'EUROPE'},
 {name:'Romania',code:'RO',lat:44.43,lon:26.10,dish:'SARMALE · MICI',cont:'EUROPE'},
 {name:'Russia',code:'RU',lat:55.75,lon:37.62,dish:'BORSCHT · PELMENI',cont:'EUROPE'},
 {name:'San Marino',code:'SM',lat:43.94,lon:12.45,dish:'TORTA TRE MONTI · PIADINA',cont:'EUROPE'},
 {name:'Serbia',code:'RS',lat:44.79,lon:20.45,dish:'ĆEVAPI · SARMA',cont:'EUROPE'},
 {name:'Slovakia',code:'SK',lat:48.15,lon:17.11,dish:'BRYNDZOVÉ HALUŠKY',cont:'EUROPE'},
 {name:'Slovenia',code:'SI',lat:46.06,lon:14.51,dish:'POTICA · ŠTRUKLJI',cont:'EUROPE'},
 {name:'Spain',code:'ES',lat:40.42,lon:-3.70,dish:'PAELLA · JAMÓN IBÉRICO',cont:'EUROPE'},
 {name:'Sweden',code:'SE',lat:59.33,lon:18.07,dish:'MEATBALLS · GRAVLAX',cont:'EUROPE'},
 {name:'Switzerland',code:'CH',lat:46.95,lon:7.45,dish:'FONDUE · RÖSTI',cont:'EUROPE'},
 {name:'Ukraine',code:'UA',lat:50.45,lon:30.52,dish:'BORSCHT · VARENYKY',cont:'EUROPE'},
 {name:'United Kingdom',code:'GB',lat:51.50,lon:-0.12,dish:'SUNDAY ROAST · FISH & CHIPS',cont:'EUROPE'},
 {name:'Vatican City',code:'VA',lat:41.90,lon:12.45,dish:'ROMAN CUISINE · CACIO E PEPE',cont:'EUROPE'},
 // ——— NORTH AMERICA & CARIBBEAN ———
 {name:'Antigua and Barbuda',code:'AG',lat:17.12,lon:-61.85,dish:'FUNGEE · PEPPERPOT',cont:'N AMERICA'},
 {name:'Bahamas',code:'BS',lat:25.06,lon:-77.35,dish:'CONCH FRITTERS · ROCK LOBSTER',cont:'N AMERICA'},
 {name:'Barbados',code:'BB',lat:13.10,lon:-59.62,dish:'COU-COU & FLYING FISH',cont:'N AMERICA'},
 {name:'Belize',code:'BZ',lat:17.25,lon:-88.77,dish:'RICE & BEANS · STEW CHICKEN',cont:'N AMERICA'},
 {name:'Canada',code:'CA',lat:45.42,lon:-75.70,dish:'POUTINE · TOURTIÈRE',cont:'N AMERICA'},
 {name:'Costa Rica',code:'CR',lat:9.93,lon:-84.08,dish:'GALLO PINTO · CASADO',cont:'N AMERICA'},
 {name:'Cuba',code:'CU',lat:23.11,lon:-82.37,dish:'ROPA VIEJA · CUBANO',cont:'N AMERICA'},
 {name:'Dominica',code:'DM',lat:15.30,lon:-61.39,dish:'MOUNTAIN CHICKEN · CALLALOO',cont:'N AMERICA'},
 {name:'Dominican Republic',code:'DO',lat:18.49,lon:-69.93,dish:'LA BANDERA · MANGÚ',cont:'N AMERICA'},
 {name:'El Salvador',code:'SV',lat:13.69,lon:-89.22,dish:'PUPUSAS · YUCA FRITA',cont:'N AMERICA'},
 {name:'Grenada',code:'GD',lat:12.06,lon:-61.75,dish:'OIL DOWN · NUTMEG',cont:'N AMERICA'},
 {name:'Guatemala',code:'GT',lat:14.63,lon:-90.51,dish:'PEPIÁN · KAK’IK',cont:'N AMERICA'},
 {name:'Haiti',code:'HT',lat:18.59,lon:-72.31,dish:'GRIOT · DIRI AK DJON DJON',cont:'N AMERICA'},
 {name:'Honduras',code:'HN',lat:14.07,lon:-87.19,dish:'BALEADAS · CARNE ASADA',cont:'N AMERICA'},
 {name:'Jamaica',code:'JM',lat:18.02,lon:-76.80,dish:'JERK CHICKEN · ACKEE & SALTFISH',cont:'N AMERICA'},
 {name:'Mexico',code:'MX',lat:19.43,lon:-99.13,dish:'TACOS AL PASTOR · MOLE NEGRO',cont:'N AMERICA'},
 {name:'Nicaragua',code:'NI',lat:12.11,lon:-86.24,dish:'GALLO PINTO · NACATAMAL',cont:'N AMERICA'},
 {name:'Panama',code:'PA',lat:8.98,lon:-79.52,dish:'SANCOCHO · ROPA VIEJA',cont:'N AMERICA'},
 {name:'Saint Kitts and Nevis',code:'KN',lat:17.30,lon:-62.72,dish:'STEWED SALTFISH · GOAT WATER',cont:'N AMERICA'},
 {name:'Saint Lucia',code:'LC',lat:14.01,lon:-60.99,dish:'GREEN FIG & SALTFISH',cont:'N AMERICA'},
 {name:'Saint Vincent and the Grenadines',code:'VC',lat:13.16,lon:-61.22,dish:'ROASTED BREADFRUIT & JACKFISH',cont:'N AMERICA'},
 {name:'Trinidad and Tobago',code:'TT',lat:10.65,lon:-61.52,dish:'DOUBLES · ROTI · CALLALOO',cont:'N AMERICA'},
 {name:'United States',code:'US',lat:38.91,lon:-77.04,dish:'SMOKED BRISKET · SMASH BURGER',cont:'N AMERICA'},
 // ——— SOUTH AMERICA ———
 {name:'Argentina',code:'AR',lat:-34.60,lon:-58.38,dish:'ASADO · EMPANADAS',cont:'S AMERICA'},
 {name:'Bolivia',code:'BO',lat:-19.03,lon:-65.26,dish:'SALTEÑAS · SILPANCHO',cont:'S AMERICA'},
 {name:'Brazil',code:'BR',lat:-15.79,lon:-47.88,dish:'CHURRASCO · FEIJOADA',cont:'S AMERICA'},
 {name:'Chile',code:'CL',lat:-33.45,lon:-70.67,dish:'EMPANADAS · PASTEL DE CHOCLO',cont:'S AMERICA'},
 {name:'Colombia',code:'CO',lat:4.71,lon:-74.07,dish:'BANDEJA PAISA · AREPAS',cont:'S AMERICA'},
 {name:'Ecuador',code:'EC',lat:-0.18,lon:-78.47,dish:'CEVICHE · ENCEBOLLADO',cont:'S AMERICA'},
 {name:'Guyana',code:'GY',lat:6.80,lon:-58.16,dish:'PEPPERPOT · COOK-UP RICE',cont:'S AMERICA'},
 {name:'Paraguay',code:'PY',lat:-25.30,lon:-57.63,dish:'SOPA PARAGUAYA · CHIPA',cont:'S AMERICA'},
 {name:'Peru',code:'PE',lat:-12.05,lon:-77.04,dish:'CEVICHE · LOMO SALTADO',cont:'S AMERICA'},
 {name:'Suriname',code:'SR',lat:5.85,lon:-55.20,dish:'ROTI · POM',cont:'S AMERICA'},
 {name:'Uruguay',code:'UY',lat:-34.90,lon:-56.16,dish:'ASADO · CHIVITO',cont:'S AMERICA'},
 {name:'Venezuela',code:'VE',lat:10.49,lon:-66.90,dish:'AREPAS · PABELLÓN CRIOLLO',cont:'S AMERICA'},
 // ——— OCEANIA ———
 {name:'Australia',code:'AU',lat:-35.28,lon:149.13,dish:'MEAT PIE · BARBIE PRAWNS',cont:'OCEANIA'},
 {name:'Fiji',code:'FJ',lat:-18.14,lon:178.44,dish:'KOKODA · LOVO',cont:'OCEANIA'},
 {name:'Kiribati',code:'KI',lat:1.33,lon:172.98,dish:'PALUSAMI · COCONUT FISH',cont:'OCEANIA'},
 {name:'Marshall Islands',code:'MH',lat:7.09,lon:171.38,dish:'BARRAMUNDI · COCONUT',cont:'OCEANIA'},
 {name:'Micronesia',code:'FM',lat:6.92,lon:158.16,dish:'REEF FISH · BREADFRUIT',cont:'OCEANIA'},
 {name:'Nauru',code:'NR',lat:-0.55,lon:166.92,dish:'COCONUT FISH · PANDANUS',cont:'OCEANIA'},
 {name:'New Zealand',code:'NZ',lat:-41.29,lon:174.78,dish:'HĀNGĪ · PAVLOVA',cont:'OCEANIA'},
 {name:'Palau',code:'PW',lat:7.50,lon:134.62,dish:'TINOLA · TARO',cont:'OCEANIA'},
 {name:'Papua New Guinea',code:'PG',lat:-9.44,lon:147.18,dish:'MUMU · KAUKAU',cont:'OCEANIA'},
 {name:'Samoa',code:'WS',lat:-13.83,lon:-171.77,dish:'PALUSAMI · OKA',cont:'OCEANIA'},
 {name:'Solomon Islands',code:'SB',lat:-9.43,lon:159.95,dish:'POI · GRILLED FISH',cont:'OCEANIA'},
 {name:'Tonga',code:'TO',lat:-21.14,lon:-175.20,dish:'LU PULU · OTA IKA',cont:'OCEANIA'},
 {name:'Tuvalu',code:'TV',lat:-8.52,lon:179.20,dish:'PULAKA · COCONUT FISH',cont:'OCEANIA'},
 {name:'Vanuatu',code:'VU',lat:-17.73,lon:168.32,dish:'LAP LAP · COCONUT CRAB',cont:'OCEANIA'},
];
const ADJ=['CRIMSON','SILENT','GOLDEN','IRON','MIDNIGHT','BURNING','ARCTIC','SCARLET','PHANTOM','HOLLOW','EMERALD','THUNDERING','VELVET','SAVAGE'];
const NOUN=['FORK','SPOON','BANQUET','TABLE','HARVEST','SKILLET','EMBER','PLATTER','CAULDRON','GARNISH','BRISKET','LADLE','MARINADE','CLEAVER'];

return {SEED,ADJ,NOUN};
})();
/* ===== store ===== */
const $store=(()=>{
/* ============================================================
   STORE — reports, countries and settings, in the same shape and
   under the same names as the first version of this app
   ============================================================ */
const {SEED,ADJ,NOUN}=$data;

const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),pick=a=>a[Math.floor(Math.random()*a.length)];
const uid=()=>Math.random().toString(36).slice(2,9)+Date.now().toString(36).slice(-3);
const today=()=>{const d=new Date(),p=n=>String(n).padStart(2,'0');return `${d.getFullYear()}-${p(d.getMonth()+1)}-${p(d.getDate())}`;};
const codename=()=>`OPERATION ${pick(ADJ)} ${pick(NOUN)}`;

/* something unreadable is set aside, never thrown away */
const load=(k,d)=>{let raw=null;try{raw=localStorage.getItem(k);const v=JSON.parse(raw);return v??d;}catch(e){if(raw)try{localStorage.setItem(k+'_unreadable',raw);}catch(_){}return d;}};
/* one odd record must never stop the app from opening */
function cleanCountry(c){
  if(!c||typeof c!=='object')return null;const name=typeof c.name==='string'?c.name.trim():'';if(!name)return null;
  const ref=SEED.find(s=>s.name.toLowerCase()===name.toLowerCase())||(typeof c.code==='string'&&SEED.find(s=>s.code===c.code.toUpperCase()));
  let lat=Number(c.lat),lon=Number(c.lon);if(!isFinite(lat))lat=ref?ref.lat:0;if(!isFinite(lon))lon=ref?ref.lon:0;
  return {id:c.id||uid(),name,code:typeof c.code==='string'&&/^[A-Za-z]{2}$/.test(c.code)?c.code.toUpperCase():(ref?ref.code:''),lat:clamp(lat,-90,90),lon:clamp(lon,-180,180),
    dish:typeof c.dish==='string'?c.dish:(ref?ref.dish:''),cont:typeof c.cont==='string'&&c.cont?c.cont:(ref?ref.cont:''),active:c.active!==false};}
function cleanReport(h){
  if(!h||typeof h!=='object'||typeof h.name!=='string'||!h.name)return null;const ref=SEED.find(s=>s.name.toLowerCase()===h.name.toLowerCase());
  return {id:h.id||uid(),codename:typeof h.codename==='string'&&h.codename?h.codename:codename(),code:typeof h.code==='string'&&h.code?h.code.toUpperCase():(ref?ref.code:''),name:h.name,
    date:typeof h.date==='string'?h.date:today(),restaurant:typeof h.restaurant==='string'?h.restaurant:'',dish:typeof h.dish==='string'?h.dish:'',
    ratings:Array.isArray(h.ratings)?[0,1,2].map(i=>clamp(parseInt(h.ratings[i])||0,0,5)):[0,0,0],photo:typeof h.photo==='string'&&h.photo.startsWith('data:image')?h.photo:'',
    by:typeof h.by==='string'?h.by:'',rating:clamp(parseInt(h.rating)||0,0,5),notes:typeof h.notes==='string'?h.notes:''};}
const cleanSettings=o=>{const s=Object.assign({sound:true,vol:.8,cooldown:3,crew:['','',''],preferUnvisited:true,turn:0},o&&typeof o==='object'&&!Array.isArray(o)?o:{});
  if(!Array.isArray(s.crew))s.crew=['','',''];s.crew=[0,1,2].map(i=>typeof s.crew[i]==='string'?s.crew[i]:'');s.vol=clamp(Number(s.vol)||0,0,1);s.cooldown=clamp(parseInt(s.cooldown)||0,0,50);return s;};
const seeded=()=>SEED.map(c=>({id:uid(),active:true,...c}));

const S={
  ok:true,onbad:null,countries:[],history:[],settings:{},visits:new Map(),
  write(k,v){try{const s=JSON.stringify(v);localStorage.setItem(k,s);if(localStorage.getItem(k)!==s)throw 0;return true;}catch(e){this.ok=false;if(this.onbad)this.onbad();return false;}},
  boot(){
    try{const p='fr_probe_'+Date.now();localStorage.setItem(p,'1');if(localStorage.getItem(p)!=='1')throw 0;localStorage.removeItem(p);}catch(e){this.ok=false;}
    const c=load('fr_countries',null);this.countries=Array.isArray(c)?c.map(cleanCountry).filter(Boolean):[];if(!this.countries.length)this.countries=seeded();this.resync();
    const h=load('fr_history',[]);this.history=Array.isArray(h)?h.map(cleanReport).filter(Boolean):[];this.settings=cleanSettings(load('fr_settings',{}));
    if((this.settings.rosterVersion||0)<2){this.restore();this.settings.rosterVersion=2;if(this.ok){this.write('fr_countries',this.countries);this.write('fr_settings',this.settings);}}
    this.index();},
  /* a known country always sits at its own capital */
  resync(){const by=new Map(SEED.map(s=>[s.code,s]));for(const c of this.countries){const s=by.get(c.code);if(s){c.lat=s.lat;c.lon=s.lon;c.cont=s.cont;if(!c.dish)c.dish=s.dish;}}},
  restore(){const have=new Set(this.countries.map(c=>c.code).filter(Boolean));let n=0;for(const s of SEED)if(!have.has(s.code)){this.countries.push({id:uid(),active:true,...s});n++;}return n;},
  index(){this.visits=new Map();for(const h of this.history){const v=this.visits.get(h.code)||{n:0,best:0,last:'',entry:null};v.n++;v.best=Math.max(v.best,h.rating||0);if(!v.last||(h.date||'')>v.last){v.last=h.date||'';v.entry=h;}this.visits.set(h.code,v);}},
  save(){this.index();const a=this.write('fr_countries',this.countries),b=this.write('fr_history',this.history),c=this.write('fr_settings',this.settings);return a&&b&&c;},
  hot(){return this.countries.filter(c=>c.active);},
  crew(){return this.settings.crew.map((n,i)=>({name:(n||'').trim(),i})).filter(o=>o.name);},
  duty(){const c=this.crew();return c.length?c[((this.settings.turn|0)%c.length+c.length)%c.length].name:'';},
  advance(){const n=this.crew().length;if(n)this.settings.turn=((this.settings.turn|0)+1)%n;},
  /* the draw: not one of the last few, and somewhere new first */
  draw(){const recent=this.history.slice(0,this.settings.cooldown).map(h=>h.code),hot=this.hot();let c=hot.filter(x=>!recent.includes(x.code));
    if(this.settings.preferUnvisited){const f=c.filter(x=>!this.visits.has(x.code));if(f.length)c=f;}if(!c.length)c=hot;return c.length?pick(c):null;},
  entry(c,by=''){return {id:uid(),codename:codename(),code:c.code,name:c.name,date:today(),restaurant:'',dish:'',ratings:[0,0,0],photo:'',by,rating:0,notes:''};},
  dump(){return {app:'pontoon-nuclear-summit',version:2,exportedAt:new Date().toISOString(),history:this.history,countries:this.countries,settings:this.settings};},
  /* → {reports,countries} cleaned, or null when the file is something else */
  parse(text){let d;try{d=JSON.parse(text);}catch(e){return null;}if(!d||typeof d!=='object')return null;const h=Array.isArray(d.history)?d.history.map(cleanReport).filter(Boolean):[],c=Array.isArray(d.countries)?d.countries.map(cleanCountry).filter(Boolean):[];return h.length||c.length?{history:h,countries:c,settings:d.settings&&typeof d.settings==='object'?d.settings:null}:null;},
  take(d,replace){const keep={h:this.history,c:this.countries};if(replace)this.history=d.history.slice();else{const seen=new Set(this.history.map(h=>h.id));this.history=[...d.history.filter(h=>!seen.has(h.id)),...this.history].sort((a,b)=>b.date.localeCompare(a.date));}
    if(d.countries.length)this.countries=d.countries;if(d.settings&&!this.crew().length){const s=cleanSettings(d.settings);this.settings.crew=s.crew;this.settings.turn=s.turn;}if(this.save())return true;this.history=keep.h;this.countries=keep.c;this.save();return false;},
  bytes(){let n=0;try{for(const k of ['fr_countries','fr_history','fr_settings','fr_topo_land110m_v1']){const v=localStorage.getItem(k);if(v)n+=(v.length+k.length)*2;}}catch(e){}return n;},
  /* time to suggest a copy? */
  mark(){const t=JSON.stringify(this.history);let h=5381;for(let i=0;i<t.length;i++)h=(h*33^t.charCodeAt(i))>>>0;return t.length+'-'+h.toString(36);},   // changes when any report changes
  stale(){return this.history.length>0&&this.mark()!==this.settings.exportedMark;}
};

return {uid,today,codename,S,cleanCountry,cleanReport};
})();
/* ===== ui ===== */
const $ui=(()=>{
/* ============================================================
   UI — logbook, countries, settings, and the little card that
   opens when you touch a country on the globe
   ============================================================ */
const {SEED}=$data;
const {S,uid,today}=$store;

const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)],body=document.body;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const menuCase=s=>s.toLowerCase().replace(/(^|[\s·(\-'’&])(\p{L})/gu,(m,a,b)=>a+b.toUpperCase()).replace(/ (A|Al|And|Au|Aux|Con|Da|De|Del|Di|Do|E|En|In|La|Le|Of|On|The|With|Y)(?= )/g,m=>m.toLowerCase());
/* 'A · B · C' → 'A, B and C', the way a menu says it */
const menu=s=>{const l=menuCase(s||'').split(/\s*·\s*/).filter(Boolean);return l.length<2?l.join(''):l.slice(0,-1).join(', ')+' and '+l[l.length-1];};
const niceDate=(d,y=true)=>{const t=new Date(d+'T12:00:00');return isNaN(t)?d:t.toLocaleDateString('en-GB',{day:'numeric',month:'long',...(y?{year:'numeric'}:{})});};
/* old records may hold names in capitals */
const nm=o=>{const s=SEED.find(x=>x.code===o.code);return s&&s.name.toLowerCase()===o.name.toLowerCase()?s.name:/[a-z]/.test(o.name)?o.name:menuCase(o.name);};
const plural=(n,a,b=a+'s')=>`${n} ${n===1?a:b}`;
const CODES=SEED.map(s=>s.code).sort(),ROWS=Math.ceil(CODES.length/14);
const flag=(code,w=32)=>{const i=CODES.indexOf(code),h=w*.75;return i<0?`<i class="fl none" style="width:${w}px;height:${h}px">${esc(code)}</i>`:`<i class="fl" style="width:${w}px;height:${h}px;background-size:${w*14}px ${h*ROWS}px;background-position:${-(i%14)*w}px ${-(i/14|0)*h}px"></i>`;};
const stars=n=>`<span class="st" aria-label="${n} out of 5">${'★'.repeat(n)}<s>${'★'.repeat(5-n)}</s></span>`;
const VERDICT=['Not written up yet','Suboptimal','Suboptimal','Satisfactory','Outstanding','Legendary'];
const X='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',DOTS='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5.5 12h.01M12 12h.01M18.5 12h.01" stroke-width="3.4"/></svg>';

const isIOS=()=>/iP(hone|ad|od)/.test(navigator.userAgent)||(navigator.maxTouchPoints>1&&/Mac/.test(navigator.userAgent)),isApp=()=>matchMedia('(display-mode:standalone)').matches||!!navigator.standalone;
/* what the app does for us: launch(country), changed(), sound(), volume() */
let app={};
const UI={openSheet:null,edit:null,q:'',sort:'date-desc',cq:'',cf:'all',more:null,
  init(a){app=a;S.onbad=()=>{body.classList.add('bad');};if(!S.ok)S.onbad();this.build();this.bind();this.home();},
  /* Safari and the Home Screen icon keep separate records: say so before the first one is written */
  nudge(){if(!isIOS()||isApp()||S.settings.hintHome||S.history.length)return;this.toast('Add this to your Home Screen before you start a logbook.','Show me how',()=>{S.settings.hintHome=true;S.save();this.open('set',el=>{const k=$('#keep');if(k)$('.in',el).scrollTop=k.offsetTop-70;});});},
  say(t){$('#say').textContent=t;},
  toast(msg,act,fn){const t=$('#toast');t.innerHTML=`<span>${esc(msg)}</span>${act?`<button type="button">${esc(act)}</button>`:''}`;if(act)$('button',t).onclick=()=>{t.classList.remove('on');fn();};t.classList.add('on');clearTimeout(this.tt);this.tt=setTimeout(()=>t.classList.remove('on'),act?9000:3200);},
  /* every time a report is saved: one tap puts it in the copy as well */
  hush(){clearTimeout(this.tt);$('#toast').classList.remove('on');},   // a message must not sit on the buttons of the report being opened
  offer(){if(S.ok&&S.stale())this.toast(S.settings.lastExport?'Report saved. Your copy does not have it yet.':`Report saved, only on this ${matchMedia('(pointer:coarse)').matches?'phone':'browser'} so far.`,'Save a copy',()=>this.export());},
  /* ask(question,[[label,value,kind]…]) → value or null */
  ask(q,opts){return new Promise(res=>{const d=$('#ask');d.innerHTML=`<p>${esc(q)}</p><div>${opts.map(([l,v,k],i)=>`<button type="button" class="b ${k||''}" data-i="${i}">${esc(l)}</button>`).join('')}<button type="button" class="b plain" data-i="-1">Cancel</button></div>`;
    const end=v=>{d.close();d.onclick=d.oncancel=null;res(v);};d.onclick=e=>{const b=e.target.closest('button');if(b)end(+b.dataset.i<0?null:opts[+b.dataset.i][1]);};d.oncancel=e=>{e.preventDefault();end(null);};d.showModal();});},

  /* ---------- home ---------- */
  home(){const n=S.history.length,hot=S.hot().length;$('#nLog').textContent=n||'';$('#nPool').textContent=hot;const d=S.duty();$('#duty').textContent=d?`${d} pushes the button tonight`:'';$('#duty').hidden=!d;
    $('#fire').classList.toggle('dry',!hot);app.changed&&app.changed();},
  chip(c,msg){const el=$('#chip');body.classList.toggle('chipped',!!c);app.look&&app.look(c||null);if(!c){el.classList.remove('on');this.cc=null;return;}const mine=S.countries.find(x=>x.code===c.code),v=S.visits.get(c.code);this.cc=c.code;
    el.innerHTML=`${flag(c.code,48)}<div><b>${esc(c.name)}</b><span>${msg?esc(msg):v?`Eaten ${v.n>1?plural(v.n,'time')+', last on':'on'} ${esc(niceDate(v.last))}${v.best?`, ${'★'.repeat(v.best)}`:''}`:mine?mine.active?'Not eaten yet':'Off the list':'Not on the list'}</span></div>
      <button type="button" class="x" data-a="close" aria-label="Close">${X}</button>
      <div class="acts"><button type="button" class="b ${msg?'go':''}" data-a="${v?'open':'write'}">${v?'Open the report':'Write a report'}</button>${mine?`<button type="button" class="b" data-a="toggle">${mine.active?'Take off the list':'Put on the list'}</button>`:`<button type="button" class="b" data-a="add">Put on the list</button>`}</div>`;el.classList.add('on');},

  /* ---------- sheets ---------- */
  build(){
    const head=(id,t)=>`<header><h2 id="${id}T" tabindex="-1">${t}</h2><button type="button" class="x" data-close aria-label="Close">${X}</button></header>`;
    $('#log').innerHTML=head('log','Logbook')+`<div class="in"><p class="warn" hidden>This browser is not keeping data (a private window, or storage is blocked). Reports will be gone when you close it. Save a copy from Settings.</p><div id="logTop"></div>
      <div class="tools" id="logTools"><label class="fld"><span class="vh">Search reports</span><input id="logQ" type="search" placeholder="Search reports" autocomplete="off" enterkeyhint="search"></label>
      <label class="fld sel"><span class="vh">Sort reports</span><select id="logS"><option value="date-desc">Newest first</option><option value="date-asc">Oldest first</option><option value="rating-desc">Best first</option><option value="country">Country, A to Z</option></select></label></div><div id="logList"></div></div>`;
    $('#pool').innerHTML=head('pool','Countries')+`<div class="in"><p class="lead" id="poolN"></p>
      <div class="tools"><label class="fld"><span class="vh">Search countries</span><input id="poolQ" type="search" placeholder="Search countries" autocomplete="off" enterkeyhint="search"></label></div>
      <div class="seg" role="group" aria-label="Show">${[['all','All'],['new','Not eaten'],['done','Eaten']].map(([v,l])=>`<button type="button" data-f="${v}" aria-pressed="${v==='all'}">${l}</button>`).join('')}</div>
      <div id="poolList"></div>
      <h3>Add a country</h3><form id="add" autocomplete="off"><label class="w2">Name<input name="name" required></label><label>Two-letter code<input name="code" maxlength="2" required autocapitalize="characters" placeholder="JP"></label><label>Latitude<input name="lat" inputmode="text" placeholder="35.7"></label><label>Longitude<input name="lon" inputmode="text" placeholder="139.7"></label><button class="b" type="submit">Add</button></form>
      <h3>All at once</h3><div class="acts"><button type="button" class="b" data-p="on">Put all on the list</button><button type="button" class="b" data-p="off">Take all off</button><button type="button" class="b" data-p="restore">Bring back missing countries</button></div></div>`;
    $('#set').innerHTML=head('set','Settings')+`<div class="in" id="setIn"></div>`;
  },
  open(id,after){if(this.openSheet&&this.openSheet!==id)this.close(true);this.chip(null);this.openSheet=id;this.back=document.activeElement;body.dataset.sheet=id;const el=$('#'+id);if(id==='log')this.log();if(id==='pool')this.pool();if(id==='set')this.set();
    el.hidden=false;el.offsetWidth;el.classList.add('on');$('#stage').inert=true;$('h2',el).focus({preventScroll:true});if(after)after(el);else $('.in',el).scrollTop=0;app.sheet&&app.sheet(true);},
  close(swap){const id=this.openSheet;if(!id)return;const wrote=this.edit;this.flush();const el=$('#'+id);el.classList.remove('on');this.openSheet=null;this.edit=null;delete body.dataset.sheet;$('#stage').inert=false;setTimeout(()=>{if(this.openSheet!==id)el.hidden=true;},320);if(!swap){if(this.back&&this.back.focus)this.back.focus({preventScroll:true});app.sheet&&app.sheet(false);}this.home();if(wrote&&!swap)setTimeout(()=>{if(!this.openSheet&&!body.classList.contains('away'))this.offer();},380);},

  /* ---------- logbook ---------- */
  log(){
    const H=S.history,L=S.countries,done=L.filter(c=>S.visits.has(c.code)).length,off=new Set(H.map(h=>h.code).filter(k=>!L.some(c=>c.code===k))).size,rated=H.filter(h=>h.rating>0),avg=rated.length?rated.reduce((a,h)=>a+h.rating,0)/rated.length:0,top=rated.slice().sort((a,b)=>b.rating-a.rating||b.date.localeCompare(a.date))[0],pend=H.length-rated.length;
    const by={};for(const c of L){const k=c.cont||'Elsewhere';(by[k]=by[k]||[0,0])[1]++;if(S.visits.has(c.code))by[k][0]++;}
    const seen=[...S.visits.entries()].sort((a,b)=>b[1].last.localeCompare(a[1].last)),dist=[5,4,3,2,1].map(v=>[v,rated.filter(h=>h.rating===v).length]),mx=Math.max(1,...dist.map(d=>d[1]));
    const bar=(l,n,t,k)=>`<div class="bar"><span>${l}</span><i><u style="width:${(t?n/t*100:0).toFixed(1)}%"></u></i><b>${k}</b></div>`;
    $('#logTop').innerHTML=H.length?`${S.stale()?`<div class="note"><p>${S.settings.lastExport?'Your copy is out of date. Save over the old one: a single file holds everything.':`These reports live only in this ${matchMedia('(pointer:coarse)').matches?'phone':'browser'}. Keep one copy somewhere safe.`}</p><button type="button" class="b" data-x="export">Save a copy</button></div>`:''}
      <div class="tally"><b>${done}</b><span>of ${L.length} countries eaten</span></div>
      <div class="wall">${seen.map(([k,v])=>`<button type="button" data-go="${esc(v.entry?v.entry.id:'')}" aria-label="${esc(v.entry?nm(v.entry):k)}">${flag(k,40)}</button>`).join('')}</div>
      <p class="lead">${plural(H.length,'report')}${avg?`, ${avg.toFixed(1)} stars on average`:''}.${top?` Best so far: ${esc(nm(top))}, ${plural(top.rating,'star')}.`:''}${pend?` ${pend} still to write up.`:''}${off?` ${plural(off,'country','countries')} eaten but no longer on the list.`:''}</p>
      <details><summary>By continent and rating</summary><div class="bars"><div>${Object.entries(by).sort((a,b)=>b[1][0]-a[1][0]||a[0].localeCompare(b[0])).map(([k,v])=>bar(esc(menuCase(k)),v[0],v[1],`${v[0]} of ${v[1]}`)).join('')}</div>${rated.length?`<div>${dist.map(([v,n])=>bar(plural(v,'star'),n,mx,n)).join('')}</div>`:''}</div></details>`
      :`<div class="empty"><b>Nothing eaten yet</b><p>Launch a dinner, or write up one you have already had: open Countries, find the country and choose “Write a report”.</p><button type="button" class="b" data-x="pool">Open Countries</button></div>`;
    $('#logTools').hidden=!H.length;this.reports();},
  reports(){const q=this.q.trim().toLowerCase();let l=S.history.filter(h=>!q||[h.name,h.restaurant,h.notes,h.codename,h.dish].some(t=>(t||'').toLowerCase().includes(q)));const by=this.sort;
    l=[...l].sort(by==='date-asc'?(a,b)=>a.date.localeCompare(b.date):by==='rating-desc'?(a,b)=>b.rating-a.rating||b.date.localeCompare(a.date):by==='country'?(a,b)=>a.name.localeCompare(b.name):(a,b)=>b.date.localeCompare(a.date));
    $('#logList').innerHTML=l.length?l.map(h=>this.card(h)).join(''):S.history.length?`<p class="lead">No report matches “${esc(this.q.trim())}”.</p>`:'';},
  card(h){const crew=S.crew(),cr=crew.filter(o=>h.ratings&&h.ratings[o.i]>0).map(o=>`${esc(o.name)} ${h.ratings[o.i]}`).join(', ');
    if(this.edit===h.id)return `<article class="rep ed" data-id="${esc(h.id)}">${this.form(h,crew)}</article>`;
    return `<article class="rep" data-id="${esc(h.id)}">${h.photo?`<img src="${h.photo}" alt="Photo from ${esc(nm(h))}" loading="lazy">`:''}<div class="top">${flag(h.code,44)}<h3>${esc(nm(h))}</h3><time>${esc(niceDate(h.date))}</time></div>
      <p class="vd">${h.rating?stars(h.rating):''}<span>${VERDICT[h.rating]}</span></p>${h.restaurant?`<p class="pl">${esc(h.restaurant)}</p>`:''}${h.dish?`<p class="di">${esc(h.dish)}</p>`:''}${cr?`<p class="sm">${cr}</p>`:''}${h.notes?`<p class="no">${esc(h.notes)}</p>`:''}
      <p class="sm">${esc(menuCase(h.codename))}${h.by?`, authorised by ${esc(h.by)}`:''}</p><button type="button" class="b" data-r="edit">${h.rating||h.restaurant||h.notes?'Edit':'Write it up'}</button></article>`;},
  form(h,crew){const pick=(l,i,n)=>`<div class="pick" data-i="${i}"><span>${l}</span><div role="group" aria-label="${l}">${[1,2,3,4,5].map(v=>`<button type="button" data-v="${v}" class="${v<=n?'on':''}" aria-label="${plural(v,'star')}" aria-pressed="${v===n}">★</button>`).join('')}</div></div>`;
    return `<div class="top">${flag(h.code,44)}<h3>${esc(nm(h))}</h3></div>
      <label>Restaurant<input name="restaurant" value="${esc(h.restaurant)}" placeholder="Where did you eat?" autocomplete="off"></label><label>Dish<input name="dish" value="${esc(h.dish)}" placeholder="What did you order?" autocomplete="off"></label><label>Date<input name="date" type="date" value="${esc(h.date)}"></label>
      ${crew.length?crew.map(o=>pick(esc(o.name),o.i,(h.ratings||[])[o.i]||0)).join(''):pick('Rating','all',h.rating)}
      <label>Notes<textarea name="notes" rows="4" placeholder="How was it?">${esc(h.notes)}</textarea></label>
      <div class="ph">${h.photo?`<img src="${h.photo}" alt="Photo from ${esc(nm(h))}">`:''}<label class="b file">${h.photo?'Change the photo':'Add a photo'}<input type="file" accept="image/*" class="vh"></label>${h.photo?'<button type="button" class="b plain" data-r="unphoto">Remove it</button>':''}</div>
      <div class="acts"><button type="button" class="b go" data-r="done">Done</button><button type="button" class="b" data-r="copy">Copy as text</button><button type="button" class="b" data-r="again">Launch it again</button><button type="button" class="b red" data-r="del">Delete</button></div>`;},
  find(id){return S.history.find(h=>h.id===id);},
  grab(){if(!this.edit)return;const el=$(`.rep.ed`),h=this.find(this.edit);if(!el||!h)return;for(const k of ['restaurant','dish','notes']){const f=$(`[name=${k}]`,el);if(f)h[k]=f.value.trim();}const d=$('[name=date]',el);if(d&&d.value)h.date=d.value;},
  flush(){if(this.edit){this.grab();S.save();}clearTimeout(this.gt);},
  redraw(id,look){const old=$(`.rep[data-id="${CSS.escape(id)}"]`),h=this.find(id);if(!old||!h)return;const t=document.createElement('div');t.innerHTML=this.card(h);const n=t.firstElementChild;old.replaceWith(n);if(look)n.scrollIntoView({block:'nearest'});return n;},
  show(id,edit){this.flush();this.q='';const go=()=>{const q=$('#logQ');q.value='';this.edit=edit?id:null;this.reports();const el=$(`.rep[data-id="${CSS.escape(id)}"]`);if(el)$('#log .in').scrollTop+=el.getBoundingClientRect().top-$('#log .in').getBoundingClientRect().top-12;};if(this.openSheet==='log')go();else this.open('log',go);},
  write(c){this.hush();const h=S.entry(c);S.history.unshift(h);const n=S.visits.get(c.code);S.save();this.home();this.show(h.id,true);if(n)this.toast(`${c.name} already has ${plural(n.n,'report')}. This is a new one.`);},
  async photo(file,h){const url=URL.createObjectURL(file);try{const i=new Image();i.src=url;await i.decode();const k=Math.min(1,720/Math.max(i.naturalWidth,i.naturalHeight)),c=document.createElement('canvas');c.width=Math.max(1,Math.round(i.naturalWidth*k));c.height=Math.max(1,Math.round(i.naturalHeight*k));c.getContext('2d').drawImage(i,0,0,c.width,c.height);
      let d=c.toDataURL('image/jpeg',.7);if(d.length>400000)d=c.toDataURL('image/jpeg',.5);const was=h.photo;this.grab();h.photo=d;const ok=S.ok;if(!S.write('fr_history',S.history)){h.photo=was;S.write('fr_history',S.history);if(ok){S.ok=true;body.classList.remove('bad');}this.toast('No room left for this photo. Save a copy, then delete a few old photos.');}else this.toast('Photo added');}
    catch(e){this.toast('That picture could not be read.');}finally{URL.revokeObjectURL(url);}this.redraw(h.id);},

  /* ---------- countries ---------- */
  row(c){const v=S.visits.get(c.code),m=this.more===c.id;return `<div class="row ${c.active?'on':''} ${m?'mo':''}" data-id="${esc(c.id)}"><button type="button" class="sw" role="switch" aria-checked="${c.active}">${flag(c.code,36)}<span><b>${esc(c.name)}</b><small>${v?`${v.best?'★'.repeat(v.best)+' ':''}eaten${v.n>1?' '+v.n+' times':''}`:esc(menu(c.dish))}</small></span><em></em></button><button type="button" class="x" data-c="more" aria-expanded="${m}" aria-label="More for ${esc(c.name)}">${DOTS}</button>
      ${m?`<div class="acts"><button type="button" class="b" data-c="write">Write a report</button><button type="button" class="b" data-c="launch">Launch here</button><button type="button" class="b red" data-c="rm">Remove</button></div>`:''}</div>`;},
  poolCount(){$('#poolN').textContent=`${S.hot().length} of ${S.countries.length} are on the list. The launch picks one of them.`;},
  pool(){const q=this.cq.trim().toLowerCase();let l=[...S.countries].sort((a,b)=>a.name.localeCompare(b.name));if(q)l=l.filter(c=>c.name.toLowerCase().includes(q)||c.code.toLowerCase()===q||(c.dish||'').toLowerCase().includes(q));if(this.cf==='new')l=l.filter(c=>!S.visits.has(c.code));if(this.cf==='done')l=l.filter(c=>S.visits.has(c.code));
    $('#poolList').innerHTML=l.length?l.map(c=>this.row(c)).join(''):`<p class="lead">${q?`No country matches “${esc(this.cq.trim())}”.`:this.cf==='done'?'Nothing eaten yet.':'Every country has been eaten.'}</p>`;this.poolCount();$$('.seg button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.f===this.cf));},
  rerow(c){const el=$(`.row[data-id="${CSS.escape(c.id)}"]`);if(!el)return;const f=el.contains(document.activeElement)?document.activeElement.className:'';const t=document.createElement('div');t.innerHTML=this.row(c);const n=t.firstElementChild;el.replaceWith(n);if(f)($('.'+f.split(' ')[0],n)||n).focus({preventScroll:true});},

  /* ---------- settings ---------- */
  set(){const s=S.settings,b=S.bytes(),mb=b>1048576?(b/1048576).toFixed(1)+' MB':Math.round(b/1024)+' KB',pc=Math.min(100,b/5242880*100),ph=S.history.filter(h=>h.photo).length,ios=isIOS(),alone=isApp();
    const sw=(k,l,d)=>`<button type="button" class="line sw" role="switch" data-s="${k}" aria-checked="${!!s[k]}"><span><b>${l}</b>${d?`<small>${d}</small>`:''}</span><em></em></button>`;
    $('#setIn').innerHTML=`<p class="warn" hidden>This browser is not keeping data (a private window, or storage is blocked). Save a copy before you close it.</p>
      ${sw('sound','Sound')}<label class="line"><span><b>Volume</b></span><input type="range" name="vol" min="0" max="1" step="0.01" value="${s.vol}"></label>
      ${sw('preferUnvisited','New countries first','Goes somewhere you have not eaten, while there is somewhere left')}
      <div class="line"><span><b>Wait before a repeat</b><small>How many dinners before the same country can come up again</small></span><div class="step"><button type="button" data-d="-1" aria-label="Fewer">−</button><output>${s.cooldown}</output><button type="button" data-d="1" aria-label="More">+</button></div></div>
      <h3>Crew</h3><p class="lead">Up to three names. They take turns at the button, and each gives a rating.</p>${[0,1,2].map(i=>`<label class="fl1"><span class="vh">Crew member ${i+1}</span><input name="crew${i}" value="${esc(s.crew[i])}" placeholder="Name ${i+1}" autocomplete="off"></label>`).join('')}
      <h3>Your records</h3><p class="lead">Kept only on this device. ${plural(S.history.length,'report')}, ${plural(ph,'photo')}, ${mb} of about 5 MB.${pc>85?' Nearly full: save a copy, then delete some old photos.':''}${s.lastExport?` Last copy saved ${esc(niceDate(s.lastExport.slice(0,10)))}.`:''} One copy holds everything, so save each new one over the old one.</p><div class="meter ${pc>85?'hi':''}"><u style="width:${Math.max(1,pc).toFixed(1)}%"></u></div>
      <div class="acts"><button type="button" class="b go" data-x="export">Save a copy</button><button type="button" class="b" data-x="import">Load a copy</button></div><input type="file" id="imp" accept="application/json,.json" hidden>
      ${alone?'':`<h3 id="keep">Keep it on your ${ios?'iPhone':'phone'}</h3>${ios?'<ol><li>In Safari, tap the Share button (a square with an arrow). On newer iPhones it is inside the ••• button.</li><li>Choose “Add to Home Screen”.</li><li>From then on, open it from that icon. The icon keeps its own records, so start there.</li></ol>':'<p class="lead">Open the browser menu and choose “Add to Home screen” or “Install”. Then open it from the icon.</p>'}`}
      <h3>Start again</h3><p class="lead">Erases every report, photo and setting on this device.</p><div class="acts"><button type="button" class="b red" data-x="purge">Erase everything</button></div>
      <p class="sm cr">Earth, city lights and daily clouds: NASA. Flags: flag-icons.</p>`;},
  async export(){this.flush();const name='pontoon-records.json',text=JSON.stringify(S.dump(),null,2),f=new File([text],name,{type:'application/json'});let ok=false;
    if(matchMedia('(pointer:coarse)').matches&&navigator.canShare&&navigator.canShare({files:[f]})){try{await navigator.share({files:[f]});ok=true;}catch(e){if(e&&e.name==='AbortError')return;}}
    if(!ok){const u=URL.createObjectURL(f),a=document.createElement('a');a.href=u;a.download=name;body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),4000);}
    S.settings.lastExport=new Date().toISOString();S.settings.exportedCount=S.history.length;S.settings.exportedMark=S.mark();S.save();if(this.openSheet==='set')this.set();if(this.openSheet==='log')this.log();this.toast(`Copy saved: ${plural(S.history.length,'report')}`);},
  async import(file){const d=S.parse(await file.text().catch(()=>''));if(!d){this.toast('That file is not a copy from this app.');return;}let rep=true;
    if(S.history.length){const a=await this.ask(`The copy has ${plural(d.history.length,'report')}. This device has ${S.history.length}.`,[['Add them together','merge','go'],['Replace what is here','replace','red']]);if(!a)return;rep=a==='replace';}
    if(S.take(d,rep)){if(rep){S.settings.lastExport=new Date().toISOString();S.settings.exportedMark=S.mark();S.save();}this.toast(`Loaded. ${plural(S.history.length,'report')} on this device now.`);}else this.toast('Not enough room to load that copy. Nothing was changed.');this.home();if(this.openSheet==='set')this.set();},

  /* ---------- wiring ---------- */
  bind(){
    $('#tabs').addEventListener('click',e=>{const b=e.target.closest('button');if(b)this.open(b.dataset.open);});
    $$('.sheet').forEach(el=>el.addEventListener('click',e=>{if(e.target.closest('[data-close]'))this.close();const x=e.target.closest('[data-x]');if(!x)return;const k=x.dataset.x;if(k==='export')this.export();if(k==='import')$('#imp').click();if(k==='pool')this.open('pool');
      if(k==='purge')this.ask(`Erase ${plural(S.history.length,'report')} and all settings from this device? This cannot be undone.`,[['Erase everything',1,'red']]).then(v=>{if(!v)return;for(const n of ['fr_countries','fr_history','fr_settings'])localStorage.removeItem(n);location.reload();});}));
    addEventListener('keydown',e=>{if($('#ask').open)return;if(e.key==='Escape'){if(this.openSheet)this.close();else this.chip(null);}
      if(e.key==='/'&&!e.metaKey&&!e.ctrlKey&&!e.altKey&&!/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)&&!body.classList.contains('away')){e.preventDefault();if(this.openSheet!=='pool')this.open('pool');$('#poolQ').focus();$('#poolQ').select();}});
    $('#chip').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;const a=b.dataset.a,c=S.countries.find(x=>x.code===this.cc)||SEED.find(x=>x.code===this.cc);if(a==='close')this.chip(null);
      if(a==='toggle'){c.active=!c.active;S.save();this.home();this.chip(c);}if(a==='add'){S.countries.push({id:uid(),active:true,...SEED.find(s=>s.code===this.cc)});S.save();this.home();this.chip(c);}
      if(a==='open'){const v=S.visits.get(this.cc);if(v&&v.entry)this.show(v.entry.id);}if(a==='write')this.write(c);});
    // logbook
    $('#logQ').addEventListener('input',e=>{this.flush();this.edit=null;this.q=e.target.value;this.reports();});$('#logS').addEventListener('change',e=>{this.flush();this.edit=null;this.sort=e.target.value;this.reports();});
    $('#logTop').addEventListener('click',e=>{const b=e.target.closest('[data-go]');if(b&&b.dataset.go)this.show(b.dataset.go);});
    const list=$('#logList');
    list.addEventListener('input',()=>{clearTimeout(this.gt);this.gt=setTimeout(()=>{this.grab();S.save();},500);});
    list.addEventListener('change',e=>{if(e.target.type==='file'&&e.target.files[0])this.photo(e.target.files[0],this.find(this.edit));});
    list.addEventListener('click',async e=>{const r=e.target.closest('.rep');if(!r)return;const h=this.find(r.dataset.id);if(!h)return;const st=e.target.closest('.pick button');
      if(st){const p=st.closest('.pick'),v=+st.dataset.v;let n;if(p.dataset.i==='all')n=h.rating=h.rating===v?0:v;else{const i=+p.dataset.i;h.ratings=h.ratings||[0,0,0];n=h.ratings[i]=h.ratings[i]===v?0:v;const g=h.ratings.filter(x=>x>0);h.rating=g.length?Math.round(g.reduce((a,b)=>a+b,0)/g.length):0;}
        $$('button',p).forEach((b,k)=>{b.classList.toggle('on',k<n);b.setAttribute('aria-pressed',k+1===n);});this.grab();S.save();app.tick&&app.tick(700+n*110);return;}
      const b=e.target.closest('[data-r]');if(!b)return;const a=b.dataset.r;
      if(a==='edit'){this.hush();const was=this.edit;this.flush();this.edit=h.id;if(was)this.redraw(was);this.redraw(h.id,true);}
      if(a==='done'){this.flush();this.edit=null;const y=$('#log .in').scrollTop;this.log();$('#log .in').scrollTop=y;const el=$(`.rep[data-id="${CSS.escape(h.id)}"]`);if(el)el.scrollIntoView({block:'nearest'});this.home();if(navigator.storage&&navigator.storage.persist)navigator.storage.persist().catch(()=>{});this.offer();}
      if(a==='unphoto'){this.grab();h.photo='';S.save();this.redraw(h.id);}
      if(a==='copy'){this.flush();const cw=S.crew().filter(o=>h.ratings&&h.ratings[o.i]>0).map(o=>`${o.name} ${h.ratings[o.i]}/5`).join(', '),t=[`${nm(h)}, ${niceDate(h.date)}`,h.restaurant,h.dish,h.rating?'★'.repeat(h.rating)+'☆'.repeat(5-h.rating)+(cw?` (${cw})`:''):'',h.notes].filter(Boolean).join('\n');
        try{await navigator.clipboard.writeText(t);this.toast('Copied');}catch(_){const x=document.createElement('textarea');x.value=t;body.append(x);x.select();let ok=false;try{ok=document.execCommand('copy');}catch(e){}x.remove();this.toast(ok?'Copied':'Copying is blocked here');}}
      if(a==='again'){this.flush();const c=S.countries.find(x=>x.code===h.code)||SEED.find(x=>x.code===h.code);if(!c){this.toast('That country is no longer in the app.');return;}this.close();app.launch(c);}
      if(a==='del'){if(await this.ask(`Delete the report from ${nm(h)}? This cannot be undone.`,[['Delete it',1,'red']])){this.edit=null;S.history=S.history.filter(x=>x!==h);S.save();const y=$('#log .in').scrollTop;this.log();$('#log .in').scrollTop=y;this.home();this.toast('Report deleted');}}});
    // countries
    $('#poolQ').addEventListener('input',e=>{this.cq=e.target.value;this.more=null;this.pool();});
    $('#pool .seg').addEventListener('click',e=>{const b=e.target.closest('button');if(b){this.cf=b.dataset.f;this.pool();}});
    $('#poolList').addEventListener('click',async e=>{const r=e.target.closest('.row');if(!r)return;const c=S.countries.find(x=>x.id===r.dataset.id);if(!c)return;const b=e.target.closest('[data-c]');
      if(!b){if(e.target.closest('.sw')){c.active=!c.active;S.save();r.classList.toggle('on',c.active);$('.sw',r).setAttribute('aria-checked',c.active);this.poolCount();app.tick&&app.tick(c.active?900:420);}return;}
      const a=b.dataset.c;if(a==='more'){const was=this.more;this.more=was===c.id?null:c.id;if(was){const o=S.countries.find(x=>x.id===was);if(o)this.rerow(o);}this.rerow(c);}
      if(a==='write')this.write(c);if(a==='launch'){this.close();app.launch(c);}
      if(a==='rm'){const i=S.countries.indexOf(c);S.countries.splice(i,1);this.more=null;S.save();const y=$('#pool .in').scrollTop;this.pool();$('#pool .in').scrollTop=y;this.toast(`${c.name} removed`,'Undo',()=>{S.countries.splice(i,0,c);S.save();if(this.openSheet==='pool')this.pool();this.home();});}});
    $('#add').addEventListener('submit',e=>{e.preventDefault();const f=e.target.elements,n=f.name.value.trim(),k=f.code.value.trim().toUpperCase();if(!n||!/^[A-Z]{2}$/.test(k)){this.toast('A name and a two-letter code are needed, for example JP.');return;}const ref=SEED.find(s=>s.code===k);let la=parseFloat(f.lat.value),lo=parseFloat(f.lon.value);if(isNaN(la)||isNaN(lo)){if(!ref){this.toast('Please add the latitude and longitude too.');return;}la=ref.lat;lo=ref.lon;}
      S.countries.push({id:uid(),name:n,code:k,lat:Math.max(-90,Math.min(90,la)),lon:Math.max(-180,Math.min(180,lo)),dish:ref?ref.dish:'',cont:ref?ref.cont:'',active:true});S.save();e.target.reset();this.pool();this.toast(`${n} added`);});
    $('#pool').addEventListener('click',e=>{const b=e.target.closest('[data-p]');if(!b)return;const a=b.dataset.p;if(a==='restore'){const n=S.restore();this.toast(n?`${plural(n,'country','countries')} brought back`:'Nothing is missing');}else{S.countries.forEach(c=>c.active=a==='on');this.toast(a==='on'?'Every country is on the list':'Every country is off the list');}S.save();const y=$('#pool .in').scrollTop;this.pool();$('#pool .in').scrollTop=y;});
    // settings
    const st=$('#setIn'),s=()=>S.settings;
    st.addEventListener('click',e=>{const w=e.target.closest('[data-s]');if(w){const k=w.dataset.s;s()[k]=!s()[k];w.setAttribute('aria-checked',s()[k]);S.save();if(k==='sound')app.sound();}const d=e.target.closest('[data-d]');if(d){s().cooldown=Math.max(0,Math.min(50,s().cooldown+ +d.dataset.d));$('.step output').textContent=s().cooldown;S.save();}});
    st.addEventListener('input',e=>{if(e.target.name==='vol'){s().vol=+e.target.value;app.sound();}if(/^crew\d/.test(e.target.name)){s().crew[+e.target.name[4]]=e.target.value.trim();}});
    st.addEventListener('change',e=>{if(e.target.name==='vol'){S.save();app.tick&&app.tick(520);}if(/^crew\d/.test(e.target.name)){S.save();this.home();}if(e.target.id==='imp'&&e.target.files[0]){const f=e.target.files[0];e.target.value='';this.import(f);}});
    addEventListener('pagehide',()=>this.flush());document.addEventListener('visibilitychange',()=>{if(document.hidden)this.flush();});
  }
};

return {esc,menuCase,menu,niceDate,flag,UI};
})();
/* ===== app ===== */
(()=>{
/* ============================================================
   APP — home, launch ritual, film clock, sound
   ============================================================ */
const {Gfx,camera,project,geo,v3,mix,ss,clamp,ease,pic,get,RAD}=$gfx;
const {Globe,EU,LDN,realSun}=$globe;
const {Film,T,LOOP,DEFCON,PARK}=$film;
const {Flags,Atlas}=$flags;
const {Blasts}=$blast;
const {SEED}=$data;
const {S}=$store;
const {UI,esc,menuCase,menu,niceDate}=$ui;

const $=s=>document.querySelector(s),body=document.body,sleep=ms=>new Promise(r=>setTimeout(r,ms));
const pick=a=>a[Math.floor(Math.random()*a.length)];
const calmQ=matchMedia('(prefers-reduced-motion:reduce)');
const boot=k=>$('#boot').style.setProperty('--k',k);

/* ---------- quality: drops a step whenever frames run late, never climbs mid-film ---------- */
const TIERS=[{scale:1,steps:48,div:3},{scale:.84,steps:42,div:3},{scale:.7,steps:36,div:3},{scale:.58,steps:30,div:3},{scale:.48,steps:26,div:3}];
let tier=0,late=[],frameNo=0;
const q=()=>({steps:TIERS[tier].steps,sparks:tier<2?600:260,frame:frameNo,calm:calmQ.matches});
let G,E,F,flags,atlas,borders,blasts,dead=false;
function fit(){if(dead)return;const t=TIERS[tier],w=innerWidth,h=Math.max(innerHeight,$('#view').clientHeight);G.resize(w,h,Math.min(devicePixelRatio||1,2),t.scale,t.div);}
function pace(ms){if(ms>200)return;late.push(ms);if(late.length<24)return;const s=late.slice().sort((a,b)=>a-b),med=s[12];late=[];if(med>21&&tier<TIERS.length-1){tier+=med>34&&tier<TIERS.length-2?2:1;fit();}}

/* ---------- sound: one finished soundtrack, sought to wherever the film is, and a strip of button sounds ---------- */
const TAPS={cover:[.1,.8],hold:[1.1,1.75],tap:[3.1,.14],flag:[3.6,1.6],boom:[5.6,3.6],boom2:[9.4,4]};                  // where each one sits in taps.m4a, and how long it is (src/tools/cues.mjs)
const Snd={ctx:null,buf:null,taps:null,raw:{},src:null,busy:null,
  async fetch(){await Promise.all([['taps','assets/taps.m4a'],['buf','assets/sound.m4a']].map(async([k,u])=>{try{this.raw[k]=await get(u,'arrayBuffer');if(this.ctx)this.open();}catch(e){}}));},
  open(){for(const k of ['taps','buf']){const r=this.raw[k];if(!r||this[k])continue;this.raw[k]=null;const p=new Promise((a,b)=>this.ctx.decodeAudioData(r,a,b)).then(b=>{this[k]=b;},()=>{});if(k==='buf')this.busy=p;else this.soon=p;}},
  level(){if(this.g)this.g.gain.setTargetAtTime(S.settings.sound?S.settings.vol*1.12:0,this.ctx.currentTime,.02);},
  wake(){const C=window.AudioContext||window.webkitAudioContext;if(!C)return;try{if(navigator.audioSession)navigator.audioSession.type=S.settings.sound?'playback':'ambient';}catch(e){}
    if(!this.ctx){this.ctx=new C();this.g=this.ctx.createGain();this.g.gain.value=0;this.g.connect(this.ctx.destination);}
    if(this.ctx.state!=='running')this.ctx.resume().catch(()=>{});this.level();this.open();},
  play(at){this.stop(0);if(!this.ctx||!this.buf)return;const c=this.ctx,s=c.createBufferSource(),g=c.createGain(),[a,b]=LOOP;s.buffer=this.buf;
    if(this.buf.duration>=b){s.loop=true;s.loopStart=a;s.loopEnd=b;if(at>=b)at=a+(at-a)%(b-a);}else if(at>=this.buf.duration)return;
    g.gain.setValueAtTime(0,c.currentTime);g.gain.linearRampToValueAtTime(1,c.currentTime+.03);s.connect(g);g.connect(this.g);s.start(0,Math.max(0,at));this.src={s,g};},
  stop(f=.25){if(!this.src)return;const {s,g}=this.src,n=this.ctx.currentTime;this.src=null;g.gain.cancelScheduledValues(n);g.gain.setValueAtTime(g.gain.value,n);g.gain.linearRampToValueAtTime(0,n+f+.01);s.stop(n+f+.02);},
  /* a blast under the finger: never quite the same twice, and a pile of them stays one loud thing instead of a crackle */
  boom(pan=0){if(!this.ctx||!S.settings.sound)return;if(!this.taps){if(this.soon&&!this.wait){this.wait=true;const t=performance.now();this.soon.then(()=>{this.wait=false;if(this.taps&&performance.now()-t<900)this.boom(pan);});}return;}
    const c=this.ctx,n=c.currentTime,s=c.createBufferSource(),g=c.createGain(),p=c.createStereoPanner?c.createStereoPanner():null,[a,d]=TAPS[(this.nb=(this.nb||0)+1)%2?'boom':'boom2'];
    if(!this.bus){const k=this.bus=c.createDynamicsCompressor();k.threshold.value=-15;k.knee.value=8;k.ratio.value=9;k.attack.value=.004;k.release.value=.22;const o=c.createGain();o.gain.value=1.15;k.connect(o);o.connect(this.g);this.booms=[];}
    while(this.booms.length>4){const o=this.booms.shift();o.g.gain.cancelScheduledValues(n);o.g.gain.setTargetAtTime(0,n,.07);try{o.s.stop(n+.4);}catch(e){}}
    const v=.88+Math.random()*.26,e=n+d/v;s.buffer=this.taps;s.playbackRate.value=v;g.gain.setValueAtTime(1,n);g.gain.setValueAtTime(1,e-.5);g.gain.linearRampToValueAtTime(0,e);s.connect(g);if(p){p.pan.value=clamp(pan,-.7,.7);g.connect(p);p.connect(this.bus);}else g.connect(this.bus);s.start(0,a,d);const me={s,g};this.booms.push(me);s.onended=()=>{this.booms=this.booms.filter(o=>o!==me);};},
  tap(k='tap',v=1,rate=1){if(!this.ctx||!S.settings.sound)return null;if(!this.taps){const t=performance.now();if(this.soon)this.soon.then(()=>{if(this.taps&&performance.now()-t<220)this.tap(k,v,rate);});return null;}
    const c=this.ctx,s=c.createBufferSource(),g=c.createGain(),[a,d]=TAPS[k];s.buffer=this.taps;s.playbackRate.value=rate;g.gain.value=v;s.connect(g);g.connect(this.g);s.start(0,a,d);return {off(f=.08){const n=c.currentTime;g.gain.setValueAtTime(v,n);g.gain.linearRampToValueAtTime(0,n+f);try{s.stop(n+f+.01);}catch(e){}}};}};

/* ---------- home globe ---------- */
const wrap=d=>((d+180)%360+360)%360-180;
const home={lat:26,lon:4,vx:0,vl:0,vo:0,lift:0,vz:0,room:null,st:false,drag:null,focus:null,cloud:1,sky:null,drawn:0};
/* after a strike the globe swings so the place sits high on the disc, and the cloud, square to the ground, also stands up the screen */
const STAND=42,SPRING=6;
function homeCam(sh=0,t=0,lat=home.lat,lon=home.lon,lift=home.lift,rm=room()){const p=G.aspect<1,alt=(p?2.62:2.15)+lift*rm.da,d=geo(lat,lon),s=p?.10:0,at=v3.add([sh*Math.sin(t*71),-s+sh*Math.sin(t*93+1),sh*Math.sin(t*83+2)],v3.mul(geo(lat+90,lon),lift*rm.dy));return {from:{lat,lon,alt,fov:36,at},cam:camera(v3.mul(d,1+alt),at,{fov:36,roll:sh*.5*Math.sin(t*61),aspect:G.aspect,near:.01,far:20})};}
/* the step back while a cloud stands (lift): da further out, aim dy higher up the screen, so the globe sits smaller and lower and the cloud has room above it */
function room(fresh){if(G.aspect>=1)return {da:.3,dy:.26};const k=innerWidth+'x'+innerHeight;if(!fresh&&home.room&&home.room.k===k)return home.room;
  // phone: about 11% smaller, and lower: only its rim may go behind "Lift the cover" (a little more than at rest on small screens, where it already does); the cloud must stay under the title
  const H=$('#view').clientHeight||innerHeight,R={k,da:.45,dy:0,top:$('#mast h1').getBoundingClientRect().bottom/H+.022},bot=c=>{const P=c.pos,D2=v3.dot(P,P),w=v3.norm(v3.mad(v3.mul(c.u,-1),P,v3.dot(c.u,P)/D2));return project(c,v3.add(v3.mul(P,1/D2),v3.mul(w,Math.sqrt(1-1/D2)))).y;};
  const low=Math.max($('#order').getBoundingClientRect().top/H+.012,bot(homeCam(0,0,0,0,0,R).cam)+.045);let a=0,b=.8;
  for(let i=0;i<14;i++){R.dy=(a+b)/2;if(bot(homeCam(0,0,0,0,1,R).cam)>low)b=R.dy;else a=R.dy;}
  R.dy=a;return home.room=R;}
/* where the camera goes so the struck place stands high on the disc; a wide screen shows less of the globe, so it steps back and looks a little higher (lift), and turns less if a grown cloud would still leave the top edge */
// the room is measured again whenever the globe is not lifted, since the title font may arrive late
const stand=s=>{const R=room(home.lift<.01),lim=G.aspect<1?R.top:.03;let a=STAND,lat;for(;;a-=1.5){lat=clamp(s.lat-a,-70,62);if(a<=15||project(homeCam(0,0,lat,s.lon,1,R).cam,v3.mul(s.p,1+CLOUD()*6.3)).y>lim)break;}return {lat,lon:s.lon,sp:1};};
function drawHome(t,dt){
  if(home.focus&&home.focus.end&&t>home.focus.end)home.focus=null;                                   // open sea: no card, so let go once the cloud is gone
  if(!home.drag){const f=home.focus;
    if(f&&f.sp){const w=SPRING,E=Math.exp(-w*dt),a=wrap(home.lon-f.lon),b=home.lat-f.lat,ja=(home.vo+w*a)*dt,jb=(home.vl+w*b)*dt;home.vx=0;   // critically damped spring, solved exactly: soft start, no overshoot, any dt
      home.lon=f.lon+(a+ja)*E;home.vo=(home.vo-w*ja)*E;home.lat=f.lat+(b+jb)*E;home.vl=(home.vl-w*jb)*E;}
    else if(f){const k=1-Math.exp(-dt*4.2);home.vx=home.vo=home.vl=0;home.lon+=wrap(f.lon-home.lon)*k;home.lat+=(clamp(f.lat,-55,62)-home.lat)*k;}
    else{home.vo=home.vl=0;home.vx=mix(home.vx,calmQ.matches?0:2.4,1-Math.exp(-dt*1.4));home.lon+=home.vx*dt;home.lat=mix(home.lat,24,1-Math.exp(-dt*.5));}}
  home.lon=wrap(home.lon);
  {const w=SPRING*.8,E=Math.exp(-w*dt),a=home.lift-(home.focus&&home.focus.sp&&!home.drag?1:0),j=(home.vz+w*a)*dt;home.lift-=a-(a+j)*E;home.vz=(home.vz-w*j)*E;}   // same spring, so the step back starts and ends softly
  {const st=G.aspect<1&&!!(home.focus&&home.focus.sp);if(st!==home.st){home.st=st;body.classList.toggle('standing',st);}}   // phone: the small lines under the title make way for the cloud
  if(home.sky){home.cloud-=dt*1.6;if(home.cloud<=0){home.cloud=0;home.sky.swap();$('#sky').textContent=`Clouds photographed on ${niceDate(home.sky.day.toISOString().slice(0,10),false)}`;$('#sky').classList.add('on');home.sky=null;}}else home.cloud=Math.min(1,home.cloud+dt*.8);
  const hit=home.hit?t-home.hit:9,soft=calmQ.matches,{cam}=homeCam(soft||hit>1.6?0:.011*Math.exp(-hit*3.4),t),pk=geo(PARK.lat,PARK.lon),hot=body.classList.contains('armed'),sun=realSun();
  G.bind(G.scene);E.draw(cam,{sun,p0:E.t.eu,b0:EU,k0:[1,0],p1:E.t.ldn,b1:LDN,k1:[1,0],time:t,cloud:home.cloud,state:atlas.tex,stateA:atlas.tex?1:0,ret:[...pk,.045],ret2:[hot?1:.55,t*.05,(t*.45)%1,0],retC:hot?[1,.18,.06]:[1,.5,.12]});
  flags.draw(cam,sun,t,G.aspect<1?1.45:1);const L=blasts.draw(cam,sun,t,CLOUD()),P={time:t,exposure:1.02,bloom:1,vignette:.5};
  if(L&&!soft){P.ring=[...L.at,.02+L.age*.62,.020*Math.exp(-L.age*3.2)];P.ringW=.035+L.age*.05;const f=home.flash?t-home.flash:9;if(f>=0&&f<.4)P.flash=v3.mul([.20,.13,.07],Math.exp(-f*13));}
  G.post(P);}
const CLOUD=()=>G.aspect<1?.128:.094;
/* the ground under a finger ({lat,lon,p}), or null for open sky; a near miss lands on the horizon */
function spot(x,y){const {cam}=homeCam(),r=$('#view').getBoundingClientRect(),nx=(x-r.left)/r.width*2-1,ny=1-(y-r.top)/r.height*2,d=v3.norm(v3.add(cam.f,v3.add(v3.mul(cam.rt,nx),v3.mul(cam.up,ny)))),b=v3.dot(cam.pos,d),h=b*b-(v3.dot(cam.pos,cam.pos)-1);if(h<-.22)return null;const p=v3.norm(v3.add(cam.pos,v3.mul(d,-b-Math.sqrt(Math.max(0,h)))));return {p,lat:Math.asin(clamp(p[1],-1,1))/RAD,lon:Math.atan2(p[0],p[2])/RAD};}
/* a finger on the globe: the cloud goes up at once; which country it was can wait until the tapping stops */
function strike(x,y){const s=spot(x,y);if(!s){clearTimeout(home.tell);clearTimeout(home.turn);UI.chip(null);return;}const now=performance.now()/1000;blasts.add(s.p,now);if(!home.flash||now-home.flash>.45)home.flash=now;home.hit=now;home.vx=0;
  const f=home.focus;home.focus=f&&f.sp?{lat:home.lat+home.vl/SPRING,lon:home.lon+home.vo/SPRING,sp:1}:null;   // mid-swing: brake smoothly to a stop
  Snd.wake();Snd.boom(x/innerWidth*1.4-.7);if(navigator.vibrate)navigator.vibrate(45);
  const no=()=>Show.on||UI.openSheet||home.drag||body.classList.contains('armed');
  // the swing waits until the tapping stops, so a quick run of taps is not chasing a moving globe
  clearTimeout(home.turn);home.turn=setTimeout(()=>{if(no())return;const f=home.focus;if(!(f&&f.sp))home.vo=home.vl=0;home.focus=stand(s);},350);
  clearTimeout(home.tell);home.tell=setTimeout(()=>{if(no())return;const c=atlas.at(s.lat,s.lon),f=home.focus;if(f&&f.sp)f.code=c?c.code:null;UI.chip(c);if(f&&f.sp){home.focus=f;if(!c)f.end=now+9;}},1100);}
function dragHome(){const s=$('#stage');
  s.addEventListener('pointerdown',e=>{if(e.target.closest('button')||home.drag||dead)return;home.drag={id:e.pointerId,x:e.clientX,y:e.clientY,x0:e.clientX,y0:e.clientY,t:e.timeStamp,t0:e.timeStamp};home.vx=home.vo=home.vl=0;});
  addEventListener('pointermove',e=>{const d=home.drag;if(!d||d.id!==e.pointerId)return;if(!d.on){if(Math.hypot(e.clientX-d.x0,e.clientY-d.y0)<7)return;d.on=true;home.focus=null;d.x=e.clientX;d.y=e.clientY;d.t=e.timeStamp;return;}
    const k=.28*(375/Math.min(innerWidth,innerHeight)),dx=(e.clientX-d.x)*k;home.lon-=dx;home.lat=clamp(home.lat+(e.clientY-d.y)*k,-70,78);home.vx=mix(home.vx,clamp(-dx/Math.max(.008,(e.timeStamp-d.t)/1000),-160,160),.5);d.x=e.clientX;d.y=e.clientY;d.t=e.timeStamp;});
  addEventListener('pointerup',e=>{const d=home.drag;if(!d||d.id!==e.pointerId)return;home.drag=null;if(d.on){if(e.timeStamp-d.t>90)home.vx=0;return;}if(e.timeStamp-d.t0>600)return;strike(e.clientX,e.clientY);});
  addEventListener('pointercancel',e=>{if(home.drag&&home.drag.id===e.pointerId)home.drag=null;});}

/* ---------- after the reveal: walk round the table with a finger ---------- */
const Look={p:new Map(),vy:0,vp:0,z:1,back:0,
  reset(){this.p.clear();this.vy=this.vp=0;this.used=false;body.classList.remove('looking','hint');},
  get moving(){return this.p.size>0||Math.abs(this.vy)+Math.abs(this.vp)>.004;},
  open(){return Show.on&&Show.served&&!dead&&Show.t>T.name+.8;},
  L(){return F.look||(F.look={yaw:0,pitch:0,zoom:1});},
  turn(dy,dp){const l=this.L();l.yaw+=dy;l.pitch=clamp(l.pitch+dp,-.38,.93);},
  busy(){this.used=true;body.classList.add('looking');body.classList.remove('hint');clearTimeout(this.back);},
  rest(ms=650){clearTimeout(this.back);this.back=setTimeout(()=>body.classList.remove('looking'),ms);},
  tick(dt){if(!this.p.size&&F.look&&(this.vy||this.vp)){this.turn(this.vy*dt,this.vp*dt);const k=Math.exp(-dt*3);this.vy*=k;this.vp*=k;if(Math.abs(this.vy)+Math.abs(this.vp)<.004)this.vy=this.vp=0;}
    if(!this.used&&Show.t>T.name+2.8)body.classList.add('hint');},
  bind(){const el=$('#verdict'),P=this.p,gap=()=>{const [a,b]=[...P.values()];return Math.hypot(a.x-b.x,a.y-b.y);};
    el.addEventListener('pointerdown',e=>{if(!this.open()||e.target.closest('button')||P.size>1)return;try{el.setPointerCapture(e.pointerId);}catch(_){}P.set(e.pointerId,{x:e.clientX,y:e.clientY,t:e.timeStamp});this.vy=this.vp=0;if(P.size===2){this.g0=gap();this.z0=this.L().zoom;}});
    el.addEventListener('pointermove',e=>{const o=P.get(e.pointerId);if(!o)return;const dx=e.clientX-o.x,dy=e.clientY-o.y;if(!o.on&&Math.hypot(dx,dy)<5&&P.size<2)return;const k=3.4/Math.min(innerWidth,innerHeight),dt=Math.max(.008,(e.timeStamp-o.t)/1000),n=P.size;o.x=e.clientX;o.y=e.clientY;o.t=e.timeStamp;if(!o.on){o.on=true;this.busy();if(n<2)return;}
      const a=-dx*k/n,b=dy*k*.62/n;this.turn(a,b);if(n<2){this.vy=mix(this.vy,clamp(a/dt,-7,7),.45);this.vp=mix(this.vp,clamp(b/dt,-3,3),.45);}else this.L().zoom=clamp(this.z0*this.g0/Math.max(20,gap()),.46,1.32);});
    const off=e=>{const o=P.get(e.pointerId);if(!o)return;P.delete(e.pointerId);if(P.size)this.vy=this.vp=0;else{if(e.timeStamp-o.t>90||calmQ.matches)this.vy=this.vp=0;this.rest(Math.abs(this.vy)>.6?1300:650);}};for(const n of ['pointerup','pointercancel'])el.addEventListener(n,off);
    el.addEventListener('wheel',e=>{if(!this.open())return;e.preventDefault();const l=this.L();if(e.ctrlKey||!e.shiftKey)l.zoom=clamp(l.zoom*Math.exp(e.deltaY*(e.ctrlKey?.01:.0016)),.46,1.32);this.busy();this.rest(900);},{passive:false});
    addEventListener('keydown',e=>{const d={ArrowLeft:[.12,0],ArrowRight:[-.12,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]}[e.key];if(d&&this.open()){e.preventDefault();this.vy+=d[0]*6;this.vp+=d[1]*6;this.L();this.busy();this.rest(1200);}});}};

/* ---------- the show ---------- */
const Show={on:false,t:0,ready:null,target:null,segs:null,report:null,
  prepare(target){ // picked as soon as the cover lifts, so the pictures and the dinner are waiting
    this.target=target;const known=SEED.some(s=>s.code===target.code),img=known?pic('assets/flags/'+target.code.toLowerCase()+'.webp').catch(()=>blankFlag(target)):Promise.resolve(blankFlag(target));
    this.ready=img.then(flag=>{if(this.target!==target||dead)return;const pool=S.hot();F.arm({target,pool:pool.length?pool:SEED,all:SEED,flag,borders,from:homeCam().from,sun:realSun()});});},
  async start(){if(this.on||!this.target)return;this.on=true;UI.chip(null);try{await this.ready;}catch(e){console.error(e);dead=true;body.classList.add('flat');}if(Snd.busy)await Promise.race([Snd.busy,sleep(2500)]);
    body.classList.add('away');body.classList.remove('served');this.served=false;this.hudKey='';Look.reset();if(dead)return this.flat();
    Object.assign(F.o,{from:homeCam().from,sun:realSun(),flags,blasts:cam=>{const n=performance.now()/1000;blasts.draw(cam,realSun(),n,CLOUD());},state:atlas.tex,ft:performance.now()/1000});F.look=null;late=[];
    this.segs=calmQ.matches?[[T.orbit+2.2,T.entry],[T.boom+2.6,1e9]]:[[0,1e9]];this.seg=0;this.seek(this.segs[0][0]);},
  /* no 3D on this device: a plain countdown, then the answer */
  async flat(){for(const n of [3,2,1]){$('#big').className='count';$('#big').textContent=n;Snd.tap('cover',.8);await sleep(750);}$('#big').textContent='';this.serve();},
  seek(t){this.t=t;this.t0=performance.now()-t*1000;Snd.play(t);},
  tick(now,dt){let t=(now-this.t0)/1000;if(t<0)t=0;const s=this.segs[this.seg];if(t>=s[1]){this.seg++;this.seek(this.segs[this.seg][0]);t=this.t;}
    this.t=t;if(this.served)Look.tick(dt);F.frame(t,q());this.hud(t);if(!this.served&&t>=T.name-.02)this.serve();},
  skip(){if(!this.on||this.served||!this.segs||dead)return;this.seg=this.segs.length-1;this.seek(this.t<T.lid-.12?T.lid-.12:T.name-.05);},
  disarm(){body.classList.remove('armed');$('#cover').setAttribute('aria-pressed','false');$('#fire').disabled=true;$('#order').textContent='Lift the cover';this.target=null;},
  end(filed){if(!this.on)return;Snd.stop(.5);const c=this.target;this.on=false;this.segs=null;Look.reset();body.classList.remove('away','served');this.disarm();if(dead&&G){location.reload();return;}
    home.lon=c.lon;home.lat=clamp(c.lat,-50,60);home.vx=0;home.focus=null;if(filed){if(flags)flags.plant(c.code);UI.chip(c,'On the map. Write it up after dinner.');}$('#cover').focus({preventScroll:true});},
  file(){if(!this.report)return;S.history.unshift(this.report);this.report=null;S.advance();const ok=S.save();UI.home();if(navigator.storage&&navigator.storage.persist)navigator.storage.persist().catch(()=>{});this.end(true);setTimeout(()=>Snd.tap('flag'),550);if(!ok)UI.toast('This browser could not save it. Open Settings and save a copy.');else setTimeout(()=>{if(!this.on&&!UI.openSheet)UI.offer();},1700);},
  /* words on top of the picture */
  hud(t){
    let big='',cls='',card=null,tele='';const n=v=>Math.round(v).toLocaleString('en-GB');
    if(t<T.pad){let d=5;for(const [a,k] of DEFCON)if(t>=a)d=k;big=`<small>Defcon</small>${d}`;}
    else if(t<T.ign){if(t<T.pad+1.15)card=['Thames Barrier Park','London, 51.50 N 0.04 E'];const c=Math.ceil((T.ign-t)/.72);if(c<=3&&c>0){big=String(c);cls='count';}}
    else if(t<T.space){const u=Math.max(0,t-T.lift);tele=`ALT ${n(1.7+1.2*u+6.2*u*u)} m\nVEL ${n(1.2+12.4*u)} m/s`;}
    else if(t<T.stage){card=['Second course','Climbing over Europe'];tele=`ALT ${n(mix(212,255,(t-T.space)/2))} km\nVEL ${n(mix(6900,7300,(t-T.space)/2))} m/s`;}
    else if(t<T.fairing){card=['Stage separation','Booster falls into the North Sea'];}
    else if(t<T.orbit){card=t>T.fairing+.7?['Payload deployed','One fork, one knife, one spoon']:null;}
    else if(t<T.lock){const h=F.hops[F.hopAt(t-T.orbit)];if(t-T.orbit>=F.hops[0].t)big=`<small>Where are we eating?</small>${esc(h.c.name)}`;cls='name';}
    else if(t<T.entry){big='<small>Target locked</small><i></i>';cls='lock';}
    else if(t<T.hush){const k=(t-T.entry)/(T.hush-T.entry);tele=`ALT ${n(Math.exp(mix(Math.log(860),Math.log(4),Math.pow(k,1.25))))} km\nVEL ${n(mix(7800,3100,k))} m/s`;}
    const key=big+cls;if(key!==this.hudKey){this.hudKey=key;const b=$('#big');b.className=cls;b.innerHTML=big;b.style.fontSize='';if(cls.includes('name')){const w=innerWidth-36,s=measure(F.hops[F.hopAt(t-T.orbit)].c.name.toUpperCase());b.style.fontSize=Math.min(w/s,innerHeight*.13,innerWidth*.23)+'px';}}
    const c=$('#card');if(card){if(c.dataset.k!==card[0]){c.dataset.k=card[0];c.children[0].textContent=card[0];c.children[1].textContent=card[1];}c.classList.add('on');}else c.classList.remove('on');
    const te=$('#tele');if(te.textContent!==tele)te.textContent=tele;},
  serve(){this.served=true;const c=this.target,v=S.visits.get(c.code),by=S.duty(),r=this.report=S.entry(c,by),e=v&&v.entry;
    $('#vKick').textContent=v?'Back for more':'Tonight we eat';setName($('#vName'),c.name);$('#vDish').textContent=c.dish?menu(c.dish):'National cuisine, reconnaissance required';
    $('#vPrev').textContent=e?`Last time: ${e.rating?'★'.repeat(e.rating)+' ':''}${niceDate(e.date)}${e.restaurant?', '+e.restaurant:''}`:'';$('#vPrev').hidden=!e;
    $('#vOp').textContent=menuCase(r.codename)+(by?`, authorised by ${by}`:'');if(dead)$('#verdict').style.backgroundImage=SEED.some(s=>s.code===c.code)?`linear-gradient(#0008,#000c),url(assets/flags/${c.code.toLowerCase()}.webp)`:'';
    body.classList.add('served');UI.say(`${v?'Back for more':'Tonight we eat'}: ${c.name}. ${$('#vDish').textContent}`);setTimeout(()=>{if(this.served)$('#vFile').focus({preventScroll:true});},600);}
};
const mctx=document.createElement('canvas').getContext('2d');
const measure=s=>{mctx.font='900 100px '+getComputedStyle(document.documentElement).getPropertyValue('--cond');return Math.max(.1,mctx.measureText(s).width/100*.985);};
/* the largest setting of the name that fits: every way of breaking it into lines is tried */
function setName(el,name){const wide=innerWidth>innerHeight,W=wide?innerWidth*.44:innerWidth-36,H=innerHeight*(wide?innerHeight<450?.34:.5:.27),w=name.toUpperCase().split(' ');let best=null;
  for(let m=0;m<1<<Math.min(6,w.length-1);m++){const L=[[]];w.forEach((x,i)=>{L[L.length-1].push(x);if(i<w.length-1&&m>>i&1)L.push([]);});const l=L.map(a=>a.join(' ')),fs=Math.min(W/Math.max(...l.map(measure)),H/(l.length*.84),wide?260:190);if(!best||fs>best.fs*1.02)best={fs,l};}
  el.style.fontSize=best.fs.toFixed(1)+'px';el.setAttribute('aria-label',name);let i=0;el.innerHTML=best.l.map(l=>`<span class="w" style="display:block" aria-hidden="true">${[...l].map(c=>`<span style="--i:${i++}">${esc(c)}</span>`).join('')}</span>`).join('');}
function blankFlag(c){const k=document.createElement('canvas');k.width=512;k.height=384;const x=k.getContext('2d');x.fillStyle='#f4efe2';x.fillRect(0,0,512,384);x.fillStyle='#b3200f';x.font='900 220px '+getComputedStyle(document.documentElement).getPropertyValue('--cond');x.textAlign='center';x.textBaseline='middle';x.fillText(c.code,256,206);return k;}

/* ---------- controls ---------- */
const forced=()=>{const p=new URLSearchParams(location.search).get('to');return p&&SEED.find(c=>c.code===p.toUpperCase());};
function controls(){
  $('#cover').addEventListener('click',()=>{if(Show.on)return;Snd.wake();const c=forced()||S.draw();if(!c){UI.toast('No countries are on the list, so there is nowhere to go.','Open Countries',()=>UI.open('pool'));return;}
    clearTimeout(home.tell);clearTimeout(home.turn);Snd.tap('cover');UI.chip(null);body.classList.add('armed');$('#cover').setAttribute('aria-pressed','true');$('#fire').disabled=false;$('#order').textContent='Hold to launch';Show.prepare(c);if(document.activeElement===$('#cover'))$('#fire').focus({preventScroll:true});});
  const f=$('#fire');let raf=0,t0=0,press=null;const off=ok=>{if(press&&raf&&ok!==true)press.off();press=null;cancelAnimationFrame(raf);raf=0;f.classList.remove('hold');f.style.setProperty('--p',0);};
  const on=()=>{if(raf||Show.on||f.disabled)return;Snd.wake();press=Snd.tap('hold');t0=performance.now();f.classList.add('hold');const step=()=>{const p=(performance.now()-t0)/9;f.style.setProperty('--p',Math.min(100,p));if(p>=100){off(true);if(navigator.vibrate)navigator.vibrate([30,40,120]);Show.start();return;}raf=requestAnimationFrame(step);};raf=requestAnimationFrame(step);};
  f.addEventListener('pointerdown',e=>{try{f.setPointerCapture(e.pointerId);}catch(_){}on();});for(const n of ['pointerup','pointercancel','blur'])f.addEventListener(n,off);
  f.addEventListener('keydown',e=>{if((e.key===' '||e.key==='Enter')&&!e.repeat){e.preventDefault();on();}});f.addEventListener('keyup',off);f.addEventListener('contextmenu',e=>e.preventDefault());
  $('#skip').addEventListener('click',()=>Show.skip());$('#vAgain').addEventListener('click',()=>Show.end());$('#vFile').addEventListener('click',()=>Show.file());
  addEventListener('keydown',e=>{if(e.key==='Escape'&&Show.on){if(Show.served)Show.end();else Show.skip();}});
  addEventListener('resize',()=>{if(G)fit();if(Show.served)setName($('#vName'),Show.target.name);});
  let away=0;document.addEventListener('visibilitychange',()=>{if(document.hidden){away=performance.now();if(Snd.ctx)Snd.ctx.suspend().catch(()=>{});}else{if(Show.on)Show.t0+=performance.now()-away;if(Snd.ctx)Snd.ctx.resume().catch(()=>{});last=performance.now();}});
  $('#view').addEventListener('webglcontextlost',e=>{e.preventDefault();dead=true;body.classList.add('flat');if(Show.on&&!Show.served)Show.serve();else if(!Show.on&&!UI.openSheet)setTimeout(()=>location.reload(),400);});
  Look.bind();dragHome();}
const hooks={
  changed(){if(!atlas||dead)return;const off=new Set(SEED.map(s=>s.code));for(const c of S.countries)if(c.active)off.delete(c.code);const eaten=new Set(S.visits.keys());eaten.forEach(k=>off.delete(k));atlas.state(eaten,off);flags.set(SEED.filter(s=>S.visits.has(s.code)));},
  look(c){const f=home.focus;if(c&&f&&f.sp&&f.code===c.code)return;home.focus=c?{lat:c.lat,lon:c.lon}:null;},   // the card of the struck country keeps the standing view
  sheet(open){if(open&&body.classList.contains('armed')&&!Show.on)Show.disarm();if(!open&&dead&&G)location.reload();},
  launch(c){Snd.wake();Show.prepare(c);Show.start();},
  sound(){Snd.wake();Snd.level();},tick(f){Snd.wake();Snd.tap('tap',.9,Math.pow(f/900,.35));}
};

/* ---------- frame loop ---------- */
let last=0,drawn=0;
function loop(now){requestAnimationFrame(loop);if(document.hidden||dead)return;const ms=now-last;last=now;frameNo++;const since=now-drawn;
  if(Show.on&&Show.segs){if(Show.served&&Show.t>T.end+6&&!Look.moving&&since<30)return;}            // idle: half rate, cooler phone
  else if(UI.openSheet&&innerWidth<700||!(home.drag||blasts.live||Math.abs(home.vx)>4||home.focus)&&since<30)return;
  drawn=now;const dt=Math.min(.1,since/1000);
  try{if(Show.on&&Show.segs){Show.tick(now,dt);pace(ms);}else{if(blasts.live)blasts.pace(ms);drawHome(now/1000,dt);}}catch(e){console.error(e);}}

(async()=>{
  S.boot();UI.init(hooks);controls();Snd.fetch();
  try{
    G=new Gfx($('#view'));boot(12);fit();E=new Globe(G);const phone=Math.min(screen.width,screen.height)<700;
    const [,b,sheet]=await Promise.all([E.load('assets/',!phone).then(()=>boot(48)),get('assets/borders.json','json').catch(()=>null),pic('assets/flags.webp').catch(()=>null)]);borders=b;boot(60);
    atlas=new Atlas(G,b,SEED);flags=new Flags(G,sheet,SEED.map(s=>s.code).sort());hooks.changed();
    await sleep(30);F=new Film(G,E);blasts=new Blasts(G,F.noise);boot(82);await sleep(30);
    F.arm({target:SEED[0],pool:SEED.slice(0,30),all:SEED,flag:blankFlag(SEED[0]),borders,from:homeCam().from,sun:realSun(),dry:true});
    F.warm(q());blasts.add(geo(home.lat,home.lon),0);drawHome(1,.01);blasts.list=[];const gl=G.gl,px=new Uint8Array(4),sync=()=>gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);sync();
    // a short measurement decides the starting quality
    let a=performance.now();for(let i=0;i<4;i++)F.frame(35+i*.02,q());sync();const ms=(performance.now()-a)/4;tier=ms<13?0:ms<18?1:ms<26?2:ms<40?3:4;fit();window.__q={ms,tier};
    boot(100);last=drawn=performance.now();requestAnimationFrame(loop);
    if(navigator.onLine!==false)sleep(900).then(()=>E.live(!phone,async()=>{while(Show.on||document.hidden||home.drag)await sleep(300);})).then(s=>{if(!s)return;const go=()=>{if(Show.on)setTimeout(go,1500);else home.sky=s;};go();}).catch(()=>{});
  }catch(e){console.error(e);dead=true;G=null;body.classList.add('flat');}
  setTimeout(()=>UI.nudge(),2500);if('serviceWorker' in navigator&&(location.protocol==='https:'||/[?&]sw\b/.test(location.search)))navigator.serviceWorker.register('sw.js').catch(()=>{});
  body.classList.add('ready');window.__app={Show,F,G,Snd,S,UI,T,home,Look,flags,atlas,blasts,strike,homeCam,paint:drawHome,get tier(){return tier;}};
})();

})();
