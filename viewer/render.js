"use strict";
// One local GLB, one indexed draw and one full-screen light/ground pass.
// The viewer accepts the same single-primitive subset that 3D Studio writes.
const TAU = Math.PI * 2;
const clamp = (v,a,b) => Math.max(a,Math.min(b,v));
function invariant(ok, message="This file is not a complete 3D Studio GLB.") {
    if (!ok) throw new Error(message);
}
function surfaceNormals(p,idx){
    // The optional dense raw export has no normals. Reconstruct area-weighted
    // normals when a raw model is opened manually, without changing the file.
    const n=new Float32Array(p.length);
    for(let i=0;i<idx.length;i+=3){
        const a=3*idx[i],b=3*idx[i+1],c=3*idx[i+2];
        const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2];
        const u=p[c]-p[a],v=p[c+1]-p[a+1],w=p[c+2]-p[a+2];
        const nx=y*w-z*v,ny=z*u-x*w,nz=x*v-y*u;
        for(let j=i;j<i+3;j++){
            const k=3*idx[j];n[k]+=nx;n[k+1]+=ny;n[k+2]+=nz;
        }
    }
    for(let i=0;i<n.length;i+=3){
        const len=Math.sqrt(n[i]*n[i]+n[i+1]*n[i+1]+n[i+2]*n[i+2]);
        if(len>1e-16){n[i]/=len;n[i+1]/=len;n[i+2]/=len;}else n[i+1]=1;
    }
    return n;
}

function contactMap(m){
    // Estimate proximity to the floor from the actual projected geometry.
    // A small blurred footprint occupies 64 KiB, with no shadow framebuffer.
    const side=256, field=new Uint8Array(side*side),temp=new Uint8Array(field.length);
    const step=3*Math.max(1,Math.floor(m.pos.length/1200000));
    for(let i=0;i<m.pos.length;i+=step){
        const h=(m.pos[i+1]-m.center[1])*m.scale+m.extent[1];
        if(h>.43)continue;
        const x=Math.round(127.5+100*m.scale*(m.pos[i]-m.center[0]));
        const z=Math.round(127.5+100*m.scale*(m.pos[i+2]-m.center[2]));
        const w=Math.round(255*Math.exp(-8*h));
        for(let k=-1;k<=1;k++)for(let j=-1;j<=1;j++){
            const off=(z+k)*side+x+j;field[off]=Math.max(w,field[off]);
        }
    }
    for(let pass=0;pass<3;pass++){
        for(let i=2;i<field.length-2;i++)temp[i]=(field[i-2]+field[i-1]+field[i]+field[i+1]+field[i+2])/5;
        for(let i=512;i<field.length-512;i++)field[i]=(temp[i-512]+temp[i-256]+temp[i]+temp[i+256]+temp[i+512])/5;
    }
    return field;
}
async function parseModel(buffer){
    invariant(buffer.byteLength >= 28);
    const head=new DataView(buffer), word=i=>head.getUint32(i,true);
    const n=word(12), base=28+n;
    invariant(word(0)===0x46546c67 && word(4)===2 && word(8)===buffer.byteLength);
    invariant(n<=8e6 && base<=buffer.byteLength && word(16)===0x4e4f534a && word(24+n)===0x004e4942);
    const dataSize=word(20+n);
    invariant(base+dataSize===buffer.byteLength);
    const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,n)));
    const prim=doc.meshes?.[0]?.primitives?.[0];
    invariant(prim && (prim.mode??4)===4 && doc.meshes.length===1 &&
        doc.meshes[0].primitives.length===1 && doc.buffers.length===1 && !doc.buffers[0].uri,
        "Choose a GLB with a single embedded triangle mesh.");
    const view=i=>{
        const v=doc.bufferViews[i], off=v.byteOffset??0;
        invariant((v.buffer??0)===0 && Number.isSafeInteger(off) && off>=0 &&
            Number.isSafeInteger(v.byteLength) && v.byteLength>0 && off+v.byteLength<=dataSize);
        return {start:base+off,len:v.byteLength,stride:v.byteStride};
    };
    const get=(i,kind)=>{
        const a=doc.accessors[i], v=view(a.bufferView), off=a.byteOffset??0;
        const cols={VEC3:3,VEC2:2,SCALAR:1}[kind];
        const C=kind==="SCALAR"?({5123:Uint16Array,5125:Uint32Array})[a.componentType]:
            a.componentType===5126?Float32Array:undefined;
        invariant(C && a.type===kind && !a.sparse && (!v.stride || v.stride===C.BYTES_PER_ELEMENT*cols),
            "Open a 3D Studio GLB with unpacked vertex data.");
        invariant(Number.isSafeInteger(a.count) && a.count>0 && Number.isSafeInteger(off) && off>=0 &&
            off+a.count*cols*C.BYTES_PER_ELEMENT<=v.len);
        return new C(buffer,v.start+off,a.count*cols);
    };
    const pos=get(prim.attributes.POSITION,"VEC3");
    const idx=get(prim.indices,"SCALAR");
    invariant(idx.length%3===0 && pos.length>=9);
    for(let i=0;i<idx.length;i++) invariant(idx[i]<pos.length/3);
    const norm=prim.attributes.NORMAL==null?surfaceNormals(pos,idx):get(prim.attributes.NORMAL,"VEC3");
    invariant(norm.length===pos.length);
    const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
    for(let i=0;i<pos.length;i++){
        invariant(Number.isFinite(pos[i]) && Number.isFinite(norm[i]));
        const a=i%3;
        min[a]=Math.min(min[a],pos[i]);max[a]=Math.max(max[a],pos[i]);
    }
    const center=max.map((x,i)=>(x+min[i])*.5),extent=max.map((x,i)=>(x-min[i])*.5);
    const scale=1/Math.max(...extent);
    invariant(Number.isFinite(scale) && scale>0);
    const mat=doc.materials?.[prim.material??0]?.pbrMetallicRoughness;
    const map=mat?.baseColorTexture;
    let uv=null,blob=null,bitmap=null;
    if(map){
        uv=get(prim.attributes.TEXCOORD_0,"VEC2");
        invariant(uv.length*3===pos.length*2);
        const image=doc.images[doc.textures[map.index].source];
        invariant(!image.uri && ["image/png","image/jpeg"].includes(image.mimeType),
                  "Only embedded PNG and JPEG maps are supported.");
        const chunk=view(image.bufferView);
        invariant(chunk.len<100*1024*1024);
        blob=new Blob([new Uint8Array(buffer,chunk.start,chunk.len)],{type:image.mimeType});
        bitmap=await createImageBitmap(blob);
        if(Math.max(bitmap.width,bitmap.height)>8192){bitmap.close();throw Error("Use a map up to 8192 pixels.");}
    }
    return {pos,norm,idx,uv,bitmap,blob,center,extent:extent.map(x=>x*scale),scale};
}

const vertSource = [
"#version 300 es",
"layout(location=0) in vec3 position; layout(location=1) in vec3 normal; layout(location=2) in vec2 st;",
"uniform vec3 center; uniform float scale,aspect,zoom; uniform vec2 pan; uniform mat3 view;",
"out vec3 vN; out vec2 vUV;",
"void main(){",
" vec3 q = view * ((position-center)*scale);",
" float w=1.-q.z*.13;",
" gl_Position=vec4(q.xy*zoom/vec2(aspect,1.)+pan*w,-q.z*.31,w);",
" vN=view*normal; vUV=st;",
"}"
].join("\n");
const fragSource = [
"#version 300 es",
"precision highp float;",
"in vec3 vN; in vec2 vUV; out vec4 color;",
"uniform sampler2D albedo; uniform int mode,light; uniform float az,ex;",
"void main(){",
" vec3 n=normalize(vN); if(!gl_FrontFacing)n=-n;",
" vec3 rgb=mode==0?texture(albedo,vUV).rgb:vec3(.62,.665,.72);",
" if(mode==2)rgb=vec3(.039,.079,.113);",
" if(mode==3){color=vec4(.44,.84,.98,1.);return;}",
" if(light!=2){",
"   vec3 l=normalize(vec3(sin(az),.83,cos(az)));",
"   vec3 back=normalize(vec3(-.94*l.x,.45,-.65*l.z));",
"   float ndl=dot(n,l); float rim=pow(1.-clamp(n.z,0.,1.),3.);",
"   vec3 fill=mix(vec3(.21,.18,.17),vec3(.34,.38,.45),n.y*.5+.5);",
"   float diff=clamp(.19+.81*ndl,0.,1.);",
"   float kick=pow(max(0.,dot(n,back)),2.);",
"   vec3 h=normalize(l+vec3(0.,0.,1.));",
"   float gloss=pow(max(0.,dot(n,h)),26.);",
"   vec3 lit=fill+vec3(1.,.945,.866)*diff+vec3(.46,.66,.9)*kick;",
"   if(light==1)lit=.48*fill+vec3(.84,.9,1.1)*diff*.73+vec3(1.6,1.19,.84)*kick;",
"   rgb=rgb*lit+gloss*(mode==0?.045:.105)+rim*vec3(.11,.13,.15)*(light==1?2.:.78);",
" }",
" rgb*=exp2(ex);",
" rgb=max(rgb,vec3(0.));",
" color=vec4(mix(12.92*rgb,1.055*pow(rgb,vec3(1./2.4))-.055,step(.0031308,rgb)),1.);",
"}"
].join("\n");
const screenVertex=[
"#version 300 es",
"out vec2 tc;",
"void main(){tc=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(tc*2.-1.,0.,1.);}"
].join("\n");
const screenFragment=[
"#version 300 es",
"precision highp float; precision highp sampler2D;",
"in vec2 tc; out vec4 outputColor; uniform sampler2D rgb,depth,contact;",
"uniform vec2 pixel,pan; uniform float aspect,zoom; uniform mat3 view; uniform vec3 extent;",
"uniform int bg,grid,quality;",
"vec3 backdrop(){",
"  vec2 uv=(tc*2.-1.-pan)*vec2(aspect,1.)/zoom;",
"  vec3 side=(transpose(view)*vec3(uv,0.)), ray=transpose(view)*vec3(-.13*uv,1.);",
"  float t=(-extent.y-side.y)/max(.0001,ray.y);",
"  vec2 plane=(side+ray*t).xz;",
"  float fade=exp(-dot(plane,plane)*.24)*smoothstep(.00,.14,ray.y);",
"  float l=exp(-.80*dot(uv,uv))+.24*tc.y;",
"  vec3 base=bg==2?mix(vec3(.76,.78,.79),vec3(.94,.95,.955),l):",
"    bg==1?vec3(.033,.041,.054)+l*.046:vec3(.104,.134,.168)+vec3(.096,.11,.129)*l;",
"  vec2 s=plane*4.; vec2 fw=max(fwidth(s),vec2(.0001));",
"  vec2 edge=abs(fract(s-.5)-.5)/fw;",
"  float g=(1.-min(min(edge.x,edge.y),1.))*(1.-smoothstep(.08,.55,max(fw.x,fw.y)));",
"  if(grid==1) base+=g*fade*(bg==2?-.125:.092);",
"  vec2 shadows=plane/max(vec2(.26),extent.xz)*vec2(1.1,1.25);",
"  float shadow=exp(-1.9*dot(shadows,shadows))*smoothstep(-.02,.06,ray.y);",
"  float sole=texture(contact,.5+plane*(100./256.)).r*smoothstep(0.,.035,ray.y);",
"  base*=(1.-shadow*(bg==2?.19:.41))*(1.-.87*sole);",
"  return base;",
"}",
"void main(){",
"  vec3 ground=backdrop();",
"  float z=texture(depth,tc).x;",
"  vec4 center=texture(rgb,tc);vec3 c=mix(ground,center.rgb,center.a);",
"  if(quality==1 && z<1.){",
"    float occ=0.; float angle=6.2831853*fract(dot(floor(gl_FragCoord.xy),vec2(.75488,.56984)));",
"    vec2 dir=vec2(cos(angle),sin(angle));",
"    for(int i=0;i<14;i++){",
"      float r=(float(i)+1.)*.00155;",
"      dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;",
"      vec2 offset=dir*r*zoom/vec2(aspect,1.);",
"      float d=texture(depth,tc+offset).x;float d2=texture(depth,tc-offset).x;",
"      float a=clamp((z-d)*3.5/r,-1.,1.);float b=clamp((z-d2)*3.5/r,-1.,1.);",
"      float influence=1.-smoothstep(.004,.028,max(abs(z-d),abs(z-d2)));",
"      occ+=clamp(a+b-.08,0.,1.)*influence;",
"    }",
"    c*=1.-.52*occ/14.;",
"  }",
"  vec4 f=(texture(rgb,tc+vec2(pixel.x,0.))+texture(rgb,tc-vec2(pixel.x,0.))+",
"          texture(rgb,tc+vec2(0.,pixel.y))+texture(rgb,tc-vec2(0.,pixel.y)))*.25;",
"  vec3 smoothEdge=ground*(1.-f.a)+f.rgb;",
"  c=mix(c,smoothEdge,abs(f.a-center.a)>.015?.39:.04);",
"  outputColor=vec4(c,1.);",
"}"
].join("\n");

function createRenderer(canvas){
    const gl=canvas.getContext("webgl2",{alpha:false,antialias:false,depth:false,stencil:false,powerPreference:"low-power"});
    invariant(gl,"Turn on browser graphics acceleration or open this file in a WebGL 2 browser.");
    const program=(vs,fs)=>{
        const p=gl.createProgram();
        for(const [type,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
            const shader=gl.createShader(type);gl.shaderSource(shader,src);gl.compileShader(shader);
            invariant(gl.getShaderParameter(shader,gl.COMPILE_STATUS),gl.getShaderInfoLog(shader));
            gl.attachShader(p,shader);gl.deleteShader(shader);
        }
        gl.linkProgram(p);invariant(gl.getProgramParameter(p,gl.LINK_STATUS),gl.getProgramInfoLog(p));
        const loc={};
        for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){
            const n=gl.getActiveUniform(p,i).name;loc[n]=gl.getUniformLocation(p,n);
        }
        return {p,loc};
    };
    const mesh=program(vertSource,fragSource),post=program(screenVertex,screenFragment);
    let frame=null,color=null,depth=null,asset=null;
    const tex=(filter=gl.NEAREST)=>{
        const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);
        for(const target of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,target,gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,filter);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,filter);
        return t;
    };
    function remove(){
        if(!asset)return;
        gl.bindVertexArray(null);
        for(const b of asset.buffers)gl.deleteBuffer(b);
        gl.deleteTexture(asset.texture);gl.deleteTexture(asset.contact);gl.deleteVertexArray(asset.vao);asset=null;
    }
    function load(m){
        remove();
        const vao=gl.createVertexArray();gl.bindVertexArray(vao);
        const buffers=[];
        const make=(a,t=gl.ARRAY_BUFFER)=>{
            const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(t,b);gl.bufferData(t,a,gl.STATIC_DRAW);return b;
        };
        [m.pos,m.norm,m.uv].forEach((a,i)=>{
            if(!a)return;
            make(a);gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,i===2?2:3,gl.FLOAT,false,0,0);
        });
        const faces=make(m.idx,gl.ELEMENT_ARRAY_BUFFER);
        gl.activeTexture(gl.TEXTURE0);
        const texture=tex(gl.LINEAR);
        if(m.bitmap){
            let map=m.bitmap;
            if(Math.max(map.width,map.height)>2048){
                const c=document.createElement("canvas"), ratio=2048/Math.max(map.width,map.height);
                c.width=Math.max(1,Math.round(map.width*ratio)); c.height=Math.max(1,Math.round(map.height*ratio));
                c.getContext("2d").drawImage(map,0,0,c.width,c.height); map=c;
            }
            gl.texImage2D(gl.TEXTURE_2D,0,gl.SRGB8_ALPHA8,gl.RGBA,gl.UNSIGNED_BYTE,map);
            gl.generateMipmap(gl.TEXTURE_2D);
            gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
        }else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([255,255,255,255]));
        const contact=tex(gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,256,256,0,gl.RED,gl.UNSIGNED_BYTE,contactMap(m));
        gl.bindVertexArray(null);
        asset={vao,buffers,texture,faces,contact,edges:null,center:m.center,scale:m.scale,extent:m.extent,
               idx:m.idx,type:m.idx instanceof Uint32Array?gl.UNSIGNED_INT:gl.UNSIGNED_SHORT,make};
    }
    function size(){
        const width=Math.max(1,canvas.clientWidth),height=Math.max(1,canvas.clientHeight);
        const ratio=Math.min(devicePixelRatio||1,2,Math.sqrt(2320000/(width*height)),4096/Math.max(width,height));
        const w=Math.max(1,Math.round(width*ratio)),h=Math.max(1,Math.round(height*ratio));
        if(!frame||w!==canvas.width||h!==canvas.height){
            canvas.width=w; canvas.height=h;
            if(frame){gl.deleteFramebuffer(frame);gl.deleteTexture(color);gl.deleteTexture(depth);}
            frame=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,frame);
            gl.activeTexture(gl.TEXTURE0);
            color=tex();gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,w,h);
            gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,color,0);
            depth=tex();gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,w,h);
            gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,depth,0);
            invariant(gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE,"Display buffer unavailable. Reduce the window size.");
        }
        gl.viewport(0,0,w,h);return [w,h];
    }
    function draw(cam){
        if(!asset||gl.isContextLost())return;
        const [w,h]=size(),aspect=w/h,zoom=cam.zoom*Math.min(1,aspect);
        const cy=Math.cos(cam.yaw),sy=Math.sin(cam.yaw),cp=Math.cos(cam.pitch),sp=Math.sin(cam.pitch);
        const mat=[cy,-sy*sp,sy*cp, 0,cp,sp, -sy,-cy*sp,cy*cp];
        const set=p=>{
            gl.useProgram(p.p);
            const l=p.loc;gl.uniformMatrix3fv(l.view,false,mat);
            gl.uniform1f(l.aspect,aspect);gl.uniform1f(l.zoom,zoom);gl.uniform2fv(l.pan,cam.pan);return l;
        };
        gl.bindFramebuffer(gl.FRAMEBUFFER,frame);
        gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
        gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
        gl.bindVertexArray(asset.vao);
        gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,asset.texture);
        const u=set(mesh);
        gl.uniform1i(u.albedo,0);gl.uniform1i(u.light,cam.light);gl.uniform1i(u.mode,cam.mode);
        gl.uniform1f(u.az,cam.az); gl.uniform1f(u.ex,cam.ex);
        gl.uniform1f(u.scale,asset.scale);gl.uniform3fv(u.center,asset.center);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,asset.faces);
        if(cam.mode===2){gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);}
        gl.drawElements(gl.TRIANGLES,asset.idx.length,asset.type,0);
        if(cam.mode===2){
            gl.disable(gl.POLYGON_OFFSET_FILL);
            if(!asset.edges){
                const id=asset.idx, e=new id.constructor(id.length*2);
                for(let i=0,j=0;i<id.length;i+=3){
                    e[j++]=id[i];e[j++]=id[i+1];e[j++]=id[i+1];e[j++]=id[i+2];e[j++]=id[i+2];e[j++]=id[i];
                }
                asset.edges=asset.make(e,gl.ELEMENT_ARRAY_BUFFER);
            }
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,asset.edges);gl.uniform1i(u.mode,3);
            gl.drawElements(gl.LINES,asset.idx.length*2,asset.type,0);
        }else if(asset.edges){
            gl.deleteBuffer(asset.edges);asset.buffers.pop();asset.edges=null;
        }
        gl.bindVertexArray(null);gl.disable(gl.DEPTH_TEST);gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        const s=set(post);
        gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,color);
        gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,depth);
        gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,asset.contact);
        gl.uniform1i(s.rgb,0);gl.uniform1i(s.depth,1);gl.uniform1i(s.contact,2);
        gl.uniform2f(s.pixel,1/w,1/h);gl.uniform3fv(s.extent,asset.extent);
        gl.uniform1i(s.bg,cam.bg);gl.uniform1i(s.grid,cam.grid?1:0);
        gl.uniform1i(s.quality,(cam.mode!==2&&cam.light!==2&&!cam.moving)?1:0);
        gl.drawArrays(gl.TRIANGLES,0,3);
        return mat;
    }
    return {load,draw,remove};
}
