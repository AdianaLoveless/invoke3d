(function(){
    const $=id=>document.getElementById(id);
    const stage=$("stage"), canvas=$("scene"), empty=$("empty"), axis=$("axis"), file=$("file");
    const fmt=x=>Number(x).toLocaleString("en-US");
    const camera={mode:1,light:0,bg:0,grid:true,az:-35*Math.PI/180,ex:0,spin:false,
                  zoom:.78,yaw:-.22,pitch:.1,pan:[0,0],moving:false};
    let render,active=false,serial=0,imgURL="",title="Model",frame=0,last=0,messageTimer,inMotion;
    const mobile=matchMedia("(max-width:830px)");
    const state=(b,value)=>b.setAttribute("aria-pressed",String(!!value));
    const buttons=(key,value)=>document.querySelectorAll("[data-"+key+"]").forEach(
        b=>state(b,String(b.dataset[key])===String(value)));
    const pick=()=>file.click();
    function note(s){
        const n=$("toast");n.textContent=s;n.hidden=false;
        clearTimeout(messageTimer);messageTimer=setTimeout(()=>n.hidden=true,3600);
    }
    function message(heading,text,ready=false){
        empty.hidden=false;
        empty.querySelector(".loader").hidden=ready;
        empty.querySelector("h1").textContent=heading;empty.querySelector("p").textContent=text;
        empty.querySelector("button")?.remove();
        if(ready){
            const b=document.createElement("button");b.textContent="Open GLB";b.onclick=pick;empty.appendChild(b);
        }
    }
    function panel(on){
        $("sidebar").hidden=!on;$("panel").setAttribute("aria-expanded",String(on));request();
    }
    function compass(mat){
        if(!mat)return;
        const a=axis.getContext("2d");a.clearRect(0,0,172,172);a.save();a.translate(86,86);
        const colors=camera.bg===2?["#b53745","#187861","#2467b2"]:["#fa8989","#79deac","#77baff"];
        for(const i of [0,1,2].sort((x,y)=>mat[3*x+2]-mat[3*y+2])){
            const x=mat[3*i]*57,y=-mat[3*i+1]*57;
            if(Math.abs(x)+Math.abs(y)<12 && mat[3*i+2]<0) continue;
            a.strokeStyle=colors[i];a.lineWidth=3;a.beginPath();a.moveTo(0,0);a.lineTo(x,y);a.stroke();
            a.fillStyle=colors[i];a.beginPath();a.arc(x,y,15,0,TAU);a.fill();
            a.fillStyle=camera.bg===2?"#fff":"#0d1623";a.textAlign="center";a.textBaseline="middle";
            a.font='bold 18px "Segoe UI", sans-serif';a.fillText("XYZ"[i],x,y);
        }
        a.restore();
    }
    function draw(now){
        frame=0;
        if(!active||document.hidden)return;
        if(camera.spin){
            camera.yaw=(camera.yaw+Math.min(75,now-(last||now))*.00038)%TAU;
            request();
        }
        last=now;
        compass(render.draw(camera));
    }
    function request(){
        if(!frame)frame=requestAnimationFrame(draw);
    }
    function spin(enabled){
        camera.spin=enabled;state($("rotate"),enabled);last=0;
        if(enabled)buttons("view",null);
        request();
    }
    function reset(view){
        const angles={front:[0,0],side:[Math.PI/2,0],back:[Math.PI,0],top:[0,Math.PI/2]};
        [camera.yaw,camera.pitch]=angles[view]||[-.24,.105];
        camera.zoom=.78;camera.pan=[0,0];buttons("view",view);spin(false);
    }
    function move(){
        camera.moving=true;clearTimeout(inMotion);
        inMotion=setTimeout(()=>{camera.moving=false;request();},170);
        request();
    }
    function zoom(factor){
        camera.zoom=clamp(camera.zoom*factor,.16,10);move();
    }
    function orbit(x,y){
        spin(false);buttons("view",null);
        camera.yaw=(camera.yaw-x*.007)%TAU;
        camera.pitch=clamp(camera.pitch+y*.007,-Math.PI/2,Math.PI/2);
        move();
    }
    function pan(x,y){
        camera.pan[0]=clamp(camera.pan[0]+2*x/canvas.clientWidth,-10,10);
        camera.pan[1]=clamp(camera.pan[1]-2*y/canvas.clientHeight,-10,10);move();
    }
    function surface(id){
        camera.mode=id;buttons("mode",id);request();
    }
    function save(blob,name){
        if(!blob){note("Could not create an image.");return;}
        const a=document.createElement("a"),url=URL.createObjectURL(blob);
        a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
    }
    function data(bytes){
        if(Uint8Array.fromBase64)return Uint8Array.fromBase64(bytes).buffer;
        const out=new Uint8Array((bytes.length/4)*3-(bytes.endsWith("==")?2:bytes.endsWith("=")?1:0));
        for(let i=0,j=0;i<bytes.length;i+=32768){
            const part=atob(bytes.slice(i,i+32768));
            for(let k=0;k<part.length;k++)out[j++]=part.charCodeAt(k);
        }
        return out.buffer;
    }
    async function load(buffer,name,info={}){
        const ticket=++serial;
        let model;
        try{
            model=await parseModel(buffer);
            if(ticket!==serial)return;
            render.load(model);
            title=name.replace(/\.glb$/i,"")||"Model";
            $("asset").textContent=title;document.title=title+" · 3D Studio";
            $("shown").textContent=fmt(model.idx.length/3);
            const total=info.source?.triangles;
            $("exportCount").hidden=!total;
            $("total").textContent=fmt(total||model.idx.length/3);
            $("technique").textContent=info.technique||(model.bitmap?"Textured model":"Clay model");
            const proxy=total && model.idx.length/3<total;
            $("summary").textContent=(proxy?"Lightweight preview":"Full geometry")+" · "+fmt(model.idx.length/3)+" triangles";
            const img=model.bitmap;
            document.querySelector("[data-mode='0']").disabled=!img;
            $("mapSection").hidden=!img;
            if(imgURL)URL.revokeObjectURL(imgURL);
            imgURL=img?URL.createObjectURL(model.blob):"";
            $("paint").style.backgroundImage=img?'url("'+imgURL+'")':"none";
            $("saveMap").onclick=null;
            if(img){
                $("mapPreview").querySelector("img").src=imgURL;
                $("mapSize").textContent=fmt(img.width)+" × "+fmt(img.height);
                const map=model.blob;
                $("saveMap").onclick=()=>save(map,title+"-display-color."+(map.type==="image/png"?"png":"jpg"));
            }else $("mapPreview").querySelector("img").removeAttribute("src");
            active=true;empty.hidden=true;surface(img?0:1);reset();
        }catch(err){
            if(ticket!==serial)return;
            if(active)note(err.message);else message("Couldn’t display this model",err.message,true);
            console.error(err);
        }finally{model?.bitmap?.close();}
    }
    async function openFile(f){
        if(!f)return;
        if(!/\.glb$/i.test(f.name)||f.size>320*2**20){
            const msg="Choose a 3D Studio GLB smaller than 320 MB.";
            if(active)note(msg);else message("Open a model",msg,true);
            return;
        }
        try{await load(await f.arrayBuffer(),f.name);}
        catch(e){note("This file could not be read.");}
    }
    $("open").onclick=pick;
    file.onchange=()=>{const f=file.files[0];file.value="";openFile(f);};
    $("capture").onclick=()=>{
        if(!active)return;
        render.draw({...camera,moving:false});
        canvas.toBlob(blob=>save(blob,title+"-view.png"),"image/png");
    };
    $("panel").onclick=()=>panel($("sidebar").hidden);
    $("full").onclick=async()=>{
        try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}
        catch(e){note("Use your browser’s full screen option.");}
    };
    $("mapPreview").onclick=()=>{
        $("uvDialog").querySelector("img").src=imgURL;
        $("uvDialog").showModal();
    };
    $("about").onclick=()=>$("aboutDialog").showModal();
    $("closeAbout").onclick=()=>$("aboutDialog").close();
    $("uvDialog").onclose=()=>$("uvDialog").querySelector("img").removeAttribute("src");
    $("closeMap").onclick=()=>$("uvDialog").close();
    $("resetView").onclick=()=>reset();
    $("rotate").onclick=()=>spin(!camera.spin);
    $("floor").onclick=()=>{camera.grid=!camera.grid;state($("floor"),camera.grid);request();};
    document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>reset(b.dataset.view));
    document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>surface(+b.dataset.mode));
    document.querySelectorAll("[data-bg]").forEach(b=>b.onclick=()=>{
        camera.bg=+b.dataset.bg;buttons("bg",camera.bg);stage.classList.toggle("light",camera.bg===2);request();
    });
    document.querySelectorAll("[data-light]").forEach(b=>b.onclick=()=>{
        camera.light=+b.dataset.light;buttons("light",camera.light);$("az").disabled=camera.light===2;request();
    });
    for(const k of ["az","ex"]){
        const el=$(k);
        el.oninput=()=>{
            const t=+el.value;
            el.style.setProperty("--pos",100*(t-el.min)/(el.max-el.min)+"%");
            $(k+"Val").textContent=k==="az"?t+"°":(t/10).toFixed(1);
            camera[k]=k==="az"?t*Math.PI/180:t/10;request();
        };
        el.oninput();
    }
    const pointers=new Map();
    const distance=()=>{
        const [a,b]=pointers.values();return Math.max(1,Math.hypot(a.x-b.x,a.y-b.y));
    };
    canvas.oncontextmenu=e=>e.preventDefault();
    canvas.onpointerdown=e=>{
        if(mobile.matches)panel(false);
        canvas.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId,{x:e.clientX,y:e.clientY,pan:e.button!==0||e.shiftKey});
    };
    canvas.onpointermove=e=>{
        const a=pointers.get(e.pointerId);if(!a)return;
        const prev=pointers.size===2?distance():0;
        const x=e.clientX-a.x,y=e.clientY-a.y;a.x=e.clientX;a.y=e.clientY;
        if(prev){zoom(distance()/prev);pan(x*.5,y*.5);}
        else if(a.pan||e.shiftKey)pan(x,y);else orbit(x,y);
    };
    canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=e=>pointers.delete(e.pointerId);
    canvas.addEventListener("wheel",e=>{
        e.preventDefault();zoom(Math.exp(-clamp(e.deltaY*(e.deltaMode?16:1),-240,240)*.00165));
    },{passive:false});
    canvas.ondblclick=()=>reset();
    document.addEventListener("keydown",e=>{
        if($("aboutDialog").open||$("uvDialog").open||e.altKey||e.metaKey||e.ctrlKey||e.target.tagName==="INPUT")return;
        if(e.key===" "&&e.target.tagName==="BUTTON")return;
        const action={"f":()=>reset()," ":()=>spin(!camera.spin),"arrowleft":()=>orbit(18,0),
            "arrowright":()=>orbit(-18,0),"arrowup":()=>orbit(0,14),"arrowdown":()=>orbit(0,-14),
            "=":()=>zoom(1.14),"+":()=>zoom(1.14),"-":()=>zoom(.88),"escape":()=>panel(false)}[e.key.toLowerCase()];
        if(action){e.preventDefault();action();}
    });
    document.ondragover=e=>{e.preventDefault();$("drop").hidden=false;};
    document.ondragleave=e=>{if(!e.relatedTarget)$("drop").hidden=true;};
    document.ondrop=e=>{e.preventDefault();$("drop").hidden=true;openFile(e.dataTransfer.files[0]);};
    canvas.addEventListener("webglcontextlost",e=>{
        e.preventDefault();active=false;
        message("Graphics memory released","Reload this page to resume the viewer.");
        empty.querySelector(".loader").hidden=true;
    });
    canvas.addEventListener("webglcontextrestored",()=>location.reload());
    document.addEventListener("visibilitychange",request);
    window.addEventListener("pagehide",e=>{if(!e.persisted){if(imgURL)URL.revokeObjectURL(imgURL);render?.remove();}});
    mobile.addEventListener("change",()=>panel(!mobile.matches));
    new ResizeObserver(request).observe(canvas);
    panel(!mobile.matches);
    try{
        render=createRenderer(canvas);
        const info=JSON.parse($("metadata").textContent),payload=$("embedded").textContent;
        $("embedded").remove();
        if(payload)load(data(payload),info.name,info);
        else message("Inspect a model","Drop a 3D Studio GLB here or choose one from disk. Files stay on this computer.",true);
    }catch(e){
        message("Viewer unavailable",e.message);empty.querySelector(".loader").hidden=true;
        console.error(e);
    }
})();
