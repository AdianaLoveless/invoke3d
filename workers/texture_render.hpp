// Shared orthographic CPU rasterizer for visibility and albedo previews.
struct Surface {
    P n;
    float z;
};
constexpr float empty_depth=-1.e18f;
template<bool with_uv>
void draw(const Mesh& m,const P* p,const P* normals,const UV* uv,
          int w,int h,Surface* pixels,UV* coords) {
    std::fill(pixels,pixels+size_t(w)*h,Surface{{},empty_depth});
    for (int fi=0;fi<m.nf;++fi) {
        const auto* i=m.f[fi].i;
        const P a=p[i[0]],b=p[i[1]],c=p[i[2]],u=b-a,v=c-a;
        float det=u.x*v.y-u.y*v.x;
        if (std::abs(det)<1.e-11f) continue;
        const int x0=max(0,int(std::ceil(min(a.x,min(b.x,c.x))))),x1=min(w-1,int(std::floor(max(a.x,max(b.x,c.x)))));
        const int y0=max(0,int(std::ceil(min(a.y,min(b.y,c.y))))),y1=min(h-1,int(std::floor(max(a.y,max(b.y,c.y)))));
        if (x1<x0 || y1<y0) continue;
        const float inv=1.f/det;
        for (int y=y0;y<=y1;++y) for (int x=x0;x<=x1;++x) {
            const float dx=x-a.x,dy=y-a.y;
            const float s=(dx*v.y-dy*v.x)*inv,t=(u.x*dy-u.y*dx)*inv,r=1.f-s-t;
            if (s<-.0001f || t<-.0001f || r<-.0001f) continue;
            const float z=a.z+u.z*s+v.z*t;
            size_t k=size_t(y)*w+x;
            if (z<=pixels[k].z) continue;
            pixels[k]={normals[i[0]]*r+normals[i[1]]*s+normals[i[2]]*t,z};
            if constexpr (with_uv) coords[k]=uv[i[0]]*r+uv[i[1]]*s+uv[i[2]]*t;
        }
    }
}
TEX_API int tx_raster(Mesh m,const P* p,const P* n,Surface* pixels,int w,int h) {
    try {
        m.check();
        if (!p || !n || !pixels || w<1 || w>8192 || h<1 || h>8192)
            throw std::runtime_error("Invalid CPU projection buffer.");
        draw<false>(m,p,n,nullptr,w,h,pixels,nullptr);
        return 0;
    } catch (const std::exception& e) { fail(e.what()); return 1; }
}

struct Photo {
    const RGB* data;
    int w,h;
    P bilinear(float x,float y) const {
        x=clamp(x,0.f,float(w-1)); y=clamp(y,0.f,float(h-1));
        int i=int(x),j=int(y); float a=x-i,b=y-j;
        const RGB* upper=data+size_t(j)*w;
        const RGB* lower=data+size_t(min(h-1,j+1))*w;
        int k=min(i+1,w-1);
        return (upper[i].as_float()*(1-a)+upper[k].as_float()*a)*(1-b)
             + (lower[i].as_float()*(1-a)+lower[k].as_float()*a)*b;
    }
};
TEX_API int tx_render(Mesh m,const UV* uv,const RGB* image,int iw,int ih,float yaw,float pitch,
                      RGB* dst,int w,int h) {
    try {
        m.check();
        if (!uv || !image || !dst || iw<1 || ih<1 || w<64 || h<64 || w>4096 || h>4096)
            throw std::runtime_error("Invalid textured preview arguments.");
        Photo img{image,iw,ih};
        const P right={std::cos(yaw),0,-std::sin(yaw)};
        const P eye={std::sin(yaw)*std::cos(pitch),std::sin(pitch),std::cos(yaw)*std::cos(pitch)};
        const P up=eye.cross(right);
        auto transform=[&](P x){return P{x.dot(right),x.dot(up),x.dot(eye)};};
        vector<P> p(m.nv),n(m.nv);
        P lo=transform(m.v[0]),hi=lo;
        for (int i=0;i<m.nv;++i) {
            p[i]=transform(m.v[i]); n[i]=transform(m.n[i]);
            lo=low(lo,p[i]); hi=high(hi,p[i]);
        }
        const P mid=(lo+hi)*.5f,ext=hi-lo;
        const float scale=min(.892f*w/max(1.e-10f,ext.x),.849f*h/max(1.e-10f,ext.y));
        const float width=ext.x*scale,height=ext.y*scale,foot=.49f*h+height*.5f;
        for (auto& v:p) { v=(v-mid)*scale; v.x+=w*.5f; v.y=h*.49f-v.y; }
        vector<Surface> surf(size_t(w)*h);
        vector<UV> coords(size_t(w)*h);
        draw<true>(m,p.data(),n.data(),uv,w,h,surf.data(),coords.data());
        const float range=.09f*max(width,height);
        const int step=max(1,int(max(width,height)/1100.f+.5f));
        constexpr int angles[][2]={{1,0},{0,1},{-1,0},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            int k=y*w+x;
            const Surface s=surf[k];
            P rgb;
            if (s.z<-.99e18f) {
                const float dx=(x-w*.5f)/w,dy=(y-h*.47f)/h;
                float glow=max(0.f,1.f-2.25f*(dx*dx+dy*dy));
                float sx=(x-w*.5f)/max(width*.31f,h*.065f),sy=(y-foot)/max(height*.027f,h*.01f);
                rgb=(P{18,23,30}+P{18,20,23}*glow)*(1.f-.53f*std::exp(-sx*sx-sy*sy));
            } else {
                P nn=s.n.unit();
                if (nn.z<0) nn=nn*(-1.f);
                float shade=0;
                for (const auto& vdir:angles) {
                    float occ=0;
                    for (int r=step;r<range;r*=2) {
                        int i=x+r*vdir[0],j=y+r*vdir[1];
                        if (i<0 || j<0 || i>=w || j>=h) break;
                        float dz=surf[size_t(j)*w+i].z-s.z;
                        if (std::abs(dz)>range) continue;
                        P delta={float(i-x),float(y-j),dz};
                        float len=delta.size(),angle=(delta.dot(nn)-.15f)/len;
                        occ=max(occ,(angle-.03f)*max(0.f,1.f-len/range));
                    }
                    shade+=occ;
                }
                auto coord=coords[k];
                P paint=img.bilinear(coord.x*iw-.5f,coord.y*ih-.5f);
                const float key=max(0.f,nn.dot({-.47f,.73f,.496f}));
                const float fill=max(0.f,nn.dot({.723f,.104f,.678f}));
                const float edge=max(0.f,nn.dot({.66f,.49f,-.566f}));
                float spec=max(0.f,nn.dot({-.272f,.422f,.865f}));
                spec*=spec; spec*=spec; spec*=spec; spec*=spec; spec*=spec;
                float rim=1.f-nn.z;
                rim=rim*rim*rim;
                P light=P{.585f,.608f,.643f}+P{.506f,.465f,.420f}*key+P{.16f,.18f,.22f}*fill;
                P highlights=P{25,24,22}*spec+P{63,74,96}*(edge*edge)+P{20,25,32}*rim;
                rgb=(paint*light+highlights)*max(.32f,1.f-.158f*shade);
                auto roll=[](float f){return f<223.f?f:223.f+32.f*(1.f-std::exp((223.f-f)/32.f));};
                rgb={roll(rgb.x),roll(rgb.y),roll(rgb.z)};
            }
            dst[k]=RGB::color(rgb);
        }
        return 0;
    } catch (const std::exception& e) { fail(e.what()); return 1; }
}
