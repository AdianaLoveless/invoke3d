// Orthographic, double-sided clay preview with a floating-point z-buffer,
// interpolated normals, two studio lights and depth-based ambient occlusion.
namespace studio {
struct Frame {
    Point right,up,eye;
    Frame(float yaw,float pitch) {
        float cy=std::cos(yaw),sy=std::sin(yaw),cp=std::cos(pitch),sp=std::sin(pitch);
        eye={sy*cp,sp,cy*cp}; right={cy,0,-sy}; up=eye.cross(right);
    }
    Point apply(Point p) const { return {right.dot(p),up.dot(p),eye.dot(p)}; }
};
struct Pixel { float z; Point normal; };
struct Camera {
    const Mesh& m;
    int w,h;
    vector<Pixel> buffer;
    float width,height,foot;
    Camera(const Mesh& mesh,int width_px,int height_px):
        m(mesh),w(width_px),h(height_px),buffer(size_t(w)*h,Pixel{-1.e20f,{}}) {}

    void draw(const Frame& frame) {
        vector<Point> p(m.v.size()),n(m.v.size());
        Point lo=frame.apply(m.v[0]),hi=lo;
        for (size_t i=0;i<m.v.size();++i) {
            p[i]=frame.apply(m.v[i]); n[i]=frame.apply(m.n[i]);
            lo=low(lo,p[i]); hi=high(hi,p[i]);
        }
        Point center=(lo+hi)*.5f,extent=hi-lo;
        float scale=min(.892f*w/max(1.e-12f,extent.x),.849f*h/max(1.e-12f,extent.y));
        width=extent.x*scale; height=extent.y*scale;
        foot=.49f*h+height*.5f;
        for (Point& pt : p) {
            pt=(pt-center)*scale;
            pt.x+=w*.5f; pt.y=h*.49f-pt.y;
        }
        for (Face t : m.f) {
            const Point a=p[t.i[0]],b=p[t.i[1]],c=p[t.i[2]],u=b-a,v=c-a;
            const float den=u.x*v.y-v.x*u.y;
            if (std::abs(den)<1.e-9f) continue;
            const int x0=max(0,int(std::ceil(min(a.x,min(b.x,c.x))))),
                      x1=min(w-1,int(std::floor(max(a.x,max(b.x,c.x)))));
            const int y0=max(0,int(std::ceil(min(a.y,min(b.y,c.y))))),
                      y1=min(h-1,int(std::floor(max(a.y,max(b.y,c.y)))));
            if (x0>x1 || y0>y1) continue;
            const float inv=1.f/den;
            const Point nn=n[t.i[0]],nu=n[t.i[1]]-nn,nv=n[t.i[2]]-nn;
            for (int y=y0;y<=y1;++y) for (int x=x0;x<=x1;++x) {
                const float dx=x-a.x,dy=y-a.y;
                const float s=(dx*v.y-dy*v.x)*inv, q=(dy*u.x-dx*u.y)*inv;
                if (s<-.00001f || q<-.00001f || s+q>1.00001f) continue;
                float z=a.z+s*u.z+q*v.z;
                Pixel& px=buffer[size_t(y)*w+x];
                if (z>px.z) px={z,nn+nu*s+nv*q};
            }
        }
    }
    float occlusion(int x,int y,float z,Point n) const {
        constexpr int dirs[][2]={{1,0},{0,1},{-1,0},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
        float total=0.f;
        float max_distance=.089f*max(width,height);
        const int step=max(1,int(max(width,height)/1060.f+.5f));
        for (auto& dir : dirs) {
            float horizon=0.f;
            for (int r=step;r<max_distance;r*=2) {
                int px=x+r*dir[0],py=y+r*dir[1];
                if (px<0 || py<0 || px>=w || py>=h) break;
                float dz=buffer[size_t(py)*w+px].z-z;
                if (std::abs(dz)>max_distance) continue;
                Point d={float(px-x),float(y-py),dz};
                float length=d.size();
                float tilt=(d.dot(n)-.14f)/length;
                horizon=max(horizon,(tilt-.037f)*max(0.f,1.f-length/max_distance));
            }
            total+=horizon;
        }
        return max(.22f,1.f-total*.212f);
    }
    Point light(Point n,float ao) const {
        constexpr Point key={-.47f,.73f,.496f}, fill={.723f,.104f,.678f};
        constexpr Point kicker={.66f,.49f,-.566f}, halfkey={-.272f,.422f,.865f};
        const float k=std::clamp((n.dot(key)+.14f)/1.14f,0.f,1.f);
        const float f=max(0.f,n.dot(fill));
        const float edge=max(0.f,n.dot(kicker));
        float shine=max(0.f,n.dot(halfkey));
        shine*=shine; shine*=shine; shine*=shine; shine*=shine; shine*=shine;
        float rim=1.f-max(0.f,n.z);
        rim=rim*rim*rim;
        Point ambient=Point{61,67,75}+Point{16,17,18}*n.y;
        Point diffuse=Point{151,142,126}*k+Point{41,46,53}*f;
        Point back=Point{94,107,127}*(edge*edge)+Point{25,27,32}*rim;
        return (ambient+diffuse+back+Point{37,34,29}*shine)*ao;
    }
    void shade(uint8_t* out) const {
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            const Pixel px=buffer[size_t(y)*w+x];
            Point rgb;
            if (px.z<-1.e19f) {
                const float dx=(x-w*.5f)/w,dy=(y-h*.47f)/h;
                float glow=max(0.f,1.f-2.25f*(dx*dx+dy*dy));
                float sx=(x-w*.5f)/max(width*.31f,h*.065f),
                      sy=(y-foot)/max(height*.027f,h*.01f);
                float shadow=std::exp(-sx*sx-sy*sy);
                rgb=(Point{18,23,30}+Point{18,20,23}*glow)*(1.f-.53f*shadow);
            } else {
                Point n=px.normal.unit();
                if (n.z<0) n=n*(-1.f);
                rgb=light(n,occlusion(x,y,px.z,n));
            }
            *out++=uint8_t(std::clamp(rgb.x+.5f,0.f,255.f));
            *out++=uint8_t(std::clamp(rgb.y+.5f,0.f,255.f));
            *out++=uint8_t(std::clamp(rgb.z+.5f,0.f,255.f));
        }
    }
};
} // namespace studio

void render(const Mesh& m,float yaw,float pitch,int w,int h,uint8_t* out) {
    studio::Camera camera(m,w,h);
    camera.draw(studio::Frame(yaw,pitch));
    camera.shade(out);
}
