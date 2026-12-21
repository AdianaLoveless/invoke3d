// Build a UV atlas from oriented surface charts. Sharing indices within a chart
// keeps vertex duplication limited to actual seams, and preserves all faces.
struct Topology {
    const Mesh& m;
    vector<F> neighbor;
    vector<P> face_normal;
    explicit Topology(const Mesh& mesh):m(mesh),neighbor(mesh.nf,F{-1,-1,-1}),face_normal(mesh.nf) {
        vector<int> offsets(m.nv+1),corners(size_t(m.nf)*3);
        auto lo=[&](int a) {
            auto i=m.f[a/3].i;
            return min(i[a%3],i[(a+1)%3]);
        };
        auto hi=[&](int a) {
            auto i=m.f[a/3].i;
            return max(i[a%3],i[(a+1)%3]);
        };
        for (int a=0;a<3*m.nf;++a) ++offsets[lo(a)];
        std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
        for (int a=0;a<3*m.nf;++a) corners[--offsets[lo(a)]]=a;
        for (int i=0;i<m.nv;++i) {
            std::sort(corners.begin()+offsets[i],corners.begin()+offsets[i+1],
                [&](int a,int b){return hi(a)<hi(b);});
            for (int j=offsets[i],k;j<offsets[i+1];j=k) {
                k=j+1;
                while (k<offsets[i+1] && hi(corners[k])==hi(corners[j])) ++k;
                if (k-j!=2) continue;
                int a=corners[j],b=corners[j+1];
                neighbor[a/3].i[a%3]=b/3; neighbor[b/3].i[b%3]=a/3;
            }
        }
        for (int i=0;i<m.nf;++i) {
            face_normal[i]=m.cross(i).unit();
            if (face_normal[i].sq()<.5f) face_normal[i]=m.n[m.f[i].i[0]].unit();
        }
    }
};

struct Patch {
    vector<int> ids;
    P axis,u,v;
    UV lo,hi;
    float weight=1;
    int x=0,y=0,width=0,height=0;
};
struct Flat {
    vector<int> vertex;
    vector<UV> uv;
    vector<F> f;
    vector<Patch> charts;
    int resolution=0;
};
struct FlatView {
    int* vertex;
    UV* uv;
    F* f;
    int nv,nf,nc;
};

struct Unwrap {
    const Mesh& m;
    Topology adj;
    vector<int> owner;
    vector<Patch>& charts;
    vector<UV> projected;
    vector<int> seen;
    explicit Unwrap(const Mesh& src,Flat& result)
        :m(src),adj(src),owner(m.nf,-1),charts(result.charts),projected(m.nv),seen(m.nf,-1) {}

    static P horizontal(P n) {
        return (std::abs(n.y)<.925f ? P{0,1,0} : P{0,0,1}).cross(n).unit();
    }
    bool fits(const Patch& patch,P axis,float margin=.065f) const {
        for (int i:patch.ids) if (adj.face_normal[i].dot(axis)<margin) return false;
        return true;
    }
    void seed() {
        // Prefer front projection for the reference view, then relax the
        // assignment along smooth edges. Sharp turns cost less to cut.
        const P dirs[6]={{0,0,1},{0,0,-1},{-1,0,0},{1,0,0},{0,1,0},{0,-1,0}};
        vector<P> guide(m.nf);
        vector<int> label(m.nf,0);
        for (int i=0;i<m.nf;++i) {
            auto t=m.f[i].i;
            guide[i]=(adj.face_normal[i]+(m.n[t[0]]+m.n[t[1]]+m.n[t[2]])*.75f).unit();
        }
        for (int pass=0;pass<5;++pass) for (int k=0;k<m.nf;++k) {
            int i=(pass&1)?m.nf-k-1:k;
            float merit[6]={.12f,0,0,0,0,0};
            if (pass) for (int j:adj.neighbor[i].i) if (j>=0)
                merit[label[j]]+=.18f+.21f*max(0.f,adj.face_normal[i].dot(adj.face_normal[j]));
            float best=-1.e12f;
            for (int q=0;q<6;++q) {
                const float d=adj.face_normal[i].dot(dirs[q]);
                if (d<.18f) continue;
                const float score=merit[q]+.72f*guide[i].dot(dirs[q])+.28f*d;
                if (score>best) { best=score; label[i]=q; }
            }
        }
        for (int i=0;i<m.nf;++i) if (owner[i]<0) {
            int cid=int(charts.size());
            owner[i]=cid;
            charts.emplace_back();
            auto& patch=charts.back();
            patch.axis=dirs[label[i]];
            patch.ids.push_back(i);
            for (size_t a=0;a<patch.ids.size();++a) for (int j:adj.neighbor[patch.ids[a]].i)
                if (j>=0 && owner[j]<0 && label[j]==label[i]) {
                    owner[j]=cid; patch.ids.push_back(j);
                }
        }
        std::printf("TEXTURE Initial charts: %zu\n",charts.size());
        std::fflush(stdout);
    }
    bool merge_axis(const Patch& a,const Patch& b,P& axis) const {
        if (fits(a,b.axis)) { axis=b.axis; return true; }
        if (a.ids.size()+b.ids.size()>4800 || a.axis.dot(b.axis)<-.85f) return false;
        axis=(a.axis+b.axis).unit();
        // Find a common viewing direction inside both sets of face hemispheres.
        for (int k=0;k<10;++k) {
            float worst=1.f; P bad={};
            for (const Patch* p : {&a,&b}) for (int i:p->ids) {
                float dot=axis.dot(adj.face_normal[i]);
                if (dot<worst) { worst=dot; bad=adj.face_normal[i]; }
            }
            if (worst>=.10f) return true;
            axis=(axis+bad*(.16f-worst)).unit();
        }
        return false;
    }
    void combine() {
        vector<int> order(charts.size());
        std::iota(order.begin(),order.end(),0);
        for (int pass=0;pass<3;++pass) {
            std::stable_sort(order.begin(),order.end(),[&](int i,int j){return charts[i].ids.size()<charts[j].ids.size();});
            int merged=0;
            for (int i:order) {
                auto& a=charts[i];
                if (a.ids.empty() || a.ids.size()>3200) continue;
                std::map<int,int> across;
                for (int fi:a.ids) for (int j:adj.neighbor[fi].i)
                    if (j>=0 && owner[j]!=i && charts[owner[j]].ids.size()>=a.ids.size()) ++across[owner[j]];
                vector<std::pair<int,int>> options;
                for (auto [id,count]:across)
                    if (count>1 || a.ids.size()<40) options.emplace_back(-count,id);
                std::sort(options.begin(),options.end());
                for (auto [cost,id]:options) {
                    (void)cost;
                    auto& b=charts[id];
                    P axis;
                    if (!merge_axis(a,b,axis)) continue;
                    b.axis=axis;
                    for (int fi:a.ids) owner[fi]=id;
                    b.ids.insert(b.ids.end(),a.ids.begin(),a.ids.end());
                    a.ids.clear(); ++merged; break;
                }
            }
            if (!merged) break;
        }
        std::printf("TEXTURE Connected charts: %zu\n",size_t(std::count_if(charts.begin(),charts.end(),[](auto& c){return !c.ids.empty();})));
        std::fflush(stdout);
    }
    // Strict separating-axis test. Edges and vertices shared by adjacent
    // triangles are allowed, projected interiors are never meant to overlap.
    bool overlaps(int i,int j) const {
        auto apart=[&](const int* a,const int* b) {
            for (int k=0;k<3;++k) {
                UV p=projected[a[k]],q=projected[a[(k+1)%3]];
                const double x=double(q.x)-p.x, y=double(q.y)-p.y;
                bool any=false;
                for (int s=0;s<3;++s) {
                    const UV r=projected[b[s]];
                    if (x*(double(r.y)-p.y)-y*(double(r.x)-p.x)>1.e-17) { any=true; break; }
                }
                if (!any) return true;
            }
            return false;
        };
        const auto a=m.f[i].i,b=m.f[j].i;
        return !apart(a,b) && !apart(b,a);
    }
    std::pair<int,int> collision(Patch& chart) {
        P mean={};
        for (int i:chart.ids) mean+=m.cross(i);
        mean=mean.unit();
        for (float weight:{1.f,.6f,.28f}) {
            P dir=(mean*weight+chart.axis*(1.f-weight)).unit();
            if (fits(chart,dir,.13f)) { chart.axis=dir; break; }
        }
        P u=horizontal(chart.axis),v=chart.axis.cross(u);
        chart.u=u; chart.v=v;
        UV lo={1.e30f,1.e30f},hi={-1.e30f,-1.e30f};
        for (int i:chart.ids) for (int a:m.f[i].i) {
            UV p={m.v[a].dot(u),m.v[a].dot(v)};
            projected[a]=p;
            lo={min(lo.x,p.x),min(lo.y,p.y)}; hi={max(hi.x,p.x),max(hi.y,p.y)};
        }
        if (chart.ids.size()<3) return {-1,-1};
        UV extent=hi-lo;
        float cells=std::sqrt(float(chart.ids.size())/max(1.e-20f,extent.x*extent.y*3.f));
        int nx=clamp(int(min(2048.f,extent.x*cells)),1,2048), ny=clamp(int(min(2048.f,extent.y*cells)),1,2048);
        UV scale={nx/max(extent.x,1.e-12f),ny/max(extent.y,1.e-12f)};
        vector<vector<int>> bins(nx*ny);
        for (int i:chart.ids) seen[i]=-1;
        for (int i:chart.ids) {
            int x0=nx,y0=ny,x1=0,y1=0;
            for (int a:m.f[i].i) {
                UV q=projected[a]-lo;
                int x=clamp(int(q.x*scale.x),0,nx-1),y=clamp(int(q.y*scale.y),0,ny-1);
                x0=min(x0,x); x1=max(x1,x); y0=min(y0,y); y1=max(y1,y);
            }
            auto neigh=adj.neighbor[i];
            for (int y=y0;y<=y1;++y) for (int x=x0;x<=x1;++x) {
                auto& bin=bins[y*nx+x];
                for (int j:bin) {
                    if (seen[j]==i || j==neigh.i[0] || j==neigh.i[1] || j==neigh.i[2]) continue;
                    seen[j]=i;
                    if (overlaps(i,j)) return {i,j};
                }
                bin.push_back(i);
            }
        }
        return {-1,-1};
    }
    void separate() {
        // Dual flood from the two competing triangles partitions the connected
        // region into two smaller connected charts. Recheck both children.
        vector<int> queue;
        for (int i=0;i<int(charts.size());++i) {
            if (charts[i].ids.empty()) continue;
            for (;;) {
                auto [first,second]=collision(charts[i]);
                if (first<0) break;
                int j=int(charts.size());
                charts.emplace_back();
                auto& a=charts[i]; auto& b=charts[j];
                b.axis=a.axis;
                for (int fi:a.ids) owner[fi]=-1;
                a.ids.clear();
                queue.clear();
                queue.push_back(first); queue.push_back(second);
                owner[first]=i; owner[second]=j;
                for (size_t k=0;k<queue.size();++k) {
                    int fi=queue[k],id=owner[fi];
                    charts[id].ids.push_back(fi);
                    for (int neighbor:adj.neighbor[fi].i) if (neighbor>=0 && owner[neighbor]<0) {
                        owner[neighbor]=id; queue.push_back(neighbor);
                    }
                }
            }
        }
        charts.erase(std::remove_if(charts.begin(),charts.end(),[](const Patch& p){return p.ids.empty();}),charts.end());
        std::printf("TEXTURE Validated charts: %zu\n",charts.size());
        std::fflush(stdout);
    }
    void frame(Patch& c) {
        float surface=0.f,projected_area=0.f;
        for (int i:c.ids) {
            auto e=m.cross(i);
            surface+=e.size(); projected_area+=std::abs(e.dot(c.axis));
        }
        c.weight=std::sqrt(clamp(surface/max(1.e-16f,projected_area),1.f,2.6f))*(1.f+.34f*max(0.f,c.axis.z));
        const auto u=c.u,v=c.v;
        float cost=1.e30f;
        int rotations=c.ids.size()>2?12:4;
        for (int k=0;k<rotations;++k) {
            float angle=k*1.5707963268f/rotations,cs=std::cos(angle),sn=std::sin(angle);
            P a=u*cs+v*sn,b=v*cs-u*sn;
            UV lo={1.e30f,1.e30f},hi={-1.e30f,-1.e30f};
            for (int fi:c.ids) for (int j:m.f[fi].i) {
                UV q={a.dot(m.v[j]),b.dot(m.v[j])};
                lo={min(q.x,lo.x),min(q.y,lo.y)}; hi={max(q.x,hi.x),max(q.y,hi.y)};
            }
            UV size=hi-lo;
            float candidate=size.x*size.y+.005f*size.sq();
            if (candidate>=cost) continue;
            cost=candidate;
            if (size.y>size.x) {
                c.u=b; c.v=a*(-1.f); c.lo={lo.y,-hi.x}; c.hi={hi.y,-lo.x};
            } else { c.u=a; c.v=b; c.lo=lo; c.hi=hi; }
        }
    }
    float pack(int side,int& pad) {
        double footprint=0.;
        for (Patch& c:charts) {
            frame(c);
            auto ext=(c.hi-c.lo)*c.weight;
            footprint+=ext.x*ext.y;
        }
        if (!(footprint>0)) throw std::runtime_error("No usable UV projection.");
        std::stable_sort(charts.begin(),charts.end(),[](const Patch& a,const Patch& b) {
            return (a.hi.y-a.lo.y)*a.weight>(b.hi.y-b.lo.y)*b.weight;
        });
        auto trial=[&](float scale) {
            std::multimap<int,int> shelves;
            int y=0;
            for (Patch& c:charts) {
                auto size=(c.hi-c.lo)*(scale*c.weight);
                int w=max(2,int(std::ceil(size.x))+1)+pad*2,h=max(2,int(std::ceil(size.y))+1)+pad*2;
                if (w>side) return false;
                c.width=w; c.height=h;
                auto slot=shelves.lower_bound(w);
                if (slot==shelves.end()) {
                    if (y+h>side) return false;
                    c.x=0; c.y=y; y+=h;
                } else {
                    c.x=side-slot->first; c.y=slot->second;
                    shelves.erase(slot);
                }
                if (int left=side-c.x-w; left>=2+pad*2) shelves.emplace(left,c.y);
            }
            return true;
        };
        float limit=float(side/std::sqrt(footprint)),best=0.f;
        for (pad=side>=4096?5:side>=2048?3:2;pad>=0;--pad) {
            float a=0,b=limit;
            for (int i=0;i<16;++i) {
                float mid=(a+b)*.5f;
                if (trial(mid)) a=mid; else b=mid;
            }
            if (a>0.f && (a>=.48f*limit || pad==1)) {best=a;break;}
        }
        if (pad<1 || best<=0.f || !trial(best))
            throw std::runtime_error("Too many disconnected UV patches for this texture size. Choose a larger atlas.");
        std::printf("TEXTURE Atlas: %dx%d, %dpx border, %.1f texels per model unit\n",side,side,pad,best);
        std::fflush(stdout);
        return best;
    }
    // A few raw triangles are thinner than the float spacing of their packed
    // UVs. Restore the clockwise orientation with a subpixel displacement,
    // sharing each correction with adjacent triangles through the UV index.
    static void stabilize(Flat& flat,const Patch& chart) {
        const float epsilon=2.f*std::numeric_limits<float>::epsilon();
        for (int pass=0;pass<12;++pass) {
            int bad=0;
            for (int id:chart.ids) {
                const int* t=flat.f[id].i;
                UV& a=flat.uv[t[0]]; UV& b=flat.uv[t[1]]; UV& c=flat.uv[t[2]];
                const UV ab=b-a,ac=c-a;
                // Also protect an importer's conversion to bottom-origin UVs.
                const float va=1.f-a.y,vb=1.f-b.y,vc=1.f-c.y;
                const float area=max(ab.cross(ac),ab.x*(va-vc)-ac.x*(va-vb));
                if (area<0.f) continue;
                ++bad;
                float energy=(a-b).sq()+(b-c).sq()+(c-a).sq();
                if (energy<epsilon*epsilon) {
                    b={a.x+epsilon,a.y}; c={a.x,a.y-epsilon};
                    continue;
                }
                const float length=std::sqrt(energy);
                const float shift=min(4.f*epsilon,epsilon+area/length)/length;
                auto push=[shift](UV d){return UV{-d.y*shift,d.x*shift};};
                UV da=push(b-c),db=push(c-a),dc=push(a-b);
                a=a+da; b=b+db; c=c+dc;
            }
            if (!bad) break;
        }
    }
    void run(Flat& flat,int side) {
        seed(); combine(); separate();
        int pad=0;
        float scale=pack(side,pad);
        flat.resolution=side;
        flat.f.resize(m.nf);
        flat.vertex.reserve(m.nv*5/4);
        flat.uv.reserve(m.nv*5/4);
        vector<int> mapping(m.nv,-1);
        for (auto& c:charts) {
            for (int i:c.ids) {
                for (int k=0;k<3;++k) {
                    int a=m.f[i].i[k];
                    int& index=mapping[a];
                    if (index<0) {
                        index=int(flat.vertex.size());
                        flat.vertex.push_back(a);
                        UV p={m.v[a].dot(c.u),m.v[a].dot(c.v)};
                        p=(p-c.lo)*(scale*c.weight);
                        flat.uv.push_back({(c.x+pad+.5f+p.x)/side,(c.y+c.height-pad-.5f-p.y)/side});
                    }
                    flat.f[i].i[k]=index;
                }
            }
            stabilize(flat,c);
            for (int i:c.ids) for (int a:m.f[i].i) mapping[a]=-1;
        }
    }
};

TEX_API Flat* tx_layout(Mesh m,int side,FlatView* result) {
    try {
        m.check();
        if (side<256 || side>8192 || !result) throw std::runtime_error("Invalid atlas dimensions.");
        auto obj=std::make_unique<Flat>();
        Unwrap(m,*obj).run(*obj,side);
        *result=FlatView{obj->vertex.data(),obj->uv.data(),obj->f.data(),int(obj->vertex.size()),
                         int(obj->f.size()),int(obj->charts.size())};
        return obj.release();
    } catch (const std::exception& e) { fail(e.what()); return nullptr; }
}
TEX_API void tx_free(Flat* obj) { delete obj; }

// Evaluate UV samples from the surface, including a nearest-edge fringe.
// The two local passes then extend each island's own texels through its
// reserved gutters, so bilinear filtering cannot pick up a neighboring patch.
TEX_API int tx_bake(Flat* flat,const P* colors,const P* photo_uv,const RGB* image,int iw,int ih,RGB* dst) {
    try {
        if (!flat || !colors || !dst || (photo_uv && (!image || iw<1 || ih<1)))
            throw std::runtime_error("Invalid atlas paint buffer.");
        const int side=flat->resolution;
        Photo source{image,iw,ih};
        std::fill(dst,dst+size_t(side)*side,RGB{49,50,52});
        vector<float> dist(size_t(side)*side,1.e10f);
        for (const Patch& c:flat->charts) {
            const int xend=c.x+c.width,yend=c.y+c.height;
            for (int fi:c.ids) {
                const auto* tri=flat->f[fi].i;
                UV p[3];
                int id[3];
                for (int i=0;i<3;++i) {
                    p[i]=flat->uv[tri[i]]*float(side)-UV{.5f,.5f};
                    id[i]=flat->vertex[tri[i]];
                }
                const UV u=p[1]-p[0],v=p[2]-p[0];
                float det=u.cross(v),inv=std::abs(det)>1.e-14f ? 1.f/det : 0;
                const int x0=max(c.x,int(std::floor(min(p[0].x,min(p[1].x,p[2].x))))-1),
                          x1=min(xend-1,int(std::ceil(max(p[0].x,max(p[1].x,p[2].x))))+1);
                const int y0=max(c.y,int(std::floor(min(p[0].y,min(p[1].y,p[2].y))))-1),
                          y1=min(yend-1,int(std::ceil(max(p[0].y,max(p[1].y,p[2].y))))+1);
                for (int y=y0;y<=y1;++y) for (int x=x0;x<=x1;++x) {
                    int k=y*side+x;
                    if (dist[k]==0) continue;
                    UV at={float(x),float(y)},q=at-p[0];
                    float s=q.cross(v)*inv,t=u.cross(q)*inv,r=1.f-s-t;
                    if (inv==0 || min(r,min(s,t))<0.f) {
                        float best=dist[k]; int pick=-1; float a=0;
                        for (int j=0;j<3;++j) {
                            UV e=p[(j+1)%3]-p[j],d=at-p[j];
                            float f=clamp(d.dot(e)/max(1.e-20f,e.sq()),0.f,1.f);
                            float delta=(d-e*f).sq();
                            if (delta<best) {best=delta; pick=j; a=f;}
                        }
                        if (pick<0) continue;
                        dist[k]=best;
                        if (pick==0) { r=1.f-a; s=a; t=0; }
                        if (pick==1) { r=0; s=1.f-a; t=a; }
                        if (pick==2) { r=a; s=0; t=1.f-a; }
                    } else dist[k]=0.f;
                    P color=colors[id[0]]*r+colors[id[1]]*s+colors[id[2]]*t;
                    if (photo_uv) {
                        P a=photo_uv[id[0]],b=photo_uv[id[1]],d=photo_uv[id[2]];
                        float mix=min(a.z,min(b.z,d.z));
                        if (mix>0.f) {
                            P coord=a*r+b*s+d*t;
                            color=color*(1.f-mix)+source.bilinear(coord.x,coord.y)*mix;
                        }
                    }
                    dst[k]=RGB::color(color);
                }
            }
            auto relax=[&](int i,int j,float step) {
                float next=dist[j]+step;
                if (next<dist[i]) {dist[i]=next; dst[i]=dst[j];}
            };
            for (int y=c.y;y<yend;++y) for (int x=c.x;x<xend;++x) {
                int k=y*side+x;
                if (dist[k]<1.f) continue;
                if (x>c.x) relax(k,k-1,1.f);
                if (y>c.y) {
                    relax(k,k-side,1.f);
                    if (x>c.x) relax(k,k-side-1,1.414f);
                    if (x+1<xend) relax(k,k-side+1,1.414f);
                }
            }
            for (int y=yend-1;y>=c.y;--y) for (int x=xend-1;x>=c.x;--x) {
                int k=y*side+x;
                if (dist[k]<1.f) continue;
                if (x+1<xend) relax(k,k+1,1.f);
                if (y+1<yend) {
                    relax(k,k+side,1.f);
                    if (x>c.x) relax(k,k+side-1,1.414f);
                    if (x+1<xend) relax(k,k+side+1,1.414f);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) { fail(e.what()); return 1; }
}
