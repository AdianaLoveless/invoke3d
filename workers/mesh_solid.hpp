// Sparse solid reconstruction. Rasterize only the narrow band around triangles,
// classify the exterior via connected runs of free voxels and extract surface nets.
// Storage scales with the surface area, plus a few xy slices, not a dense 3D field.
namespace solid {
constexpr float radius=0.94f, band=1.94f;
struct Sample { uint16_t x, distance; };
struct Span { uint16_t a,b; Index parent; };
struct Row { Index start, first; };
#include "mesh_seal.hpp"

struct Tri {
    Point a,b,c,ab,ac,bc,n;
    Tri(Point p,Point q,Point r):a(p),b(q),c(r),ab(q-p),ac(r-p),bc(r-q),n(ab.cross(ac).unit()) {}
    // Closest point determined from the seven Voronoi regions of a triangle.
    float distance2(Point p) const {
        Point ap=p-a;
        float d1=ab.dot(ap), d2=ac.dot(ap);
        if (d1<=0 && d2<=0) return ap.sq();
        Point bp=p-b;
        float d3=ab.dot(bp), d4=ac.dot(bp);
        if (d3>=0 && d4<=d3) return bp.sq();
        float vc=d1*d4-d3*d2;
        if (vc<=0 && d1>=0 && d3<=0 && d1!=d3) return (ap-ab*(d1/(d1-d3))).sq();
        Point cp=p-c;
        float d5=ab.dot(cp), d6=ac.dot(cp);
        if (d6>=0 && d5<=d6) return cp.sq();
        float vb=d5*d2-d1*d6;
        if (vb<=0 && d2>=0 && d6<=0 && d2!=d6) return (ap-ac*(d2/(d2-d6))).sq();
        float va=d3*d6-d5*d4;
        float u=d4-d3, v=d5-d6;
        if (va<=0 && u>=0 && v>=0 && u+v!=0) return (bp-bc*(u/(u+v))).sq();
        float d=n.dot(ap);
        return d*d;
    }
};
struct Grid {
    int w,h,d;
    Point origin;
    float pitch;
    vector<Sample> samples;
    vector<Span> runs;
    vector<Row> rows;

    Grid(const Bounds& b, int resolution) {
        float s=b.size();
        if (s<1.e-8f) throw std::runtime_error("Mesh is too small to resurface.");
        // Direct3D and VecShape return approximately unit-sized meshes. Retain
        // their native voxel spacing when a model does not fill the unit cube.
        if (s>0.50f && s<1.f) s=1.f;
        pitch=s/(resolution-1);
        origin=b.lo-Point{4,4,4}*pitch;
        const Point extent=(b.hi-b.lo)*(1.f/pitch);
        w=int(std::ceil(extent.x))+9;
        h=int(std::ceil(extent.y))+9;
        d=int(std::ceil(extent.z))+9;
        rows.reserve(h*d+1);
        runs.reserve(size_t(h)*d*3);
    }
    Index find(Index i) {
        while (runs[i].parent!=i) {
            runs[i].parent=runs[runs[i].parent].parent;
            i=runs[i].parent;
        }
        return i;
    }
    void connect_range(Index current,Index row) {
        Index a=rows[current].first,b=rows[row].first;
        const Index ea=Index(runs.size()), eb=rows[row+1].first;
        while (a<ea && b<eb) {
            if (runs[a].a<=runs[b].b && runs[b].a<=runs[a].b) {
                Index ar=find(a),br=find(b);
                if (ar!=br) runs[max(ar,br)].parent=min(ar,br);
            }
            if (runs[a].b<runs[b].b) ++a; else ++b;
        }
    }
    void add_span(int a,int b) {
        if (b>=a) runs.push_back({uint16_t(a),uint16_t(b),Index(runs.size())});
    }
    static bool solid(Sample s) { return s.distance<9400; }

    void voxelize(Mesh& src) {
        for (Point& p : src.v) p=(p-origin)*(1.f/pitch);
        vector<vector<Index>> by_z(d);
        for (Index i=0;i<Index(src.f.size());++i) {
            const Face t=src.f[i];
            const float a=src.v[t.i[0]].z,b=src.v[t.i[1]].z,c=src.v[t.i[2]].z;
            const int z0=int(std::ceil(min(a,min(b,c))-band));
            const int z1=int(std::floor(max(a,max(b,c))+band));
            for (int z=z0;z<=z1;++z) by_z[z].push_back(i);
        }
        vector<float> field(w*h,band*band);
        vector<vector<int>> entries(h);
        samples.reserve(min(size_t(16000000),size_t(w)*h*6));
        for (int z=0;z<d;++z) {
            for (Index i : by_z[z]) {
                const Face t=src.f[i];
                const Tri tri(src.v[t.i[0]],src.v[t.i[1]],src.v[t.i[2]]);
                const Point lo=low(tri.a,low(tri.b,tri.c)), hi=high(tri.a,high(tri.b,tri.c));
                const int xl=int(std::ceil(lo.x-band)), xr=int(std::floor(hi.x+band));
                const int yl=int(std::ceil(lo.y-band)), yr=int(std::floor(hi.y+band));
                for (int y=yl;y<=yr;++y) {
                    const float offset=(y-tri.a.y)*tri.n.y+(z-tri.a.z)*tri.n.z;
                    if (std::abs(offset)>band+max(hi.x-lo.x+band,band)*std::abs(tri.n.x)) continue;
                    int x0=xl,x1=xr;
                    if (xr-xl>16 && std::abs(tri.n.x)>1.e-3f) {
                        const float mid=tri.a.x-offset/tri.n.x, span=band/std::abs(tri.n.x)+0.01f;
                        x0=max(x0,int(std::ceil(mid-span))); x1=min(x1,int(std::floor(mid+span)));
                    }
                    for (int x=x0;x<=x1;++x) {
                        float& best=field[y*w+x];
                        float plane_dist=offset+(x-tri.a.x)*tri.n.x;
                        if (plane_dist*plane_dist>=best) continue;
                        float q=tri.distance2({float(x),float(y),float(z)});
                        if (q>=best || !std::isfinite(q)) continue;
                        if (best==band*band) entries[y].push_back(x);
                        best=q;
                    }
                }
            }
            for (int y=0;y<h;++y) {
                const Index row=Index(rows.size());
                if (samples.size()>250000000 || runs.size()>100000000)
                    throw std::runtime_error("Surface exceeds the CPU cleanup budget. Use a lower resolution or disable cleanup.");
                rows.push_back({Index(samples.size()),Index(runs.size())});
                auto& xs=entries[y];
                std::sort(xs.begin(),xs.end());
                int start=0;
                for (int x : xs) {
                    float& q=field[y*w+x];
                    const auto quant=uint16_t(std::sqrt(q)*10000+0.5f);
                    const Sample s={uint16_t(x),quant};
                    samples.push_back(s);
                    q=band*band;
                    if (!solid(s)) continue;
                    add_span(start,x-1); start=x+1;
                }
                xs.clear();
                add_span(start,w-1);
                if (y) connect_range(row,row-1);
                if (z) connect_range(row,row-h);
            }
            if ((z+1)%256==0) {
                std::printf("MESH Classifying solid: %d / %d slices\n",z+1,d);
                std::fflush(stdout);
            }
        }
        rows.push_back({Index(samples.size()),Index(runs.size())});
        for (Index i=0;i<Index(runs.size());++i) runs[i].parent=find(i);
    }
    void seal(const Mesh& src) {
        // A tiny gap in sparse marching cubes can let the exterior flood
        // enter the entire model, producing an inside-out duplicate surface.
        // Compare occupied cells to the original oriented volume first. True
        // sheets, intentionally open shapes, and intact solids need no work.
        int64_t filled=int64_t(w)*h*d;
        for (Span r : runs) if (!r.parent) filled-=r.b-r.a+1;
        Point center={w*.5f,h*.5f,d*.5f};
        double signed_mass=0.,area=0.;
        for (Face t : src.f) {
            const Point n=normal(src.v,t);
            signed_mass+=n.dot(src.v[t.i[0]]-center);
            area+=n.size();
        }
        const double expected=std::abs(signed_mass)/6.;
        std::printf("MESH Occupancy: %lld compared to %.0f expected voxels\n",
                    static_cast<long long>(filled),expected);
        std::fflush(stdout);
        if (filled>=.70*expected || expected<24000 || expected<2.*area) return;
        Mask free(w,h,d);
        free.spans.reserve(runs.size());
        for (int i=0;i<h*d;++i) {
            for (int j=rows[i].first;j<rows[i+1].first;++j) {
                auto r=runs[j];
                if (!r.parent) free.add(r.a,r.b);
            }
            free.end();
        }
        Mask passage=free;
        for (int r=1;r<=8;++r) {
            passage=passage.erode();
            auto outside=passage.components(true);
            int64_t core=passage.size()-outside.size();
            std::printf("MESH Testing %d-voxel clearance: %lld interior voxels\n",
                        r,static_cast<long long>(core));
            std::fflush(stdout);
            if (double(core)<.35*(expected-filled)) continue;
            // Decreasing clearance is used only to find the leak. Do not
            // thicken the whole model or smooth the original exterior.
            auto lost=free.intersect(outside.dilate(r).complement()).components(false,
                        max<int64_t>(1024,int64_t(expected*.001)));
            int64_t recovered=lost.size();
            if (double(recovered+filled)<.70*expected || double(recovered+filled)>1.4*expected) continue;
            auto cap=lost.intersect(free.intersect(lost.complement()).dilate(1));
            int64_t count=cap.size();
            if (!count || double(count)>max(512.,.002*area)) continue;
            // Add only the narrow contact between a recovered interior and
            // the original exterior. A one-voxel halo lets the regular
            // ambiguity repair examine the new corners as well.
            auto halo=cap.dilate(1);
            vector<Sample> joined;
            joined.reserve(samples.size()+size_t(halo.size()));
            runs.clear();
            for (int i=0;i<h*d;++i) {
                int old=rows[i].start,old_end=rows[i+1].start;
                rows[i]={Index(joined.size()),Index(runs.size())};
                int start=0,k=cap.off[i];
                auto append=[&](Sample p) {
                    joined.push_back(p);
                    if (solid(p)) { add_span(start,p.x-1); start=p.x+1; }
                };
                for (int j=halo.off[i];j<halo.off[i+1];++j) {
                    auto range=halo.spans[j];
                    for (int x=range.lo;x<=range.hi;++x) {
                        while (old<old_end && samples[old].x<x) append(samples[old++]);
                        while (k<cap.off[i+1] && cap.spans[k].hi<x) ++k;
                        bool close=k<cap.off[i+1] && cap.spans[k].lo<=x;
                        Sample p={uint16_t(x),uint16_t(14400)};
                        if (old<old_end && samples[old].x==x) p=samples[old++];
                        if (close) p.distance=4400;
                        append(p);
                    }
                }
                while (old<old_end) append(samples[old++]);
                add_span(start,w-1);
                if (i%h) connect_range(i,i-1);
                if (i>=h) connect_range(i,i-h);
            }
            samples.swap(joined);
            rows.back()={Index(samples.size()),Index(runs.size())};
            for (Index i=0;i<Index(runs.size());++i) runs[i].parent=find(i);
            std::printf("MESH Sealed sparse gaps at %lld samples, recovering %lld interior voxels\n",
                        static_cast<long long>(count),static_cast<long long>(recovered));
            std::fflush(stdout);
            return;
        }
        std::printf("MESH Warning: no small leak isolated. Preserving the original openings.\n");
        std::fflush(stdout);
    }
    void slice(int z,float* dst) const {
        for (int y=0;y<h;++y,dst+=w) {
            Index row=z*h+y;
            std::fill(dst,dst+w,-radius);
            for (Index i=rows[row].first;i<rows[row+1].first;++i) {
                const Span r=runs[i];
                if (!r.parent) std::fill(dst+r.a,dst+r.b+1,1.f);
            }
            for (Index i=rows[row].start;i<rows[row+1].start;++i) {
                const Sample s=samples[i];
                if (solid(s) || dst[s.x]>0)
                    dst[s.x]=(int(s.distance)-9399.5f)*.0001f;
            }
        }
    }

    // A checkerboard of four samples gives ordinary surface nets a four-face
    // edge. Opposite isolated corners can similarly pinch at a single vertex.
    // Find those cubes, then close the smallest possible number of exterior
    // voxels, preferring the ones nearest the input surface. Each change
    // rechecks every incident cell, including those in the previous slice.
    struct Cell { int x,y,z; };
    struct Cases {
        std::array<bool,256> invalid{};
        std::array<vector<int>,256> choices;
        static int count(int m) {
            int n=0;
            while (m) { ++n; m&=m-1; }
            return n;
        }
        Cases() {
            for (int mask=1;mask<255;++mask) {
                for (int b : {1,2,4}) {
                    const int a=(b==1)?2:1,c=(b==4)?2:4;
                    for (int i : {0,b}) {
                        int diag=(1<<i)|(1<<(i+a+c)),other=(1<<(i+a))|(1<<(i+c));
                        int bits=mask&(diag|other);
                        if (bits==diag || bits==other) invalid[mask]=true;
                    }
                }
                for (int i=0;i<4;++i) {
                    int opposite=(1<<i)|(1<<(7-i));
                    if (mask==opposite || mask==255-opposite) invalid[mask]=true;
                }
            }
            for (int mask=1;mask<255;++mask) if (invalid[mask]) {
                int fewest=9;
                for (int add=1;add<256;++add) {
                    if ((add&mask) || invalid[mask|add]) continue;
                    if (count(add)<fewest) { choices[mask].clear(); fewest=count(add); }
                    if (count(add)==fewest) choices[mask].push_back(add);
                }
            }
        }
    };
    void repair() {
        const Cases table;
        vector<Cell> work;
        {
            vector<float> a(w*h),b(w*h);
            slice(0,a.data());
            for (int z=0;z<d-1;++z) {
                slice(z+1,b.data());
                for (int y=0;y<h-1;++y) {
                    const int row=z*h+y;
                    for (Index j=rows[row].start;j<rows[row+1].start;++j) {
                        int x=samples[j].x;
                        const int i=y*w+x;
                        int mask=(a[i]<0) | ((a[i+1]<0)<<1) | ((a[i+w]<0)<<2) | ((a[i+w+1]<0)<<3)
                                | ((b[i]<0)<<4) | ((b[i+1]<0)<<5) | ((b[i+w]<0)<<6) | ((b[i+w+1]<0)<<7);
                        if (table.invalid[mask]) work.push_back({x,y,z});
                    }
                }
                a.swap(b);
            }
        }
        const size_t initial=work.size();
        if (!initial) return;
        std::unordered_map<int,vector<uint16_t>> extra;
        auto locate=[&](int row,int x) -> Sample* {
            auto end=samples.begin()+rows[row+1].start;
            auto it=std::lower_bound(samples.begin()+rows[row].start,end,x,
                                      [](Sample s,int a){ return int(s.x)<a; });
            return it!=end && it->x==x ? &*it : nullptr;
        };
        auto value=[&](int row,int x) {
            auto it=extra.find(row);
            if (it!=extra.end() && std::find(it->second.begin(),it->second.end(),x)!=it->second.end())
                return -1;
            const Sample* s=locate(row,x);
            if (s && solid(*s)) return -1;
            for (Index j=rows[row].first;j<rows[row+1].first;++j)
                if (runs[j].a<=x && x<=runs[j].b && !runs[j].parent)
                    return s ? int(s->distance)-9399 : 10001;
            return -1;
        };
        int fixes=0;
        while (!work.empty()) {
            const Cell p=work.back();
            work.pop_back();
            if (p.x<0 || p.y<0 || p.z<0 || p.x>=w-1 || p.y>=h-1 || p.z>=d-1) continue;
            int mask=0, cost[8];
            for (int i=0;i<8;++i) {
                cost[i]=value((p.z+i/4)*h+p.y+(i/2)%2,p.x+i%2);
                if (cost[i]<0) mask|=1<<i;
            }
            if (!table.invalid[mask]) continue;
            int best=0,loss=1000000;
            for (int pattern : table.choices[mask]) {
                int q=0;
                for (int i=0;i<8;++i) if ((pattern>>i)&1) q+=cost[i];
                if (q<loss) { loss=q; best=pattern; }
            }
            for (int i=0;i<8;++i) if ((best>>i)&1) {
                const int x=p.x+i%2,y=p.y+(i/2)%2,z=p.z+i/4;
                if (Sample* s=locate(z*h+y,x)) s->distance=8100;
                else extra[z*h+y].push_back(uint16_t(x));
                if (++fixes>2000000) throw std::runtime_error("Excessive solid ambiguity. Disable mesh cleanup.");
                for (int j=0;j<8;++j) work.push_back({x-j%2,y-(j/2)%2,z-j/4});
            }
        }
        if (!extra.empty()) {
            vector<Sample> merged;
            merged.reserve(samples.size()+fixes);
            for (int row=0;row<h*d;++row) {
                Index start=rows[row].start;
                rows[row].start=Index(merged.size());
                merged.insert(merged.end(),samples.begin()+start,samples.begin()+rows[row+1].start);
                auto it=extra.find(row);
                if (it==extra.end()) continue;
                for (uint16_t x : it->second) merged.push_back({x,8100});
                std::sort(merged.begin()+rows[row].start,merged.end(),[](Sample a,Sample b){return a.x<b.x;});
            }
            rows.back().start=Index(merged.size());
            samples.swap(merged);
        }
        std::printf("MESH Resolved %zu ambiguous cells with %d local corrections\n",initial,fixes);
        std::fflush(stdout);
    }
    Mesh extract() {
        Mesh m;
        vector<Point> centers;
        vector<float> a(w*h),b(w*h),c(w*h);
        vector<Index> prev(w*h,-1),cur(w*h,-1);
        const size_t expected=min(size_t(16000000),samples.size()/4);
        m.v.reserve(expected); m.f.reserve(2*expected); centers.reserve(expected);
        slice(0,a.data()); slice(1,b.data());
        for (int z=1;z<d-1;++z) {
            slice(z+1,c.data());
            std::fill(cur.begin(),cur.end(),-1);
            // Vertex for each sign-changing cell, computed just once. Keep only
            // two active vertex-index planes even at the full 1536 resolution.
            auto vertex=[&](int x, int y, int current) -> Index {
                const int i=y*w+x;
                Index& id=(current?cur:prev)[i];
                if (id>=0) return id;
                const float* lo=(current?b:a).data()+i;
                const float* hi=(current?c:b).data()+i;
                const float phi[8]={lo[0],lo[1],lo[w],lo[w+1],hi[0],hi[1],hi[w],hi[w+1]};
                Point p={}; int count=0;
                for (int j=0;j<7;++j) {
                    for (int bit=1;bit<=4;bit*=2) {
                        if ((j&bit)!=0 || (phi[j]>0)==(phi[j+bit]>0)) continue;
                        float t=phi[j]/(phi[j]-phi[j+bit]);
                        p.x+=(bit==1)?t:float(j&1);
                        p.y+=(bit==2)?t:float((j>>1)&1);
                        p.z+=(bit==4)?t:float((j>>2)&1);
                        ++count;
                    }
                }
                if (!count) throw std::runtime_error("Inconsistent surface intersection.");
                p=p*(1.f/count);
                // Keep the *unshifted* centroid strictly inside its own cell.
                // At 1536 a crossing near a corner can otherwise round onto
                // the next cell's centroid when adding the integer grid origin.
                // Those coincident vertices create two zero-area triangles,
                // which would leave a hole when compacted. A 0.001-voxel inset
                // exceeds eight float ULPs across this grid. Apply it before
                // offset compensation so the surface remains smooth.
                p=low(high(p,{.001f,.001f,.001f}),{.999f,.999f,.999f});
                Point grad={phi[1]+phi[3]+phi[5]+phi[7]-phi[0]-phi[2]-phi[4]-phi[6],
                            phi[2]+phi[3]+phi[6]+phi[7]-phi[0]-phi[1]-phi[4]-phi[5],
                            phi[4]+phi[5]+phi[6]+phi[7]-phi[0]-phi[1]-phi[2]-phi[3]};
                // Compensate much of the exterior band offset without shrinking
                // thin disconnected details or introducing a smoothing pass.
                p+=Point{float(x),float(y),float(z-1+current)};
                centers.push_back(p*pitch+origin);
                id=Index(m.v.size());
                m.v.push_back(centers.back()-grad.unit()*(pitch*.39f));
                return id;
            };
            auto quad=[&](Index i,Index j,Index k,Index l,bool forward) {
                if (!forward) std::swap(j,l);
                if ((m.v[i]-m.v[k]).sq()<(m.v[j]-m.v[l]).sq()) {
                    m.f.push_back({i,j,k}); m.f.push_back({i,k,l});
                } else {
                    m.f.push_back({i,j,l}); m.f.push_back({j,k,l});
                }
            };
            for (int y=1;y<h-1;++y) {
                const int row=z*h+y;
                for (Index si=rows[row].start;si<rows[row+1].start;++si) {
                    if (!solid(samples[si])) continue;
                    int x=samples[si].x, i=y*w+x;
                    for (int side=0;side<2;++side) {
                        int dir=side*2-1;
                        if (b[i+dir]>0) {
                            int u=x-1+side;
                            quad(vertex(u,y-1,0),vertex(u,y,0),vertex(u,y,1),vertex(u,y-1,1),side!=0);
                        }
                        if (b[i+dir*w]>0) {
                            int v=y-1+side;
                            quad(vertex(x-1,v,0),vertex(x-1,v,1),vertex(x,v,1),vertex(x,v,0),side!=0);
                        }
                        if ((side?c:a)[i]>0)
                            quad(vertex(x-1,y-1,side),vertex(x,y-1,side),vertex(x,y,side),vertex(x-1,y,side),side!=0);
                    }
                }
            }
            a.swap(b); b.swap(c); prev.swap(cur);
        }
        // Thin creases may not tolerate a full inward displacement. Relax just
        // the affected corners toward their original crossing centroid.
        for (int iteration=0;iteration<5;++iteration) {
            size_t adjusted=0;
            for (Face t : m.f) {
                Point ref=normal(centers,t);
                if (ref.dot(normal(m.v,t))>.12f*ref.sq()) continue;
                for (Index i : t.i) m.v[i]=iteration==4 ? centers[i] : (m.v[i]+centers[i])*.5f;
                ++adjusted;
            }
            if (!adjusted) break;
        }
        return m;
    }
};
} // namespace solid

Mesh solid_remesh(Mesh& m,int resolution) {
    solid::Grid grid(Bounds(m.v),resolution);
    grid.voxelize(m);
    grid.seal(m);
    // The extraction pass no longer needs the original vertices or indices.
    m=Mesh{};
    grid.repair();
    return grid.extract();
}
