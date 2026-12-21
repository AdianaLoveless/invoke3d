// Batched edge collapse with accumulated plane quadrics. Conservative tests
// preserve links, avoid normal reversals and protect open borders. Processing a
// disjoint set of vertex stars keeps memory bounded on dense reconstructions.
namespace reduce {
struct Quadric {
    double xx,xy,xz,xw,yy,yz,yw,zz,zw,ww;
    void plane(Point n, Point v) {
        const double x=n.x,y=n.y,z=n.z,w=-(x*v.x+y*v.y+z*v.z);
        xx+=x*x; xy+=x*y; xz+=x*z; xw+=x*w;
        yy+=y*y; yz+=y*z; yw+=y*w;
        zz+=z*z; zw+=z*w; ww+=w*w;
    }
    void add(const Quadric& r) {
        xx+=r.xx; xy+=r.xy; xz+=r.xz; xw+=r.xw;
        yy+=r.yy; yz+=r.yz; yw+=r.yw; zz+=r.zz; zw+=r.zw; ww+=r.ww;
    }
    double operator()(Point p) const {
        const double x=p.x,y=p.y,z=p.z;
        return x*(x*xx+2*(y*xy+z*xz+xw)) + y*(y*yy+2*(z*yz+yw)) + z*(z*zz+2*zw)+ww;
    }
};
struct Collapse {
    Mesh& m;
    vector<Quadric> error;
    vector<Index> off, star, xorder, tags, remap, next;
    vector<uint8_t> blocked;
    explicit Collapse(Mesh& mesh):m(mesh),error(mesh.v.size()) {
        for (Face t : m.f) {
            const Point n=normal(m.v,t).unit();
            for (Index i : t.i) error[i].plane(n,m.v[t.i[0]]);
        }
    }

    // CSR vertex-to-face adjacency, plus a parity check for open boundaries.
    void adjacency() {
        const size_t n=m.v.size();
        off.assign(n+1,0); xorder.assign(n,0);
        for (Face t : m.f) {
            const Index s=t.i[0]^t.i[1]^t.i[2];
            for (Index a : t.i) { ++off[a]; xorder[a]^=s^a; }
        }
        std::partial_sum(off.begin(),off.end(),off.begin());
        star.resize(3*m.f.size());
        for (Index t=0;t<Index(m.f.size());++t)
            for (Index a : m.f[t].i) star[--off[a]]=t;
        tags.assign(n,-1);
        remap.resize(n);
        std::iota(remap.begin(),remap.end(),0);
        blocked.assign(n,0);
    }
    bool legal(Index a, Index b, Index stamp, Point mid, Index& gone) {
        if (bool(xorder[a])!=bool(xorder[b])) return false;
        if (off[a+1]-off[a]==3 && off[b+1]-off[b]==3 && !xorder[a]) return false;
        int shared=0, common=0;
        for (int pass=0;pass<2;++pass) {
            const Index here=pass?b:a,other=pass?a:b;
            for (Index j=off[here];j<off[here+1];++j) {
                const Face t=m.f[star[j]];
                Index k=(t.i[0]==here)?0:(t.i[1]==here)?1:2;
                const Index x=t.i[(k+1)%3], y=t.i[(k+2)%3];
                if (!pass) { tags[x]=tags[y]=stamp; }
                else {
                    if (tags[x]==stamp) { ++common; tags[x]=-1; }
                    if (tags[y]==stamp) { ++common; tags[y]=-1; }
                }
                if (x==other || y==other) { shared+=!pass; continue; }
                Point e=m.v[y]-m.v[x];
                Point before=e.cross(m.v[here]-m.v[x]),after=e.cross(mid-m.v[x]);
                float dot=before.dot(after);
                if (dot<=0 || after.sq()<1.e-31f || dot*dot<.090f*before.sq()*after.sq() ||
                    after.sq()<1.e-5f*before.sq()) return false;
            }
        }
        if (shared!=(xorder[a]?1:2) || common!=shared) return false;
        gone=shared;
        return true;
    }
    void protect(Index a) {
        for (Index j=off[a];j<off[a+1];++j)
            for (Index v : m.f[star[j]].i) blocked[v]=1;
    }
    int pass(int target) {
        adjacency();
        // Order by exponent and six mantissa bits. No heap of per-edge objects.
        std::array<Index,16384> head;
        head.fill(-1);
        next.resize(3*m.f.size());
        int corner=0;
        for (Face t : m.f) {
            for (int k=0;k<3;++k,++corner) {
                Index a=t.i[k],b=t.i[(k+1)%3];
                if (a>b && !xorder[a]) continue;
                Point p=(m.v[a]+m.v[b])*.5f;
                const float loss=static_cast<float>(max(0.,error[a](p)+error[b](p))
                                      +.0005*(m.v[a]-m.v[b]).sq());
                uint32_t bits;
                std::memcpy(&bits,&loss,sizeof bits);
                Index& bin=head[(bits>>17)&16383];
                next[corner]=bin; bin=corner;
            }
        }
        Index count=Index(m.f.size());
        for (Index i : head) {
            if (count<=target) break;
            for (Index j=i;j>=0 && count>target;j=next[j]) {
                Face t=m.f[j/3];
                Index a=t.i[j%3],b=t.i[(j+1)%3];
                if (blocked[a] || blocked[b]) continue;
                Point mid=(m.v[a]+m.v[b])*.5f;
                Index gone=0;
                if (!legal(a,b,j,mid,gone)) continue;
                protect(a); protect(b);
                remap[b]=a; m.v[a]=mid; error[a].add(error[b]); count-=gone;
            }
        }
        const int removed=int(m.f.size())-count;
        if (removed) {
            size_t written=0;
            for (Face t : m.f) {
                for (Index& a : t.i) a=remap[a];
                if (!repeated(t)) m.f[written++]=t;
            }
            m.f.resize(written);
        }
        return removed;
    }
};
} // namespace reduce

void simplify(Mesh& m,int target) {
    reduce::Collapse q(m);
    for (int pass=0;pass<96 && size_t(target)<m.f.size();++pass) {
        const int removed=q.pass(target);
        if (!removed) break;
        if ((pass+1)%4==0) status("Reducing",m);
    }
    if (size_t(target)<m.f.size()) {
        std::printf("MESH Warning: safe collapses stopped at %zu faces (target %d).\n",m.f.size(),target);
        std::fflush(stdout);
    }
}
