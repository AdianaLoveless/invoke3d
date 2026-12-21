// Learn a compact color field from the visible surface. Curvature and normal
// variation at several physical scales guide color transfer into hidden regions.
// This is deterministic CPU inference from the reference, with no model files.
namespace field {
constexpr int dimensions=14;
struct Feature {float x[dimensions];};
struct Bin {
    P point={},normal={};
    float area=0;
};

struct Geometry {
    const Mesh& m;
    vector<P> pos;
    vector<float> area;
    vector<Feature> features;
    explicit Geometry(const Mesh& model):m(model),pos(m.nv),area(m.nv),features(m.nv) {
        P lo=m.v[0],hi=lo;
        for (int i=0;i<m.nv;++i) { lo=low(lo,m.v[i]); hi=high(hi,m.v[i]); }
        P ext=hi-lo,mid=(lo+hi)*.5f;
        float unit=1.f/max(1.e-8f,max(ext.x,max(ext.y,ext.z)));
        for (int i=0;i<m.nv;++i) {
            P p=(m.v[i]-mid)*unit,n=m.n[i];
            pos[i]=p;
            float* a=features[i].x;
            a[0]=p.y; a[1]=std::abs(p.x); a[2]=n.y;
            a[3]=n.dot(P{p.x,0,p.z}.unit());
            a[4]=std::sqrt(p.x*p.x+p.z*p.z);
            a[5]=std::abs(n.x);
        }
        for (int i=0;i<m.nf;++i) {
            float s=m.cross(i).size()*unit*unit;
            for (int j:m.f[i].i) area[j]+=s;
        }
        for (float& a:area) a=max(1.e-11f,a);
    }
    void scale(int level,float step) {
        const int dim=int(std::ceil(1.f/step))+8;
        vector<int> lut(size_t(dim)*dim*dim,-1),keys(m.nv);
        vector<Bin> bins;
        bins.reserve(min(500000,m.nv));
        const float inv=1.f/step;
        for (int i=0;i<m.nv;++i) {
            P p=(pos[i]+P{.5f,.5f,.5f})*inv;
            int key=((int(p.z)+3)*dim+int(p.y)+3)*dim+int(p.x)+3;
            keys[i]=key;
            int& id=lut[key];
            if (id<0) {id=int(bins.size()); bins.emplace_back();}
            auto& b=bins[id];
            b.point+=pos[i]*area[i];
            b.normal+=m.n[i]*area[i];
            b.area+=area[i];
        }
        for (Bin& b:bins) {
            b.point=b.point*(1.f/b.area);
            b.normal=b.normal*(1.f/b.area);
        }
        int stride[125];
        int count=0;
        for (int z=-2;z<=2;++z) for (int y=-2;y<=2;++y) for (int x=-2;x<=2;++x)
            if (x*x+y*y+z*z<12) stride[count++]=(z*dim+y)*dim+x;
        const float factor=.25f*inv*inv;
        for (int i=0;i<m.nv;++i) {
            P delta={},mean={}; float total=0;
            const auto* at=lut.data()+keys[i];
            for (int j=0;j<count;++j) {
                const int bin=at[stride[j]];
                if (bin<0) continue;
                const Bin& b=bins[bin];
                const P d=pos[i]-b.point;
                float r=1.f-factor*d.sq();
                if (r<=0) continue;
                float w=r*r*r*b.area;
                delta+=d*w; mean+=b.normal*w; total+=w;
            }
            float norm=1.f/max(1.e-20f,total);
            features[i].x[6+level*2]=m.n[i].dot(delta)*(inv*norm);
            features[i].x[7+level*2]=1.f-mean.size()*norm;
        }
    }
};

// Randomized, variance-reducing splits make a robust local regression without
// relying on object class labels or an exact reflection of the front artwork.
struct Tree {
    struct Node {
        int feature=-1, first=-1,second=-1;
        float threshold=0;
        P value={};
    };
    const vector<Feature>& data;
    const P* colors;
    vector<Node> nodes;
    uint32_t random;
    Tree(const vector<Feature>& points,const P* paint,uint32_t seed):data(points),colors(paint),random(seed) {}
    unsigned next() {
        random^=random<<13; random^=random>>17; random^=random<<5;
        return random;
    }
    int train(int* ids,int n,int depth) {
        int index=int(nodes.size());
        nodes.emplace_back();
        P all={};
        for (int i=0;i<n;++i) all+=colors[ids[i]];
        nodes[index].value=all*(1.f/n);
        if (n<32 || depth>=14) return index;
        float best=0; int axis=-1; float split=0;
        for (int test=0;test<13;++test) {
            int k=next()%dimensions;
            float threshold=.5f*(data[ids[next()%n]].x[k]+data[ids[next()%n]].x[k]);
            P sum={}; int count=0;
            for (int i=0;i<n;++i) {
                int id=ids[i];
                if (data[id].x[k]<threshold) {sum+=colors[id]; ++count;}
            }
            if (count<12 || count>n-12) continue;
            float a=float(count),b=float(n-count);
            float gain=(sum*(1.f/a)-(all-sum)*(1.f/b)).sq()*(a*b/n);
            if (gain>best) {best=gain; axis=k; split=threshold;}
        }
        if (axis<0) return index;
        int first=int(std::partition(ids,ids+n,[&](int i){return data[i].x[axis]<split;})-ids);
        nodes[index].feature=axis;
        nodes[index].threshold=split;
        int left=train(ids,first,depth+1),right=train(ids+first,n-first,depth+1);
        nodes[index].first=left; nodes[index].second=right;
        return index;
    }
    P estimate(const Feature& p) const {
        int i=0;
        while (nodes[i].feature>=0) {
            const Node& node=nodes[i];
            i=p.x[node.feature]<node.threshold ? node.first : node.second;
        }
        return nodes[i].value;
    }
};

void color_field(const Mesh& m,const P* rgb,const float* weight,P* output,float* trust,P* relief) {
    vector<int> valid;
    for (int i=0;i<m.nv;++i) if (weight[i]>.69f) valid.push_back(i);
    if (valid.empty()) for (int i=0;i<m.nv;++i) if (weight[i]>.1f) valid.push_back(i);
    if (valid.empty()) throw std::runtime_error("No visible color samples.");
    Geometry g(m);
    g.scale(0,.0047f); g.scale(1,.010f); g.scale(2,.025f); g.scale(3,.063f);
    for (int i=0;i<m.nv;++i) {
        const float* s=g.features[i].x;
        relief[i]={s[6],s[10],s[11]};
    }
    std::printf("TEXTURE Transferring color using local curvature and the reference palette\n");
    std::fflush(stdout);
    vector<int> anchors(min(28000,int(valid.size())));
    constexpr int trees=20;
    vector<P> prediction(m.nv);
    P mean={};
    for (int i:valid) mean+=rgb[i];
    mean=mean*(1.f/valid.size());
    for (int k=0;k<trees;++k) {
        Tree t(g.features,rgb,uint32_t(2567277u+847103u*k));
        for (int& i:anchors) i=valid[t.next()%valid.size()];
        t.train(anchors.data(),int(anchors.size()),0);
        for (int i=0;i<m.nv;++i)
            if (weight[i]<.999f) prediction[i]+=t.estimate(g.features[i]);
    }
    vector<int> start(m.nv+1);
    for (int i=0;i<m.nf;++i) for (int j:m.f[i].i) start[j]+=2;
    std::partial_sum(start.begin(),start.end(),start.begin());
    vector<int> neighbors(start.back());
    for (int i=0;i<m.nf;++i) {
        auto t=m.f[i].i;
        for (int k=0;k<3;++k) {
            neighbors[--start[t[k]]]=t[(k+1)%3];
            neighbors[--start[t[k]]]=t[(k+2)%3];
        }
    }
    // Visibility may change abruptly around an occluder. Propagate color
    // along actual surface paths instead of bleeding between nearby limbs.
    using Step=std::pair<float,int>;
    std::priority_queue<Step,vector<Step>,std::greater<Step>> frontier;
    vector<float> distance(m.nv,1.e10f);
    vector<P> bleed(m.nv,mean);
    for (int i:valid) {distance[i]=0; bleed[i]=rgb[i];}
    for (int i:valid) for (int k=start[i];k<start[i+1];++k)
        if (distance[neighbors[k]]>0) {frontier.emplace(0.f,i); break;}
    while (!frontier.empty()) {
        auto [d,i]=frontier.top();
        frontier.pop();
        if (d>distance[i] || d>.28f) continue;
        P sum={}; float total=0.f;
        for (int k=start[i];k<start[i+1];++k) {
            int j=neighbors[k];
            float length=max(1.e-7f,(g.pos[j]-g.pos[i]).size());
            if (distance[j]+1.e-9f<d) {
                float a=(d-distance[j])/length;
                sum+=bleed[j]*(a*a);
                total+=a*a;
            }
            if (d+length<distance[j]) {
                distance[j]=d+length; frontier.emplace(distance[j],j);
            }
        }
        if (total>0.f) bleed[i]=sum*(1.f/total);
    }
    vector<P> scratch=bleed;
    for (int iter=0;iter<18;++iter) {
        for (int i=0;i<m.nv;++i) {
            if (distance[i]<=0 || distance[i]>.2f || start[i]==start[i+1]) continue;
            P sum={};
            for (int k=start[i];k<start[i+1];++k) sum+=bleed[neighbors[k]];
            scratch[i]=bleed[i]*.33f+sum*(.67f/(start[i+1]-start[i]));
        }
        scratch.swap(bleed);
    }
    for (int i=0;i<m.nv;++i) {
        float seen=clamp(weight[i],0.f,1.f);
        float nearby=.73f*std::exp(-distance[i]*56.f)+.27f*std::exp(-distance[i]*9.f);
        P color=prediction[i]*(1.f/trees);
        // Restore some of the variation lost when averaging material estimates.
        color=mean+(color-mean)*1.46f;
        P inferred=color*(1.f-nearby)+bleed[i]*nearby;
        output[i]=rgb[i]*seen+inferred*(1.f-seen);
        trust[i]=seen+(1.f-seen)*nearby;
    }
}
} // namespace field

TEX_API int tx_transfer(Mesh m,const P* rgb,const float* weight,P* output,float* trust,P* relief) {
    try {
        m.check();
        if (!rgb || !weight || !output || !trust || !relief) throw std::runtime_error("Missing texture field buffer.");
        field::color_field(m,rgb,weight,output,trust,relief);
        return 0;
    } catch (const std::exception& e) {fail(e.what()); return 1;}
}
