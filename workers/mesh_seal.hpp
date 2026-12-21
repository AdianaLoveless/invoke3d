// Run-length binary volumes used only for a suspected inside/outside leak.
// A range includes both x endpoints. Rows are ordered by z, then y.
struct Mask {
    struct Interval { int16_t lo,hi; };
    int w,h,d;
    vector<int> off;
    vector<Interval> spans;
    Mask(int x,int y,int z):w(x),h(y),d(z) { off.reserve(h*d+1); off.push_back(0); }
    void add(int a,int b) {
        if (a<=b) spans.push_back({int16_t(a),int16_t(b)});
    }
    void end() { off.push_back(int(spans.size())); }
    int64_t size() const {
        int64_t n=0;
        for (auto r : spans) n+=r.hi-r.lo+1;
        return n;
    }
    Mask complement() const {
        Mask m(w,h,d);
        m.spans.reserve(spans.size());
        for (int i=0;i<h*d;++i) {
            int x=0;
            for (int j=off[i];j<off[i+1];++j) {
                m.add(x,spans[j].lo-1); x=spans[j].hi+1;
            }
            m.add(x,w-1); m.end();
        }
        return m;
    }
    // Crop a row of disjoint intervals to this mask's specified row.
    void clip(int row, vector<Interval>& v, vector<Interval>& work) const {
        if (v.empty()) return;
        work.clear();
        int a=off[row],b=0;
        while (a<off[row+1] && b<int(v.size())) {
            auto r=spans[a],s=v[b];
            if (r.lo<=s.hi && s.lo<=r.hi) work.push_back({max(r.lo,s.lo),min(r.hi,s.hi)});
            if (r.hi<s.hi) ++a; else ++b;
        }
        v.swap(work);
    }
    Mask intersect(const Mask& other) const {
        Mask m(w,h,d);
        vector<Interval> v,work;
        for (int i=0;i<h*d;++i) {
            v.assign(spans.begin()+off[i],spans.begin()+off[i+1]);
            other.clip(i,v,work);
            m.spans.insert(m.spans.end(),v.begin(),v.end()); m.end();
        }
        return m;
    }
    Mask erode() const {
        Mask m(w,h,d);
        m.spans.reserve(spans.size());
        vector<Interval> v,work;
        for (int z=0;z<d;++z) for (int y=0;y<h;++y) {
            int i=z*h+y;
            v.clear();
            for (int j=off[i];j<off[i+1];++j) {
                auto r=spans[j];
                if (r.lo>0) ++r.lo;
                if (r.hi<w-1) --r.hi;
                if (r.lo<=r.hi) v.push_back(r);
            }
            if (y>0) clip(i-1,v,work);
            if (y<h-1) clip(i+1,v,work);
            if (z>0) clip(i-h,v,work);
            if (z<d-1) clip(i+h,v,work);
            m.spans.insert(m.spans.end(),v.begin(),v.end()); m.end();
        }
        return m;
    }
    Mask dilate(int n) const {
        Mask m=complement();
        for (int i=0;i<n;++i) m=m.erode();
        return m.complement();
    }
    // Select either outside-connected space or large enclosed components.
    Mask components(bool outside, int64_t minimum=1) const {
        vector<int> parents(spans.size());
        std::iota(parents.begin(),parents.end(),0);
        auto root=[&](int i) {
            while (parents[i]!=i) { parents[i]=parents[parents[i]]; i=parents[i]; }
            return i;
        };
        auto link=[&](int i,int j) {
            int a=off[i],b=off[j];
            while (a<off[i+1] && b<off[j+1]) {
                auto u=spans[a],v=spans[b];
                if (u.lo<=v.hi && v.lo<=u.hi) {
                    int p=root(a),q=root(b);
                    parents[max(p,q)]=min(p,q);
                }
                if (u.hi<v.hi) ++a; else ++b;
            }
        };
        for (int i=0;i<h*d;++i) {
            if (i%h) link(i,i-1);
            if (i>=h) link(i,i-h);
        }
        vector<int64_t> volumes(spans.size(),0);
        for (int i=0;i<h*d;++i) {
            bool border=i%h==0 || i%h==h-1 || i<h || i>=h*(d-1);
            for (int j=off[i];j<off[i+1];++j) {
                auto r=spans[j];
                int p=root(j);
                parents[j]=p;
                if (border || r.lo==0 || r.hi==w-1) volumes[p]=-1;
                else if (volumes[p]>=0) volumes[p]+=r.hi-r.lo+1;
            }
        }
        Mask m(w,h,d);
        for (int i=0;i<h*d;++i) {
            for (int j=off[i];j<off[i+1];++j) {
                const auto vol=volumes[parents[j]];
                if (outside ? vol<0 : vol>=minimum) m.spans.push_back(spans[j]);
            }
            m.end();
        }
        return m;
    }
};
