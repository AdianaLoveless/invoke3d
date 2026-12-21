// Invoke3D Studio CPU mesh worker. Build with mesh_build.cmd on Windows x64.
// This library has no Torch, ComfyUI, graphics context or third-party mesh dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using std::max;
using std::min;
using std::vector;
using Index = int32_t;

#ifdef _WIN32
#define MESH_API extern "C" __declspec(dllexport)
#else
#define MESH_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Point {
    float x, y, z;
    Point operator+(Point r) const { return {x+r.x, y+r.y, z+r.z}; }
    Point operator-(Point r) const { return {x-r.x, y-r.y, z-r.z}; }
    Point operator*(float s) const { return {x*s, y*s, z*s}; }
    Point& operator+=(Point r) { return *this = *this+r; }
    float dot(Point r) const { return x*r.x + y*r.y + z*r.z; }
    Point cross(Point r) const { return {y*r.z-z*r.y, z*r.x-x*r.z, x*r.y-y*r.x}; }
    float sq() const { return dot(*this); }
    float size() const { return std::sqrt(sq()); }
    Point unit() const { const float l = size(); return l>1.e-20f ? *this*(1.f/l) : Point{}; }
    float largest() const { return max(x, max(y, z)); }
};
Point low(Point a, Point b) { return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)}; }
Point high(Point a, Point b) { return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)}; }
struct Face { Index i[3]; };
struct Mesh {
    vector<Point> v;
    vector<Face> f;
    vector<Point> n;
};
static_assert(sizeof(Point)==12 && sizeof(Face)==12);
struct Bounds {
    Point lo, hi;
    explicit Bounds(const vector<Point>& v) {
        lo=hi=v.at(0);
        for (Point p : v) { lo=low(p,lo); hi=high(p,hi); }
    }
    Point center() const { return (hi+lo)*0.5f; }
    float size() const { return (hi-lo).largest(); }
};
Point normal(const vector<Point>& v, Face t) {
    return (v[t.i[1]]-v[t.i[0]]).cross(v[t.i[2]]-v[t.i[0]]);
}
bool repeated(Face t) { return t.i[0]==t.i[1] || t.i[1]==t.i[2] || t.i[2]==t.i[0]; }

struct View {
    const Point* vertices;
    const Face* faces;
    const Point* normals;
    int32_t vertex_count, face_count;
};
struct Result {
    Mesh mesh;
    View view() const {
        return {mesh.v.data(), mesh.f.data(), mesh.n.data(),
                static_cast<Index>(mesh.v.size()), static_cast<Index>(mesh.f.size())};
    }
};
thread_local char last_error[512]={};
void fail(const char* text) { std::snprintf(last_error,sizeof last_error,"%s",text); }
void status(const char* op, const Mesh& m) {
    std::printf("MESH %s: %zu vertices, %zu triangles\n",op,m.v.size(),m.f.size());
    std::fflush(stdout);
}

// Mark and compact in source order. Reject invalid triangles before native processing.
void compact(Mesh& m) {
    vector<Index> index(m.v.size(),-1);
    size_t usable=0;
    for (Face t : m.f) {
        if (repeated(t) || normal(m.v,t).sq()<1.e-31f) continue;
        for (auto i : t.i) index[i]=0;
        m.f[usable++]=t;
    }
    if (!usable) throw std::runtime_error("No nondegenerate triangles remain in the mesh.");
    m.f.resize(usable);
    size_t j=0;
    for (size_t i=0; i<m.v.size(); ++i)
        if (index[i]!=-1) { index[i]=static_cast<Index>(j); m.v[j++]=m.v[i]; }
    m.v.resize(j);
    for (Face& t : m.f) for (auto& i : t.i) i=index[i];
}

void normals(Mesh& m) {
    m.n.assign(m.v.size(),{});
    for (Face t : m.f) {
        const Point nn=normal(m.v,t);
        for (Index i : t.i) m.n[i]+=nn;
    }
    for (Point& n : m.n) n = n.sq()>1.e-30f ? n.unit() : Point{0,1,0};
}

#include "mesh_solid.hpp"
#include "mesh_simplify.hpp"
#include "mesh_render.hpp"
} // namespace

MESH_API int mesh_abi() { return 1; }
MESH_API const char* mesh_error() { return last_error; }
MESH_API void mesh_free(Result* r) { delete r; }
MESH_API Result* mesh_prepare(const Point* v, int32_t nv, const Face* f, int32_t nf,
                              int32_t resolution, int32_t target, View* output) {
    try {
        if (!v || !f || nv<3 || nf<1 || nv>100000000 || nf>100000000 ||
            resolution<0 || resolution>1536 || (resolution>0 && resolution<64) || target<0)
            throw std::runtime_error("Invalid mesh dimensions, resolution or face target.");
        for (Index i=0; i<nv; ++i) {
            const Point p=v[i];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)
                || p.sq()>1.e16f) throw std::runtime_error("Invalid mesh coordinates.");
        }
        for (Index i=0; i<nf; ++i) for (Index a : f[i].i)
            if (a<0 || a>=nv) throw std::runtime_error("Triangle index out of range.");
        auto result=std::make_unique<Result>();
        Mesh& m=result->mesh;
        m.v.assign(v,v+nv); m.f.assign(f,f+nf);
        compact(m);
        status("Input",m);
        if (resolution) {
            m=solid_remesh(m,resolution);
            compact(m);
            status("Solid surface",m);
        }
        if (target && size_t(target)<m.f.size()) {
            simplify(m,target);
            compact(m);
            status("Reduced",m);
        }
        normals(m);
        *output=result->view();
        return result.release();
    } catch (const std::bad_alloc&) {
        fail("CPU mesh processing needs more system RAM. Reduce refinement resolution or disable solid cleanup.");
    } catch (const std::exception& e) { fail(e.what()); }
    return nullptr;
}
MESH_API int mesh_render(Result* r, float yaw, float pitch, int32_t w, int32_t h, uint8_t* rgb) {
    try {
        if (!r || w<64 || h<64 || w>4096 || h>4096 || !rgb)
            throw std::runtime_error("Invalid preview dimensions.");
        render(r->mesh,yaw,pitch,w,h,rgb);
        return 0;
    } catch (const std::exception& e) { fail(e.what()); return 1; }
}
