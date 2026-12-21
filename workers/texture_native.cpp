// Invoke 3D Studio CPU texture and preview engine. Build with texture_build.cmd.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define TEX_API extern "C" __declspec(dllexport)
#else
#define TEX_API extern "C" __attribute__((visibility("default")))
#endif

namespace tx {
using std::min;
using std::max;
using std::vector;
using std::clamp;
using i32=int32_t;

struct UV {
    float x,y;
    UV operator+(UV b) const { return {x+b.x,y+b.y}; }
    UV operator-(UV b) const { return {x-b.x,y-b.y}; }
    UV operator*(float s) const { return {x*s,y*s}; }
    float dot(UV b) const { return x*b.x+y*b.y; }
    float cross(UV b) const { return x*b.y-y*b.x; }
    float sq() const { return dot(*this); }
};
struct P {
    float x,y,z;
    P operator+(P r) const { return {x+r.x,y+r.y,z+r.z}; }
    P operator-(P r) const { return {x-r.x,y-r.y,z-r.z}; }
    P operator*(float k) const { return {x*k,y*k,z*k}; }
    P operator*(P k) const { return {x*k.x,y*k.y,z*k.z}; }
    P& operator+=(P r) { return *this=*this+r; }
    float dot(P r) const { return x*r.x+y*r.y+z*r.z; }
    P cross(P r) const { return {y*r.z-z*r.y,z*r.x-x*r.z,x*r.y-y*r.x}; }
    float sq() const { return dot(*this); }
    float size() const { return std::sqrt(sq()); }
    P unit() const { float l=size(); return l>1.e-20f ? *this*(1.f/l) : P{}; }
    UV xy() const { return {x,y}; }
};
struct F { int i[3]; };
struct RGB {
    uint8_t r,g,b;
    P as_float() const { return {float(r),float(g),float(b)}; }
    static RGB color(P c) {
        return {uint8_t(clamp(c.x+.5f,0.f,255.f)),uint8_t(clamp(c.y+.5f,0.f,255.f)),
                uint8_t(clamp(c.z+.5f,0.f,255.f))};
    }
};
static_assert(sizeof(RGB)==3 && sizeof(UV)==8 && sizeof(P)==12 && sizeof(F)==12);
P low(P a,P b) { return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)}; }
P high(P a,P b) { return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)}; }
struct Mesh {
    const P* v;
    const P* n;
    const F* f;
    int nv,nf;
    void check() const {
        if (!v || !n || !f || nv<3 || nf<1 || nv>100000000 || nf>100000000)
            throw std::runtime_error("Expected a non-empty mesh with normals and triangle indices.");
        for (int i=0;i<nf;++i) for (int k:f[i].i)
            if (k<0 || k>=nv) throw std::runtime_error("Texture input contains out-of-range indices.");
        for (int j=0;j<nv;++j)
            if (!std::isfinite(v[j].sq()) || !std::isfinite(n[j].sq()))
                throw std::runtime_error("Invalid mesh positions or normals.");
    }
    P cross(int i) const {
        auto t=f[i].i;
        return (v[t[1]]-v[t[0]]).cross(v[t[2]]-v[t[0]]);
    }
};

thread_local char error_buffer[512]={};
void fail(const char* text) { std::snprintf(error_buffer,sizeof error_buffer,"%s",text); }
TEX_API const char* tx_error() { return error_buffer; }
TEX_API int tx_version() { return 1; }

#include "texture_render.hpp"
#if __has_include("texture_field.hpp")
#include "texture_field.hpp"
#endif
#if __has_include("texture_atlas.hpp")
#include "texture_atlas.hpp"
#endif
} // namespace tx
