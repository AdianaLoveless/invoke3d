"""Generate the original glazed trefoil used to demonstrate the offline viewer.
No reference image, network or model weights. Run using the portable Python runtime.
"""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"workers"),str(ROOT)]
from texture_preview import write_glb
from viewer import write_viewer, inspect_glb


def unit(vec):
    return vec / np.linalg.norm(vec,axis=-1,keepdims=True)


def path(t):
    # A continuous torus knot with the lobes facing the front camera.
    a = 2.0*t+np.pi/2
    r = 1.73+.86*np.cos(3*t)
    return np.stack((r*np.cos(a),r*np.sin(a),.94*np.sin(3*t)),axis=-1)


def trefoil(u,v):
    t=u*2*np.pi
    tangent=unit(path(t+.00005)-path(t-.00005))
    axis=unit(np.cross(tangent,np.array([0,0,1])))
    up=np.cross(tangent,axis)
    a=2*np.pi*(v+u)
    normal=np.cos(a)[...,None]*axis+np.sin(a)[...,None]*up
    return (path(t)+.525*normal)/3.2, normal


def glaze(u,v):
    # Deep peacock enamel, copper inlay, ivory lozenges.
    t=2*np.pi*(v*5+u*6+.12*np.sin(2*np.pi*u*9))
    band=np.cos(t)
    water=np.sin(2*np.pi*(12*u+v+np.cos(t)*.24))
    ink=np.stack((17+7*water,83+18*water,103+22*water),-1)
    ink[band<-.26]=[15,40,63]
    ink[abs(band+.35)<.10]=[225,152,80]
    ink[abs(band-.87)<.029]=[98,190,183]
    repeat=abs(2*((u*42)%1)-1)
    stone=repeat*.7+(1+band)*2.3
    ink[stone<.52]=[246,212,162]
    ink[stone<.25]=[215,103,61]
    edge=np.abs(np.sin(2*np.pi*u*6))
    ink[edge<.123]=[12,39,55]
    ink[edge<.080]=[233,164,87]
    ink[edge<.035]=[167,81,40]
    return np.rint(ink).astype(np.uint8)


def make(target):
    m,n=300,44
    u,v=np.meshgrid(np.linspace(0,1,m+1),np.linspace(0,1,n+1),indexing="ij")
    pos,norm=trefoil(u,v)
    texcoord=np.stack((u,v),-1)
    j=np.arange(u.size).reshape(u.shape)[:-1,:-1].ravel()
    faces=np.vstack([np.stack((j,j+1,j+n+1),-1),np.stack((j+1,j+n+2,j+n+1),-1)])
    # Sample the fine inlay at nine subpixel positions to smooth its edges.
    tex=np.zeros((512,1536,3),np.float32)
    for i in range(3):
        for k in range(3):
            tex+=glaze(*np.meshgrid((np.arange(1536)+(i+.5)/3)/1536,
                                    (np.arange(512)+(k+.5)/3)/512))
    tex=np.rint(tex/9).astype(np.uint8)
    target.mkdir(exist_ok=True,parents=True)
    model=target/"Trefoil.glb"
    write_glb(model,pos.reshape(-1,3),norm.reshape(-1,3),faces,texcoord.reshape(-1,2),tex)
    write_viewer(target/"Trefoil.html", model,name="Trefoil",source=inspect_glb(model),technique="Procedural demo")
    print("Wrote Trefoil.glb and Trefoil.html in",target)


if __name__=="__main__":
    make(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
