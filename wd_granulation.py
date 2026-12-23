"""granulation(x,y): procedural white-dwarf convection cells, 0..1 = 8000..9000 K, x,y in mean cell widths; never repeats.
Brightness distribution is matched to the Hinode solar granulation image (assets/wd_granulation.png)."""
import os,ctypes,subprocess,numpy as np
from PIL import Image
H=os.path.dirname(os.path.abspath(__file__)); C=H+'/wd_granulation.c'; SO=H+'/cache/wd_granulation.so'
if not os.path.exists(SO) or os.path.getmtime(SO)<os.path.getmtime(C): subprocess.check_call(['gcc','-O3','-march=native','-ffast-math','-fno-finite-math-only','-fopenmp','-shared','-fPIC',C,'-o',SO,'-lm'])
L=ctypes.CDLL(SO); D=np.ctypeslib.ndpointer('f8',flags='C'); L.granulation.argtypes=[D,D,np.ctypeslib.ndpointer('f4',flags='C'),ctypes.c_long]
def raw(x,y):
    x,y=np.broadcast_arrays(x,y); x=np.ascontiguousarray(x,'f8'); y=np.ascontiguousarray(y,'f8'); r=np.empty(x.shape,'f4'); L.granulation(x,y,r,x.size); return r
g=np.random.default_rng(1).uniform(-2000,2000,(2,400000)); Q=np.linspace(0,1,257)
A=np.quantile(raw(*g),Q); B=np.quantile(np.asarray(Image.open(H+'/assets/wd_granulation.png'))/255.,Q)
def granulation(x,y): return np.interp(raw(x,y),A,B).astype('f4')
L.nebula.argtypes=L.granulation.argtypes
def nebula(x,y):
    """density and warm fraction of a procedural reflection nebula at x,y arcmin (stand-in, not a real cloud)"""
    x=np.ascontiguousarray(x,'f8'); y=np.ascontiguousarray(y,'f8'); r=np.empty(x.shape+(2,),'f4'); L.nebula(x,y,r,x.size); return r[...,0],r[...,1]
L.gransphere.argtypes=L.granulation.argtypes
def sphere_map(R,blur,LUT,res=12,hot=1.,cool=1.):
    """Seamless map (lat x lon, rgb) of a star of radius R cell widths, coloured by LUT, then blurred over `blur` degrees of spin longitude. Mean of the unblurred map is kept."""
    from scipy.ndimage import uniform_filter1d
    nx=int(2*np.pi*R*res)//2*2; ny=nx//2; la=(np.arange(ny)+.5)/ny*np.pi-np.pi/2; lo=(np.arange(nx)+.5)/nx*2*np.pi; out=np.empty((ny,nx,3),'f4'); qa=None
    f=f"{H}/cache/sphere_{R:.2f}_{res}_{int(os.path.getmtime(C))}.npy"
    if os.path.exists(f): v=np.load(f)
    else:
        v=np.empty((ny,nx),'f4')
        for a in range(0,ny,64):
            c=np.cos(la[a:a+64])[:,None]; p=np.ascontiguousarray(np.stack(np.broadcast_arrays(c*np.cos(lo),c*np.sin(lo),np.sin(la[a:a+64])[:,None]),-1)*R+500.3); r=np.empty(p.shape[:2],'f4'); L.gransphere(p,p,r,r.size); v[a:a+64]=r
        if os.path.isdir(os.path.dirname(f)): np.save(f,v)
    g=v[ny//4:3*ny//4:7,::7]; v=np.interp(v,np.quantile(g,Q),B); w=LUT[np.clip((v*255).astype(int),0,255)]
    n=max(int(round(blur/360*nx)),1); w=uniform_filter1d(w,n,axis=1,mode='wrap') if n>1 else w
    if hot!=1 or cool!=1:                                             # after the blur: coolest streaks (darkest 5%) get cool x, rising smoothly to hot x for the brighter half
        y=w@np.array([.2126,.7152,.0722],'f4'); a,b=np.quantile(y[ny//4:3*ny//4:5,::5],(.05,.6)); t=np.clip((y-a)/(b-a),0,1); w*=(cool+(hot-cool)*t*t*(3-2*t))[...,None]
    return w
