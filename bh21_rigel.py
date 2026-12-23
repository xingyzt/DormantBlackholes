"""Published BH21 orbit (untilted); distances BH21 198.1 pc, Rigel 296.0 pc (1.2 sigma) put Rigel in the orbital plane.
WD in the foreground, BH21 beyond it passing in front of Rigel. Two lenses: WD (close) and BH (1.35 AU behind it), weak-field, exact lens equation.
  python3 bh21_rigel.py OUT.png wd=ARCMIN(WD angular radius) sep=ARCMIN(WD centre to BH) fov=ARCMIN(frame height) x=ARCMIN(BH right of frame centre) y=ARCMIN off=ARCSEC(Rigel from exact alignment) ang=DEG ht=720
Rigel: V=-0.36 from BH21, 12,100 K. Backdrop: Gaia stars around Rigel as seen from Earth (stand-in), boosted by stars=. peak=N sets the exposure so Rigel's brightest pixel is N. gran=KM: WD surface texture (procedural, never repeats, 8000-9000 K; tex=hinode for the tiled solar photo) with cells this wide; 0 = plain. wdL=N: WD surface level after exposure (1.1 = just below white). wdview=N: show the disc itself at level N while its glare comes from wdL (HDR-style). tcon=N: cell brightness contrast multiplier. rot=DEG turns the WD-BH line. neb=N: procedural nebula at level N after exposure (0 = none; try 0.02). spin=DEG: WD spun about an axis perpendicular to the WD-BH line, leaning DEG towards the camera: cells smeared into latitude bands (1D slice of the texture); spinroll=DEG: axis also turned anticlockwise in the frame; spinavg=1: axis fixed in space, averaged over a full orbit. spinblur=DEG: full sphere of 2D cells, motion-blurred over DEG of rotation (instead of the 1D slice). ld=N: grey-atmosphere limb darkening with colour, to the power N (1 = physical, more = exaggerated) (default: linear, 40%). hot=N: warm cells N times brighter, cool lanes unchanged (or cool=N times brighter, with spinblur). tcool=K: temperature of the coolest lanes (default 8000; the hot half is unchanged). psfrot=DEG turns the diffraction spikes counter-clockwise."""
import sys,os,time,csv,numpy as np
from PIL import Image
from scipy.fft import fft2,rfft2,irfft2,next_fast_len
from scipy.ndimage import map_coordinates
H=os.path.dirname(os.path.abspath(__file__)); A={k:float(v) for k,v in (x.split('=') for x in sys.argv[2:])}; o=lambda k,d:A.get(k,d); t0=time.time()
AS=206264.806; q_=np.radians; HT=int(o('ht',720)); WT=HT*16//9; PSF='hst'; PROT=o('psfrot',30); PSZ=1.; PGAIN=o('psfgain',.25); SEED=3
src=open(H+'/camera_functions.py').read(); cut=lambda a,b:src[src.index(a):src.index(b,src.index(a))]
exec(cut('def bbrgb','# --- catalogue stars')); KS=None; HT0,WT0=HT,WT; PAD=int(HT0*.45)//4*4; exec(cut('def pupil_kernels','tag=f'))
AU=1.495978707e8; M4,m4=4*15.1164,4*.37*1.476625; Lbh_wd=1.3551*AU; rho=o('wd',7)*60/AS; Lw=13506.9/np.tan(rho); L=Lbh_wd+Lw       # km
k=o('fov',20)*60/AS/HT0; HT,WT=HT0+2*PAD,WT0+2*PAD; PSZ=HT0/HT; rot=q_(o('rot',12)); b=np.array([o('x',5),o('y',0)])*60/AS; w=b-o('sep',16)*60/AS*np.array([np.cos(rot),np.sin(rot)])     # BH and WD true directions (rad)
def alpha(t):                                             # total deflection seen at image position t (...,2)
    d=t-w; aw=m4/Lw*d/np.maximum((d*d).sum(-1),1e-14)[...,None]; D=(t-b)*L-(L-Lw)*aw; return aw+M4*D/np.maximum((D*D).sum(-1),1e-3)[...,None]
beta=lambda t:t-alpha(t)
def jac(t,h=2e-9): J=np.stack([(beta(t+h*np.eye(2)[i])-beta(t-h*np.eye(2)[i]))/2/h for i in(0,1)],-1); return J
bv=b.copy()
for _ in range(50): d=bv-w; bv=b+(L-Lw)/L*m4/Lw*d/(d@d)   # where the BH itself appears (shifted by the WD)
tE=np.sqrt(M4/L)
def images(s):                                            # all images of point source s: Newton from many seeds
    a=np.arange(24)*np.pi/12; sd=[bv+tE*r*np.stack([np.cos(a),np.sin(a)],1) for r in(.6,.9,1.,1.1,1.6)]; d=s-bv; n=max(np.hypot(*d),1e-12); sd.append(np.array([s,s+d/n*tE**2/n,bv-d/n*tE**2/n])); t=np.concatenate(sd)
    for _ in range(60): st=np.linalg.solve(jac(t),(s-beta(t))[...,None])[...,0]; m=np.hypot(*st.T); t=t+st*np.minimum(1,.15*tE/np.maximum(m,1e-15))[:,None]
    ok=(np.hypot(*(beta(t)-s).T)<1e-11)&(np.hypot(*(t-w).T)>rho); out=[]
    for x in t[ok]:
        if all(np.hypot(*(x-y))>1e-8 for y in out): out.append(x)
    return np.array(out).reshape(-1,2)
# source position for exact alignment: centre of the caustic = source that maps to the BH when only the smooth WD deflection acts
d=bv-w; s0=bv-m4/Lw*d/(d@d); ofs=o('off',0)/AS; s=s0+ofs*np.array([np.cos(q_(o('ang',35))),np.sin(q_(o('ang',35)))])
AP=(k*AS)**2; F=lambda m:10**(-.4*(m-(19.3-2.5*np.log10(AP)))); I=np.zeros((HT,WT,3),'f4')
def splat(t,f):
    for (X,Y),c in zip(t,f):
        x,y=X/k+WT/2-.5,HT/2-Y/k-.5; i,j=int(np.floor(x)),int(np.floor(y)); u,v=x-i,y-j
        if 0<=i<WT-1 and 0<=j<HT-1: I[j:j+2,i:i+2]+=(np.outer([1-v,v],[1-u,u])[...,None]*c).astype('f4')
im=images(s); mu=1/abs(np.linalg.det(jac(im))); g=(m4/Lw)/(d@d)
print(f'camera-WD {Lw/1e6:.3f} M km, camera-BH {L/AU:.4f} AU; Einstein radius {tE*AS:.1f}", BH shadow {2*27**.5*15.1164/L*AS:.2f}" wide; WD shear {g:.4f}')
if len(im): print('Rigel point images:',len(im),'at radius',(np.hypot(*(im-bv).T)*AS).round(1),'magnified',mu.round(1),'total mag %.2f'%(-.36-2.5*np.log10(mu.sum())))
if ofs<6/AS:                                              # near alignment: Rigel as a disc (radius 1.75 mas), arc or ring traced in azimuth
    rs=1.75e-3/AS; N=24000; a=(np.arange(N)+.5)/N*2*np.pi; er=np.stack([np.cos(a),np.sin(a)],1); et=np.stack([-er[:,1],er[:,0]],1); rr=np.full(N,tE)
    for _ in range(8): f0=((beta(bv+rr[:,None]*er)-s)*er).sum(1); sl=(((beta(bv+(rr+1e-8)[:,None]*er)-s)*er).sum(1)-f0)/1e-8; rr=rr-f0/sl
    dt=((beta(bv+rr[:,None]*er)-s)*et).sum(1); hw=np.sqrt(np.maximum(rs**2-dt**2,0))/abs(sl); fl=2*hw*rr*(2*np.pi/N)/(np.pi*rs**2); u_=fl>0
    print('extended Rigel: magnified %.0f, magnitude %.1f, fraction of the ring lit %.2f; caustic half-size %.2f mas'%(fl.sum(),-.36-2.5*np.log10(fl.sum()),u_.mean(),abs(dt).max()*AS*1e3)); splat((bv+rr[:,None]*er)[u_],fl[u_][:,None]*F(-.36)*bbrgb(12100.))
else: splat(im,mu[:,None]*F(-.36)*bbrgb(12100.))
IR=I.max()
# backdrop stars
G=[r for r in csv.DictReader(open(H+'/assets/gaia_near_rigel.csv')) if r['bp_rp']]; ra,de,gm,c=[np.array([float(r[x]) for r in G]) for x in('ra','dec','phot_g_mean_mag','bp_rp')]
P=np.stack([-(ra-78.634467)*np.cos(q_(de)),de+8.201638],1)*np.pi/180+s0; ok=(np.hypot(*(P-s0).T)>20/AS)&(gm>3); P,gm,c=P[ok],gm[ok],np.clip(c[ok],-.3,3.5); T=5040/(.5+.55*np.clip(c,-.2,3)); fx=F(gm)[:,None]*bbrgb(T)*o('stars',100)
near=np.hypot(*(P-s0).T)<4*tE; t=P.copy()
for _ in range(200): t=t+.6*(P-beta(t))
v=(np.hypot(*(beta(t)-P).T)<1e-9)&~near&(np.hypot(*(t-w).T)>rho); splat(t[v],fx[v]/abs(np.linalg.det(jac(t[v])))[:,None]); n=v.sum()
for p,f in zip(P[near],fx[near]): x=images(p); splat(x,f/abs(np.linalg.det(jac(x)))[:,None]); n+=len(x)
print('backdrop star images',n,'%.1fs'%(time.time()-t0))
E_=o('peak',0)/IR/.315 if 'peak' in A else o('E',2e-6)
NEB=o('neb',0)                                            # procedural nebula behind the lenses, surface brightness conserved: value at pixel t = nebula(beta(t)), 3x3 samples
if NEB:
    from wd_granulation import nebula
    for h0 in range(0,HT,120):
        n_=min(120,HT-h0); yy=(HT/2-(h0+(np.arange(n_*3)+.5)/3))*k; xx=((np.arange(WT*3)+.5)/3-WT/2)*k; t=np.stack(np.broadcast_arrays(xx[None],yy[:,None]),-1); p=(beta(t)-s0)*AS/60
        d_,h_=nebula(p[...,0],p[...,1]); d_=d_*(np.hypot(*np.moveaxis(t-w,-1,0))>rho); c_=d_[...,None]*(np.array([.42,.66,1.25])*(1-h_[...,None])+np.array([1.15,.62,.62])*h_[...,None])
        I[h0:h0+n_]+=(c_.reshape(n_,3,WT,3,3).mean((1,3))*NEB/E_).astype('f4')
# WD disc: linear limb darkening 0.4, 8600 K, 4x4 antialiasing
disc=np.zeros((HT,WT),'f4')
for h0 in range(0,HT,60):                                   # strips keep 4K within memory
    n_=min(60,HT-h0); X=np.arange(WT*4,dtype='f4')[None]; Y=(h0*4+np.arange(n_*4,dtype='f4'))[:,None]; r2=(((X+.5)/4-WT/2)*k-w[0])**2+((HT/2-(Y+.5)/4)*k-w[1])**2; q=1-r2/rho**2; disc[h0:h0+n_]=np.where(q>0,1-.4*(1-np.sqrt(np.maximum(q,0))),0).reshape(n_,4,WT,4).mean((1,3))
LW=o('wdL',1.6)
I0=I.copy() if 'wdview' in A else None
GR=o('gran',0); TEX=([x[4:] for x in sys.argv if x.startswith('tex=')] or ['procedural'])[-1]   # tex=hinode: the old tiled solar image
if GR:
    from wd_granulation import granulation
    tex=np.asarray(Image.open(H+'/assets/wd_granulation.png')).astype('f4')/255; TT=np.linspace(8000,9000,256); TC=o('tcool',8000); TT=np.where(TT<8500,8500-(8500-TT)*(8500-TC)/500,TT); wl=np.arange(400,701,5.)[None]; vis=np.exp(-.5*((wl-555)/42)**2); lum=(vis/wl**5/(np.exp(1.4388e7/wl/TT[:,None])-1)).sum(1); lum/=lum[124]; lum=np.where((lum<1)&(TC!=8000),lum**o('tcon',1),np.maximum(1+(lum-1)*o('tcon',1),.05)); hv=np.clip((np.linspace(0,1,256)-.15)/.4,0,1); lum=lum*(1+((o('hot',1) if 'spinblur' not in A else 1)-1)*hv*hv*(3-2*hv)); LUT=(bbrgb(TT)*lum[:,None]).astype('f4')
    # ld=1: grey-atmosphere limb darkening at Teff 8600 K: light at angle mu comes from depth tau=mu, T^4=3/4 Teff^4 (tau+2/3); edge dimmer and redder
    TM=8600*(.75*(np.linspace(0,1,1001)+2/3))**.25; vm=(vis/wl**5/(np.exp(1.4388e7/wl/TM[:,None])-1)).sum(1); LDT=(bbrgb(TM)/bbrgb(TM[-1:])*(vm/vm[-1])[:,None]).astype('f4')**max(o('ld',1),1e-3)
    if 'ld' in A: print('limb darkening: brightness vs centre at mu 0, .2, .5:',((vm/vm[-1])**o('ld',1))[[0,200,500]].round(2),' edge colour R/B %.2f x centre'%(LDT[0,0]/LDT[0,2]))
    acc=np.zeros((HT,WT,3),'f4'); ys=(HT/2-(np.arange(HT*4)+.5)/4)*k-w[1]; xs=((np.arange(WT*4)+.5)/4-WT/2)*k-w[0]
    for h0 in range(0,HT,60):                                # strips; surface position = great-circle distance from the disc centre
        yy=ys[h0*4:(h0+60)*4,None]/rho; rr=np.hypot(xs[None]/rho,yy); q=rr<1
        if not q.any(): continue
        z=np.sqrt(np.maximum(1-rr**2,0)); f_=np.arcsin(np.minimum(rr,1))/np.maximum(rr,1e-9)*13506.9*38/GR; f0=13506.9*38/GR*np.pi/2*w/np.hypot(*w)      # texture centred on the visible limb
        if 'spinblur' in A:                                 # whole sphere of cells, blurred over spinblur degrees of rotation, axis as for spin=/spinroll=
            if 'SM' not in globals():
                from wd_granulation import sphere_map; SM=sphere_map(13506.9/GR*38/56,o('spinblur',0),LUT,hot=o('hot',1),cool=o('cool',1)); e_,sr=q_(o('spin',0)),rot+q_(o('spinroll',0)); a3=np.array([-np.sin(sr)*np.cos(e_),np.cos(sr)*np.cos(e_),np.sin(e_)]); e1=np.array([np.cos(sr),np.sin(sr),0]); e2=np.cross(a3,e1); print('sphere map',SM.shape,'%.0fs'%(time.time()-t0))
            sx_,sy_=xs[None]/rho,yy; la_=np.arcsin(np.clip(sx_*a3[0]+sy_*a3[1]+z*a3[2],-1,1)); lo_=np.arctan2(sx_*e2[0]+sy_*e2[1]+z*e2[2],sx_*e1[0]+sy_*e1[1]+z*e1[2])%(2*np.pi)
            sc_=[np.clip((la_/np.pi+.5)*SM.shape[0]-.5,0,SM.shape[0]-1),lo_/(2*np.pi)*SM.shape[1]-.5]; tx_=np.stack([map_coordinates(SM[...,c3],sc_,order=1,mode='grid-wrap') for c3 in range(3)],-1); val=np.zeros_like(la_)
        elif 'spin' in A:                                     # spinning WD: 1D slice of the texture, a function of WD latitude only
            sr=rot+q_(o('spinroll',0)); ax=np.array([-np.sin(sr),np.cos(sr)]); sl_=lambda lat_:granulation(np.full(1,7.3),13506.9/GR*38/56*lat_)
            pl=lambda e_,a_x:np.arcsin(np.clip(((xs[None]*a_x[0]+yy*rho*a_x[1])/rho)*np.cos(e_)+z*np.sin(e_),-1,1))
            if o('spinavg',0):                              # axis fixed in space, camera orbiting: average over the axis direction going once round the orbit normal
                if h0==0 or 'GT' not in globals(): ep=np.arccos(np.cos(q_(o('spin',0)))*np.cos(q_(o('spinroll',0)))); GB=np.linspace(-np.pi/2,np.pi/2,12001); ph=(np.arange(720)+.5)*np.pi/720; GT=sum(sl_(np.arcsin(np.clip(np.cos(ep)*np.sin(GB)+np.sin(ep)*np.cos(GB)*np.cos(p_),-1,1))) for p_ in ph)/len(ph)
                val=np.interp(pl(0.,np.array([-np.sin(rot),np.cos(rot)])),GB,GT)
            else: val=sl_(pl(q_(o('spin',0)),ax))
        else: val=map_coordinates(tex,[(-(yy*f_)-f0[1]+tex.shape[0]/2),(xs[None]/rho*f_)+f0[0]+tex.shape[1]/2],order=1,mode='mirror') if TEX=='hinode' else granulation((xs[None]/rho*f_+f0[0])/56,(yy*f_+f0[1])/56)
        c_=(tx_ if 'spinblur' in A else LUT[np.clip((val*255).astype(int),0,255)])*(np.where(q,1-.4*(1-z),0)[...,None] if o('ld',1)==0 or 'ld' not in A else np.where(q[...,None],LDT[np.clip((z*1000).astype(int),0,1000)],0))
        n_=c_.shape[0]//4; acc[h0:h0+n_]=c_.reshape(n_,4,WT,4,3).mean((1,3))
    if 'wdblue' in A: m_=np.exp(o('wdblue',0)*np.array([-1.,-.15,1.])); acc=acc*(m_/(m_@np.array([.2126,.7152,.0722]))).astype('f4')
    I+=(acc*LW/E_).astype('f4')
else: I+=(disc[...,None]*LW/E_*bbrgb(8600.)[0]).astype('f4')
real=10**(.4*(12.2+19.3)); print('WD dimmed %.1e x relative to Rigel'%(real/(LW/E_)))
if 'wdview' in A:                                         # WD as its own layer: disc at wdview, glare from wdL capped at the disc level so the limb stays clean
    LR=bloom(I0)*E_; W=bloom(I-I0)*E_; cv=np.where(disc>0,np.minimum(disc/.6,1),0)[...,None]; vw=o('wdview',1); L_=LR+cv*W*vw/LW+(1-cv)*np.minimum(W,vw*.55)
    L_=L_[PAD:PAD+HT0,PAD:PAD+WT0]
else:                                                     # same convolution as bloom(), but only the visible crop is kept free of wrap-around: far smaller FFTs
    kf=f'{H}/cache/psf_{PSF}_{HT}'+(f'_rot{PROT:g}' if PROT else '')+(f'_size{PSZ:g}' if PSZ!=1 else '')+'.npy'
    if not os.path.exists(kf): np.save(kf,np.stack(pupil_kernels()))
    KS=np.load(kf,mmap_mode='r'); M=KS.shape[1]; c=M//2; sy,sx=next_fast_len(HT+c-PAD+1,True),next_fast_len(WT+c-PAD+1,True)
    y=((np.arange(M)-c)/(PSZ*HT/600)).astype('f4'); wg_=np.hypot(y[:,None],y[None]); wg_-=2; np.clip(wg_,0,1,out=wg_); wg_*=PGAIN-1; wg_+=1; L_=np.empty((HT0,WT0,3),'f4'); print('PSF ready %.0fs'%(time.time()-t0))
    def wrap(a):                                          # fold onto the FFT grid
        z=np.zeros((sy,sx),'f4')
        for p in range(0,a.shape[0],sy):
            for q_1 in range(0,a.shape[1],sx): b_=a[p:p+sy,q_1:q_1+sx]; z[:b_.shape[0],:b_.shape[1]]+=b_
        return z
    for ch in range(3): Z=rfft2(wrap(I[...,ch]),workers=4); Z*=rfft2(wrap(KS[ch].astype('f4')*wg_),workers=4); L_[...,ch]=irfft2(Z,(sy,sx),workers=4)[c+PAD:c+PAD+HT0,c+PAD:c+PAD+WT0]; del Z
    L_=np.maximum(L_,0)*E_
HT,WT=HT0,WT0; print('Rigel image peak L %.0f, E %.6g'%(L_.max(),E_)); develop(L_,sys.argv[1],shad=o('shadows',10))
