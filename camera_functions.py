# Camera model: blackbody colour (bbrgb), telescope diffraction pattern (pupil_kernels), glare (bloom), film-like tone curve and grain (develop).
# Not a module: bh21_rigel.py reads this file as text and executes the two parts below with its own settings. Keep the marker lines.
def bbrgb(T):
    L=np.arange(380,781,5.); g=lambda m,s1,s2:np.exp(-.5*((L-m)/np.where(L<m,s1,s2))**2)
    x=np.stack([1.056*g(599.8,37.9,31.)+.362*g(442.,16.,26.7)-.065*g(501.1,20.4,26.2),.821*g(568.8,46.9,40.5)+.286*g(530.9,16.3,31.1),1.217*g(437.,11.8,36.)+.681*g(459.,26.,13.8)],1)
    X=(1/(L**5*(np.exp(1.4387769e7/(L*np.atleast_1d(T)[:,None]))-1)))@x; c=np.clip((X/X[:,1:2])@np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.2040,1.0570]]).T,0,None); return c/(c@[.2126,.7152,.0722])[:,None]
# --- catalogue stars (marker)
def pupil_kernels(N=6144,q=2.6):                                  # q = FFT samples per lambda/D
    lamD=PSZ*HT/600; Dm=6.5 if PSF=='jwst' else 2.4; dx=Dm*q/N; n=int(.54*Dm/dx)+2; v=(np.arange(-n,n+1)*dx).astype('f4'); X,Y=v[None],v[:,None]; A=np.zeros((2*n+1,)*2,'f4')
    if PSF=='jwst':                                               # 18 segments, 1.32 m flat to flat, flats up/down; 3 struts
        for u in range(-2,3):
            for w in range(-2,3):
                if 0<max(abs(u),abs(w),abs(u+w))<=2: x,y=abs(X-1.5*3**-.5*1.32*u),abs(Y-1.32*(w+u/2)); A[(y<.656)&(x*3**.5/2+y/2<.656)]=1
        for t in np.radians([90,240,300]): A[(abs(X*np.sin(t)-Y*np.cos(t))<.06)&(X*np.cos(t)+Y*np.sin(t)>0)]=0
    else:                                                         # Hubble: 33% central obstruction, 4 vanes 2.6 cm wide on the diagonals, 3 mirror pads
        R_=np.hypot(X,Y); A[(R_<1.2)&(R_>.396)]=1; A[(abs(X-Y)<.0132*2**.5)|(abs(X+Y)<.0132*2**.5)]=0
        for t in np.radians([90,210,330]): A[np.hypot(X-1.07*np.cos(t),Y-1.07*np.sin(t))<.078]=0
    F=np.fft.fftshift(abs(fft2(A,(N,N),workers=4))**2).astype('f4')
    # changing wavelength only rescales the pattern, i.e. shifts r^2 F along ln r: one FFT + a running mean over ln r gives the whole band
    dl=1e-3; nt=6000; lr=np.arange(np.log(.05),np.log(N/2/q*.999),dl); th=np.arange(nt+1)*np.pi/nt; r=np.exp(lr)[:,None]*q; g=map_coordinates(F,[N/2+r*np.sin(th),N/2+r*np.cos(th)],order=1,output='f4')*(r*r).astype('f4'); del F
    cs=np.concatenate([np.zeros((1,nt+1)),np.cumsum(g,0,dtype='f8')]); M=2*int(.8*WT); ks=[]
    def at(x,y,lc):                                               # band-averaged pattern at pixel offsets x,y
        rr=np.maximum(np.hypot(x,y)/lamD,.08); a=((np.arctan2(y,x)+q_(PROT))%np.pi)/np.pi*nt; a=np.broadcast_to(a,rr.shape); L=np.log(rr)-lr[0]; lo,hi=(L-np.log(lc*1.12))/dl,(L-np.log(lc*.88))/dl; lo=np.clip(lo,0,len(lr)-1); hi=np.clip(hi,lo+1,len(lr))
        return ((map_coordinates(cs,[hi,a],order=1,mode='nearest')-map_coordinates(cs,[lo,a],order=1,mode='nearest'))/(hi-lo)/rr**2).astype('f4')
    for lc in(1.2,1.,.82):                                        # red, green, blue bands, 24% wide
        x=np.arange(M)[None]-M//2; K=np.concatenate([at(x,np.arange(j,min(j+256,M))[:,None]-M//2,lc) for j in range(0,M,256)]); c=slice(M//2-40,M//2+41); z=(np.arange(81*6)+.5)/6-40.5; K[c,c]=at(z[None],z[:,None],lc).reshape(81,6,81,6).mean((1,3)); ks.append(K/K.sum())
    return ks
def bloom(img):
    global KS
    if PSF:
        if KS is None:
            kf=f'{H}/assets/psf_{PSF}_{HT}'+(f'_rot{PROT:g}' if PROT else '')+(f'_size{PSZ:g}' if PSZ!=1 else '')+'.npy'
            if os.path.exists(kf): KS=np.load(kf)
            else: KS=np.stack(pupil_kernels()); np.save(kf,KS)
            print(PSF,'PSF',KS[1].shape,'peak pixel %.3f'%KS[1].max(),time.time()-t0)
        M=len(KS[0]); y=(np.arange(M)-M//2)/(PSZ*HT/600); wg_=(1+(PGAIN-1)*np.clip(np.hypot(y[:,None],y[None])-2,0,1)).astype('f4'); s_y,s_x=next_fast_len(HT+M,True),next_fast_len(WT+M,True); c=M//2; out=np.empty_like(img)
        for ch in range(3): out[...,ch]=irfft2(rfft2(img[...,ch],(s_y,s_x),workers=4)*rfft2(KS[ch].astype('f4')*wg_,(s_y,s_x),workers=4),(s_y,s_x),workers=4)[c:c+HT,c:c+WT]
        return np.maximum(out,0)
    s_y,s_x=next_fast_len(HT*2,True),next_fast_len(WT*2,True); y=np.fft.fftfreq(s_y,1/s_y)[:,None]; x=np.fft.fftfreq(s_x,1/s_x)[None]; R2=(x*x+y*y)*(1440/HT)**2; out=np.empty_like(img)
    for ch,lam in enumerate((1.12,1.,.88)):                       # scattering a little wider in red
        core=np.exp(-R2/2/.85**2); a1=(1+R2/(4*lam)**2)**-1.5; a2=(1+R2/(45*lam)**2)**-1.5; K=.86*core/core.sum()+.10*a1/a1.sum()+.04*a2/a2.sum()
        out[...,ch]=irfft2(rfft2(img[...,ch],(s_y,s_x),workers=4)*rfft2(K.astype('f4'),workers=4),(s_y,s_x),workers=4)[:HT,:WT]
    return np.maximum(out,0)
def develop(L,name,seed=SEED,shad=1):
    if shad!=1: y=(L@np.array([.2126,.7152,.0722],'f4'))[...,None]; L=L*(1+(shad-1)/(1+y/.003))
    Y,X=np.mgrid[:HT,:WT]; L=L*(1-.22*(((X-WT/2)**2+(Y-HT/2)**2)/((WT/2)**2+(HT/2)**2)))[...,None]; q=np.random.default_rng(seed); L=np.maximum(L+q.normal(size=L.shape)*np.sqrt(L*.0006+1.5e-6),0)
    y=L@np.array([.2126,.7152,.0722],'f4'); L=L+(y[...,None]-L)*np.clip((y[...,None]-1)/12,0,.85)                 # highlights lose saturation, as on a sensor
    v=np.clip(L*(2.51*L+.03)/(L*(2.43*L+.59)+.14),0,1); Image.fromarray((np.where(v<.0031308,12.92*v,1.055*v**(1/2.4)-.055)*255+q.random(v.shape)*.99).astype('uint8')).save(name); print(name,time.time()-t0)
tag=f''  # (marker)
