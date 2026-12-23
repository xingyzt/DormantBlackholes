"""Long exposure over one full BH21 orbit: camera co-rotates with the WD-BH line, so WD and BH stay put and every star crosses at constant angle from the orbital plane.
Lensing conserves surface brightness, so no star is traced: pixel value = S(lat(beta(pixel))), S = 1D sum of stars over angle from the orbital plane. Star trails are the contour lines of the lens map.
Eccentricity (BH distance +-3%): stars are grouped by the BH-WD distance at the moment they pass (bins=16), each group with its own lens. Speed variation along the orbit is included in the brightness.
  python3 bh21_trails.py OUT.png [options of bh21_rigel.py: wd sep fov x y rot wdL gran tcon tcool psfgain psfrot shadows ht] E=EXPOSURE gmax=FAINTEST cat=FILE_IN_ASSETS check=1 frac=0.3 (part of the orbit) mid=LON lucky=LON miss=ARCSEC fade=DAYS (afterglow exp(-age/DAYS)) head=ARCMIN spitzer=LEVEL pow=CONTRAST sat=SATURATION cx= cy= (galactic-centre photo behind) mag=N (Spitzer towards magenta, 0.2 = slight) arclat=ARCSEC archead=ARCMIN (slide the trail at that latitude so its bright end is there) spblue=N (Spitzer towards blue) wdblue=N (WD bluer) lcol=BP-RP (lucky star colour, larger = redder) lgain=N (star made N times brighter) bg=N bgblue=N (the other stars: brightness, shift to blue)
Stars: assets/gaia_trail_stars.csv (gaia_trail_stars.py; Gaia DR3 as seen from BH21). WD-BH offset lies in the orbital plane."""
import os,sys
CAT=([x[4:] for x in sys.argv if x.startswith('cat=')] or ['gaia_trail_stars.csv'])[-1]; sys.argv=[x for x in sys.argv if not x.startswith('cat=')]
from concurrent.futures import ThreadPoolExecutor
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'bh21_rigel.py')).read(); a_,b_=src.index('im=images(s)'),src.index('# WD disc'); HEAD,TAIL=src[:a_],src[b_:]; exec(HEAD)
T_=np.genfromtxt(H+'/assets/'+CAT,delimiter=',',names=True); T_=T_[T_['G_from_BH21']<o('gmax',99)]; lon,lat,G_,c_=[T_[x] for x in T_.dtype.names]
if o('lucky',0):                                          # tilt the orbit by a few arcmin so that the star nearest to longitude lucky= (brightest within 0.2 deg of it, |lat|<0.3 deg) passes b=ARCSEC from the BH centre
    c1=np.where((abs((lon-o('lucky',0)+180)%360-180)<.2)&(abs(lat)<.3))[0]; i1=c1[np.argmin(G_[c1])]; dl=lat[i1]-o('miss',.05)/3600; lat=lat-dl*np.cos(q_(lon-lon[i1])); print('lucky star: lon %.3f G %.2f bp-rp %.2f, orbit tilted by %.2f arcmin, passes %.3f arcsec from the BH'%(lon[i1],G_[i1],c_[i1],dl*60,lat[i1]*3600))
    ID=(lon[i1],G_[i1])
    if 'lcol' in A: c_=c_.copy(); c_[i1]=o('lcol',0)
    if 'lgain' in A: G_=G_.copy(); G_[i1]-=2.5*np.log10(o('lgain',1)); ID=(lon[i1],G_[i1])
FADE=o('fade',0)                                         # afterglow: picture taken now, light from earlier fades as exp(-age/FADE days); 'now' = lucky star HEAD arcmin past the BH
if FADE:
    C_=o('lucky',0)+o('head',1.5)/60 if 'i1' not in globals() else lon[i1]+o('head',1.5)/60; TAU=FADE*360/172.779*(1+.0296875*np.cos(q_(C_+180-47.4663)))**2/(1-.0296875**2)**1.5      # degrees the view turns in FADE days
    dc=(lon-C_+180)%360-180; a1=(dc>-12)&(dc<1.5); dc=dc[a1]; lon,lat,G_,c_=lon[a1],lat[a1],G_[a1],c_[a1]
elif o('frac',1)<1: dc=(lon-o('mid',o('lucky',180))+180)%360-180; a1=abs(dc)<180*o('frac',1)+1.5; dc=dc[a1]; lon,lat,G_,c_=lon[a1],lat[a1],G_[a1],c_[a1]      # part of the orbit only, centred on longitude mid= (default: the lucky star)
nu=q_(lon+180-47.4663); ec=.0296875; r_=1.33393*(1-ec**2)/(1+ec*np.cos(nu)); wt=(1-ec**2)**1.5/(1+ec*np.cos(nu))**2                   # BH-WD distance and dwell time when the star passes behind the BH
Tk=5040/(.5+.55*np.clip(np.clip(c_,-.3,3.5),-.2,3)); fl=10**(-.4*(G_-19.3))[:,None]*bbrgb(Tk)*wt[:,None]/AS**2/(2*np.pi)              # orbit-averaged line density per rad of latitude
if 'bg' in A or 'bgblue' in A:                            # all stars except the lucky one: brightness x bg=, colour shifted to blue by bgblue= at constant luminance (artistic)
    m=np.exp(o('bgblue',0)*np.array([-1.,0,1.])); m=m*o('bg',1)/(m@np.array([.2126,.7152,.0722])); lk=(lon==ID[0])&(G_==ID[1]) if o('lucky',0) else np.zeros(len(lon),bool); print('background stars tinted:',(~lk).sum(),'lucky kept:',lk.sum()); fl=np.where(lk[:,None],fl,fl*m)
if FADE and 'archead' in A:                              # artistic: slide one star (brightest within 3 arcsec of latitude arclat=) along its line so that the bright end of its trail is archead= arcmin right of the BH; same fade as all others
    q=np.where((abs(lat*3600-o('arclat',19))<3)&(dc<4/60))[0]; ia=q[np.argmax(fl[q].sum(1))]; print('moved star: lat %.1f arcsec G %.2f, bright end %.2f -> %.2f arcmin right of the BH'%(lat[ia]*3600,G_[ia],-dc[ia]*60,o('archead',0)))
    fl[ia]*=np.exp((-o('archead',0)/60-dc[ia])/TAU); dc=dc.copy(); dc[ia]=-o('archead',0)/60
PART=o('frac',1)<1 or FADE>0; HW=180*o('frac',1)
if FADE: fl=fl*np.exp(np.minimum(dc,1.5)/TAU)[:,None]; print('fade: e-folding %.3f deg = %.1f arcmin'%(TAU,TAU*60))
EDGE=(dc>-1.5) if FADE else (abs(dc)>HW-1.5) if PART else np.zeros(len(lat),bool)      # part of an orbit: stars within 1.5 deg of either end of the arc start or stop inside the picture
NB=int(o('bins',16)); ed=np.linspace(r_.min(),r_.max()*1.000001,NB+1); ib=np.digitize(r_,ed)-1; pp=np.array([-np.sin(rot),np.cos(rot)]); SS_=int(o('sub',2)); B_=q_(lat); WL=B_.max()
bins=[]
for j in range(NB):
    m=(ib==j)&~EDGE; me=(ib==j)&EDGE
    if (ib==j).any(): i_=np.argsort(B_[m]); cs=np.concatenate([np.zeros((1,3)),np.cumsum(fl[m][i_],0)]); bins.append((r_[m].mean()*AU+Lw,B_[m][i_],cs,cs[-1]/(2*WL)))
    if (ib==j).any(): i_=np.argsort(B_[me]); bins[-1]=(r_[ib==j].mean()*AU+Lw,)+bins[-1][1:]+((B_[me][i_],q_(dc[me][i_]) if PART else None,fl[me][i_]),)
def lat_of(t,LL,al_=None):                                          # latitude of the light ray seen at t, BH at distance LL
    d=t-w; aw=m4/Lw*d/np.maximum((d*d).sum(-1),1e-14)[...,None]; D=(t-b)*LL-(LL-Lw)*aw; al=aw+M4*D/np.maximum((D*D).sum(-1),1e-3)[...,None]; return (t-al-b)@(pp if al_ is None else al_)
def strip(h0,HS=48):
    n=min(HS,HT-h0); yy=(HT/2-(h0+(np.arange(n*SS_)+.5)/SS_))*k; xx=((np.arange(WT*SS_)+.5)/SS_-WT/2)*k; t=np.stack(np.broadcast_arrays(xx[None],yy[:,None]),-1); e=k/SS_/2; acc=0
    for LL,bs,cs,mean,(be,de,fe) in bins:
        v=lat_of(t,LL); hx=abs(lat_of(t+[e,0],LL)-lat_of(t-[e,0],LL)); hy=abs(lat_of(t+[0,e],LL)-lat_of(t-[0,e],LL)); h=np.maximum((hx+hy)/2,1e-13)      # latitude range covered by the sub-pixel
        lo,hi=v-h,v+h; s_=(cs[np.searchsorted(bs,hi)]-cs[np.searchsorted(bs,lo)]+(np.maximum(hi-WL,0)-np.maximum(lo-WL,0)-np.maximum(-WL-hi,0)+np.maximum(-WL-lo,0))[...,None]*mean)/(2*h)[...,None]      # beyond the catalogue strip: mean density
        if len(be):                                       # edge stars one by one: a star at dc degrees from mid-arc is seen at offset u while the camera is at dc+u (frame right = decreasing longitude), lit only if that lies inside the exposure
            i0,i1=np.searchsorted(be,lo).ravel(),np.searchsorted(be,hi).ravel(); cn=i1-i0; pz=np.where(cn>0)[0]
            if len(pz):
                cn=cn[pz]; px=np.repeat(pz,cn); st=np.repeat(i0[pz]-np.concatenate([[0],np.cumsum(cn)[:-1]]),cn)+np.arange(cn.sum()); u=np.clip(lat_of(t,LL,np.array([np.cos(rot),np.sin(rot)])).ravel()[px],-q_(1.5),q_(1.5)); on=(de[st]+u<=0) if FADE else abs(de[st]+u)<q_(HW)
                s_=s_.reshape(-1,3); np.add.at(s_,px[on],fe[st[on]]/(2*h.ravel()[px[on]])[:,None]); s_=s_.reshape(v.shape+(3,))
        if FADE: s_=s_*np.exp(np.clip(lat_of(t,LL,np.array([np.cos(rot),np.sin(rot)])),-q_(1.5),q_(1.5))/q_(TAU))[...,None]
        acc=acc+s_
    acc=acc*(np.hypot(*np.moveaxis(t-w,-1,0))>rho)[...,None]; return h0,acc.reshape(n,SS_,WT,SS_,3).mean((1,3))
import hashlib
CF=H+'/cache/trails_%s.npy'%hashlib.md5(repr((HT,WT,k,rot,tuple(b),tuple(w),rho,NB,SS_,'ends',FADE,o('head',1.5),o('mid',o('lucky',180)),HW,len(lat),fl.sum(),(lat*fl[:,0]).sum())).encode()).hexdigest()[:10]      # trail map kept between runs: only exposure, glare and WD settings changed -> reused
if os.path.exists(CF): I=np.load(CF)
else:
    with ThreadPoolExecutor(4) as ex:
        for h0,s_ in ex.map(strip,range(0,HT,48)): I[h0:h0+len(s_)]=s_
    if os.path.isdir(os.path.dirname(CF)): np.save(CF,I)
print('stars',len(lat),'groups',len(bins),'Einstein radius %.1f-%.1f arcsec'%tuple(np.sqrt(M4/np.array([bins[-1][0],bins[0][0]]))*AS),'trails done %.1fs'%(time.time()-t0)); c0=I[PAD:PAD+HT0,PAD:PAD+WT0].mean(2); print('level percentiles 50/90/99/99.9:',np.percentile(c0[c0>0],[50,90,99,99.9]))
if o('check',0):                                           # brute force: move single stars along their line in small steps, solve for all images, add up the light
    N_=int(o('check',0))
    for b0 in (20/AS,-70/AS,150/AS):
        bins=[(L,np.array([b0]),np.array([[0,0,0],[1,1,1.]]),0.,([],0,0))]; J=np.zeros((HT,WT))
        for h0 in range(0,HT,48): r=strip(h0)[1]; J[h0:h0+len(r)]=r[...,0]
        K=np.zeros((HT,WT)); q1=np.array([np.cos(rot),np.sin(rot)]); xs_=np.linspace(-1500,1500,N_)/AS; dx=xs_[1]-xs_[0]
        for x_ in xs_:
            x0=images(b+x_*q1+b0*pp); mg=1/abs(np.linalg.det(jac(x0))) if len(x0) else []
            for (X_,Y_),g_ in zip(x0,mg):
                i,j=int(np.floor(X_/k+WT/2)),int(np.floor(HT/2-Y_/k))
                if 0<=i<WT and 0<=j<HT: K[j,i]+=g_*dx/k**2
        ring=np.hypot((np.arange(WT)+.5-WT/2)*k-bv[0],((HT/2-np.arange(HT)-.5)*k-bv[1])[:,None])*AS; print('line at %+.0f arcsec: light by radius from BH (contour / brute force)'%(b0*AS),[(q,'%.3g/%.3g'%(J[(ring>q[0])&(ring<q[1])].sum(),K[(ring>q[0])&(ring<q[1])].sum())) for q in((20,60),(60,112),(112,150),(150,190))])
    sys.exit()
E_=o('E',1.)
def tint(e): m=np.exp(np.asarray(e)); return (m/(m@np.array([.2126,.7152,.0722]))).astype('f4')      # colour shift at constant luminance
if o('spitzer',0):                                         # backdrop: Spitzer galactic-centre photo at level spitzer=, same fade and same lens (artistic: not the sky behind these stars)
    from spitzer_sky import smeared
    ST,PS=smeared(TAU if FADE else 360*o('frac',1),o('cx',3566),o('cy',2697),o('pow',2.),o('sat',1.)); q1=np.array([np.cos(rot),np.sin(rot)]); NY,NX=ST.shape[:2]; LL=bins[len(bins)//2][0]
    for h0 in range(0,HT,96):
        n=min(96,HT-h0); yy=(HT/2-(h0+(np.arange(n*2)+.5)/2))*k; xx=((np.arange(WT*2)+.5)/2-WT/2)*k; t=np.stack(np.broadcast_arrays(xx[None],yy[:,None]),-1); x_=(lat_of(t,LL,q1)*AS-o('head',1.5)*60)/PS+NX//2; y_=lat_of(t,LL)*AS/PS+NY//2
        I[h0:h0+n]+=(np.stack([map_coordinates(ST[...,c],[np.clip(y_,0,NY-1),np.clip(x_,0,NX-1)],order=1) for c in range(3)],-1)*(np.hypot(*np.moveaxis(t-w,-1,0))>rho)[...,None]).reshape(n,2,WT,2,3).mean((1,3)).astype('f4')*o('spitzer',0)/E_*tint(o('mag',0)*np.array([.35,-1.,1.])+o('spblue',0)*np.array([-1.,0,1.]))
    print('Spitzer backdrop added %.0fs'%(time.time()-t0))
s_=TAIL.replace('relative to Rigel','relative to the stars').replace('Rigel image peak','peak'); exec(s_)
