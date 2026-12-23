"""Gaia DR3 stars (G<12.5) within W deg of BH21's orbital plane AS SEEN FROM BH21 (3D positions from parallaxes) -> assets/gaia_trail_stars.csv
Longitude 0 = ascending node on the sky; lat = angle from the orbital plane."""
import os,sys,time,csv,io,urllib.request,urllib.parse,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); W=float(sys.argv[1]) if len(sys.argv)>1 else 1.5; GMAX=float(sys.argv[2]) if len(sys.argv)>2 else 12.5; LON=float(sys.argv[3]) if len(sys.argv)>3 else None; RAD=float(sys.argv[4]) if len(sys.argv)>4 else 3.; OUT=f'/assets/gaia_trail_stars_lon{LON:g}_G{GMAX:g}.csv' if LON is not None else '/assets/gaia_trail_stars.csv'      # optional: W GMAX LON RAD [LAT0 = plane tilted to pass through that latitude at LON] = only within RAD deg of longitude LON
R=np.radians
def frame():
    a,d=R(32.148160428),R(-37.37584653); los=np.array([np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)]); E=np.array([-np.sin(a),np.cos(a),0]); N=np.cross(los,E)
    inc,Om=R(160.2099),R(58.8943); x=np.cos(Om)*N+np.sin(Om)*E; y=np.cos(inc)*(-np.sin(Om)*N+np.cos(Om)*E)+np.sin(inc)*los        # Thiele-Innes: x north, y east, z away from us
    return los,x,y,np.cross(x,y)
los,ex,ey,n=frame()
def shifted(lon,lat0):                                     # orbit plane tilted so that it passes through the point now at (lon,lat0); longitudes keep their zero
    a,b=R(lon),R(lat0); c=np.cos(a)*ex+np.sin(a)*ey; t=-np.sin(a)*ex+np.cos(a)*ey; s=np.cos(b)*c+np.sin(b)*n; return los,np.cos(a)*s-np.sin(a)*t,np.sin(a)*s+np.cos(a)*t,np.cos(b)*n-np.sin(b)*c
LAT0=float(sys.argv[5]) if len(sys.argv)>5 else 0.
if LAT0: los,ex,ey,n=shifted(LON,LAT0); OUT=OUT.replace('.csv',f'_lat{LAT0:g}.csv')
D=1000/5.0186
if __name__=='__main__':
    f=lambda v:f"({v[0]:.9f}*COS(RADIANS(dec))*COS(RADIANS(ra))+{v[1]:.9f}*COS(RADIANS(dec))*SIN(RADIANS(ra))+{v[2]:.9f}*SIN(RADIANS(dec)))"
    x=f"(parallax*{D/1000:.6f})"
    q=f"SELECT ra,dec,parallax,phot_g_mean_mag,bp_rp FROM gaiadr3.gaia_source WHERE phot_g_mean_mag<{GMAX} AND parallax IS NOT NULL AND ABS({f(n)}-({n@los:.9f})*{x})<{np.sin(R(W)):.9f}*SQRT(1-2*{x}*{f(los)}+{x}*{x})"
    if LON is not None: c=np.cos(R(LON))*ex+np.sin(R(LON))*ey; q+=f" AND ({f(c)}-({c@los:.9f})*{x})>{np.cos(R(RAD)):.9f}*SQRT(1-2*{x}*{f(los)}+{x}*{x})"
    B='https://gea.esac.esa.int/tap-server/tap/async'; U={'User-Agent':'python-tap-client'}
    r=urllib.request.urlopen(urllib.request.Request(B,urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',PHASE='RUN',MAXREC=3000000,QUERY=q)).encode(),U),timeout=60); job=r.geturl(); print('job',job.split('/')[-1],flush=True); t0=time.time()
    while True:
        p=urllib.request.urlopen(urllib.request.Request(job+'/phase',headers=U),timeout=60).read().decode().strip()
        if p in('COMPLETED','ERROR','ABORTED'): break
        time.sleep(5)
    print(p,'%.0f s'%(time.time()-t0)); 
    if p!='COMPLETED': print(urllib.request.urlopen(urllib.request.Request(job+'/error',headers=U),timeout=60).read()[:800]); sys.exit(1)
    t=urllib.request.urlopen(urllib.request.Request(job+'/results/result',headers=U),timeout=300).read().decode(); rows=[r for r in csv.DictReader(io.StringIO(t))]; print('rows returned',len(rows)); assert len(rows) not in (50000,3000000),'row limit hit: list is incomplete'
    g=lambda k:np.array([float(r[k] or 'nan') for r in rows]); ra,de,px,G,c=[g(k) for k in('ra','dec','parallax','phot_g_mean_mag','bp_rp')]
    u=np.stack([np.cos(R(de))*np.cos(R(ra)),np.cos(R(de))*np.sin(R(ra)),np.sin(R(de))],1); s=np.maximum(px,.02)*D/1000; v=u-s[:,None]*los; m=np.linalg.norm(v,axis=1); v/=m[:,None]
    G2=G+5*np.log10(m); lat=np.degrees(np.arcsin(v@n)); lon=np.degrees(np.arctan2(v@ey,v@ex))%360; ok=(abs(lat)<W)
    np.savetxt(H+OUT,np.stack([lon,lat,G2,np.nan_to_num(c,nan=.8)],1)[ok],fmt='%.6f,%.7f,%.3f,%.3f',header='lon_deg,lat_deg,G_from_BH21,bp_rp',comments='')
    print('stars',ok.sum(),'brightest from BH21',np.sort(G2[ok])[:8].round(2),'within 3 arcmin of plane',(abs(lat[ok])<.05).sum())
