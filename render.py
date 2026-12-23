"""Render the BH21 star-trail picture.
  python3 render.py                      720p test, output/star_trails_720p.png
  python3 render.py ht=2160              4K, output/star_trails_2160p.png and a 98% JPG
  python3 render.py out=my.png miss=0.1  any setting below can be overridden as name=value"""
import os,sys,subprocess
H=os.path.dirname(os.path.abspath(__file__))
SETTINGS=dict(
    # --- picture and geometry (arcmin unless noted)
    ht=720,          # height in pixels, 16:9 (720 = test, 2160 = 4K; below 2160 bright thin trails look stepped)
    fov=6.4,         # frame height
    wd=3.6702,       # white dwarf (WD) angular radius; sets the camera-WD distance (12.65 million km)
    sep=6.2,         # WD centre to black hole (BH)
    x=1.6, y=0.4,    # BH position right of / above the frame centre
    # --- stars
    cat='gaia_trail_stars_lon359.4_G16.csv',   # star list in assets/
    lucky=4.428,     # orbital longitude (deg) of the star that passes almost exactly behind the BH
    miss=0.2,        # arcsec by which it misses the BH centre (the orbit plane is tilted by 2.75 arcmin to do this)
    head=4.0,        # how far past the BH the lucky star is at the moment of the picture
    fade=0.083333,   # days: light from t ago counts as exp(-t/fade); 0.0833 = 2 hours
    bg=0.333333,     # brightness of all stars except the lucky one
    lgain=0.022333,  # brightness of the lucky star
    lcol=1.7,        # its colour, Gaia BP-RP (the real star: 0.47; larger = redder)
    archead=2.5,     # the trail over the top of the ring is slid along its line so its bright end is this far right of the BH
    # --- Spitzer backdrop
    spitzer=0.065, pow=1.5, sat=0.35, mag=0.17, spblue=0.25,   # level, contrast, colour saturation, shift to magenta, shift to blue
    # --- white dwarf surface
    wdL=1.5,         # brightness of the disc after exposure (about 1 = just below white)
    ld=2.5,          # limb darkening strength (1 = physical)
    wdblue=0.45,     # shift to blue
    gran=100,        # convection cell size (km)
    tcool=7000, tcon=1.5, hot=3, cool=2,   # coolest cells (K), cell contrast, extra brightness of warm / cool streaks
    spin=20, spinroll=15, spinblur=10,     # spin axis: lean towards camera, turn in the frame, rotation during exposure (deg)
    # --- camera
    E=120,           # exposure
    psfgain=3,       # strength of the glare and diffraction spikes (1 = Hubble pattern as computed)
    psfrot=70,       # their rotation (deg, anticlockwise)
    shadows=1,       # gain in the dark tones (1 = none)
    # --- numerics
    bins=1, sub=3,   # groups of BH distance (1 is enough for a few hours), samples per pixel side
)
def main():
    out=None
    for a in sys.argv[1:]:
        if '=' not in a: sys.exit(__doc__)
        k,v=a.split('=',1)
        if k=='out': out=os.path.abspath(v)
        else: SETTINGS[k]=v
    for d in('cache','output'): os.makedirs(f'{H}/{d}',exist_ok=True)
    out=out or f"{H}/output/star_trails_{SETTINGS['ht']}p.png"
    subprocess.check_call([sys.executable,f'{H}/bh21_trails.py',out]+[f'{k}={v}' for k,v in SETTINGS.items()])
    if int(SETTINGS['ht'])>=2160:
        from PIL import Image
        j=os.path.splitext(out)[0]+'.jpg'; Image.open(out).convert('RGB').save(j,quality=98,subsampling=0,optimize=True); print('saved',j)
if __name__=='__main__': main()
