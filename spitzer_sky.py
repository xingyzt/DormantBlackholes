"""smeared(tau_deg, cx, cy, pow, sat): contrast acts on brightness only (hue kept), sat = colour saturation. Spitzer galactic-centre photo (Courtesy NASA/JPL-Caltech) resampled with x = direction the stars move, y = orbit north, smeared with exp(-age); returns strip, arcsec per sample. (cx,cy) = photo pixel at the strip centre."""
import os,sys,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.signal import lfilter
H=os.path.dirname(os.path.abspath(__file__)); Image.MAX_IMAGE_PIXELS=None
def smeared(tau,cx=3566,cy=2697,pw=1.,sat=1.,ang=-142.6,NX=9000,NY=3600):
    ph=np.asarray(Image.open(H+'/assets/spitzer_gc_PIA03654.jpg').convert('RGB')).astype('f4')/255; ph=np.where(ph<.04045,ph/12.92,((ph+.055)/1.055)**2.4).astype('f4'); lu=(ph@np.array([.2126,.7152,.0722],'f4'))[...,None]; ph=np.maximum(lu+(ph-lu)*sat,0)*lu**(pw-1); PS=7200/ph.shape[1]; c,s=np.cos(np.radians(ang)),np.sin(np.radians(ang))
    X=(np.arange(NX)-NX//2).astype('f4')[None]; Y=(np.arange(NY)-NY//2).astype('f4')[:,None]; SX=cx+X*c-Y*s; SY=cy-(X*s+Y*c); mk=((SX>=0)&(SX<=ph.shape[1]-1)&(SY>=0)&(SY<=ph.shape[0]-1)).astype('f4')
    r=np.exp(-PS/3600/tau); f=lambda a:lfilter([1-r],[1,-r],a[:,::-1],axis=1)[:,::-1]; m=np.maximum(f(mk),1e-3)
    return np.stack([f(map_coordinates(ph[...,i],[SY,SX],order=1,mode='constant'))/m for i in range(3)],-1).astype('f4'),PS
