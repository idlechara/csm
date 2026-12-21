"""Calibrate the phase-coherence threshold and check removal, on JPEG-like inputs."""
import numpy as np, cv2, os, warnings; warnings.simplefilter("ignore")
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage import data, transform
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, 'tools'))
import csm.pipeline as db
rng=np.random.default_rng(1)
import json as _j
if os.environ.get('CFG'): db.DEFAULTS.update(_j.loads(os.environ['CFG']))
cfg=dict(db.DEFAULTS)

def to_jpeg(lin, path, q=92):
    s=db.linear_to_srgb(lin); cv2.imwrite(path,(s[:,:,::-1]*255+0.5).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,q])

def load_lin(path):
    x=cv2.imread(path)[:,:,::-1].astype(np.float32)/255; return db.srgb_to_linear(x)

def analyze_file(path):
    img=cv2.imread(path)[:,:,::-1].astype(np.float32)/255; lin=db.srgb_to_linear(img); H=lin.shape[0]
    planes=[np.ascontiguousarray(lin[:,:,c]) for c in range(3)]
    valids=[(img[:,:,c]>4/255)&(img[:,:,c]<1-2/255) for c in range(3)]
    return db.local_pass(planes,valids,[np.arange(H,dtype=float)]*3,{**cfg,'min_period':9.0},exclude_periods=(8.,16.,4.,8/3))

def noisy(lin, photons=400):
    return (rng.poisson(np.clip(lin,0,1)*photons)/photons + rng.normal(0,0.002,lin.shape)).astype(np.float32)

os.chdir(_ROOT); os.makedirs('out/calib',exist_ok=True)
HAVE_REAL=os.path.exists('real/DSC2137.jpg') and os.path.exists('real/DSC1214.jpg')
if HAVE_REAL:
    gig=load_lin('real/DSC2137.jpg')
    gig_b=load_lin('real/DSC1214.jpg').transpose(1,0,2)
else:   # real JPEGs absent: same frame size, built-in gig-like scene; the real-gig test is skipped
    import synthetic as T
    print("[calib_v2] real/*.jpg missing: fallback scene, real-gig test skipped")
    gig=db.srgb_to_linear(T.fallback_scene()); gig_b=gig
H,W=gig.shape[:2]
# ---- clean scenes (no flicker added). note: real gig frames may contain real flicker -> use other scenes + smoothed gig
clean={}
extra=[('camera',np.stack([data.camera()]*3,-1)),('coins',np.stack([data.coins()]*3,-1)),('motorcycle',data.stereo_motorcycle()[0]),
       ('hubble',data.hubble_deep_field()),('ihc',data.immunohistochemistry()),('retina',data.retina()),('cat',data.cat()),('brick',np.stack([data.brick()]*3,-1)),('grass',np.stack([data.grass()]*3,-1)),('gravel',np.stack([data.gravel()]*3,-1))]
for name,im in [('astronaut',data.astronaut()),('coffee',data.coffee()),('rocket',data.rocket()),('chelsea',data.chelsea())]+extra:
    x=transform.resize(im.astype(np.float32)/255,(H,W),order=1)
    clean[name]=db.srgb_to_linear(x)*0.35
# gig scene with its row-periodic content killed: smooth vertically then re-add fresh noise
g_s=gaussian_filter(gig,(3,0,0))   # NOTE: still contains the real ~22-row flicker; not used as clean
g_s2=gaussian_filter(gig_b,(3,0,0))[:H,:W] if gig_b.shape[0]>=H else None
fp=[]
for name,lin in clean.items():
    p=f'out/calib/clean_{name}.jpg'; to_jpeg(noisy(lin),p)
    lines,_=analyze_file(p)
    for l in lines: fp.append((name,l.period_rows,l.coherence,l.snr,l.z,l.cycles))
print("CLEAN candidates with coherence>0.45 (name, period, coh, snr, z, cycles):")
for t in sorted(fp,key=lambda t:-t[2]):
    if t[2]>0.45: print("   ",t[0],t[1],round(t[2],2),round(t[3],1),t[4],t[5])
# ---- local flicker: one fixture lighting a blob, PWM-like row waveform
def local_flicker(lin, period, amp_stops, centre, radius, chan_w=(1.0,0.45,0.1), duty=0.35):
    y=np.arange(lin.shape[0]); ph=(y/period+rng.uniform())%1
    wave=np.where(ph<duty,1/duty,0.0); wave=gaussian_filter1d(wave,period*0.12,mode='wrap'); wave=np.log(wave/wave.mean()+1e-3)
    wave=wave/(wave.max()-wave.min())*amp_stops*np.log(2)          # log gain p2p = amp_stops
    yy,xx=np.mgrid[:lin.shape[0],:lin.shape[1]]
    share=np.exp(-((yy-centre[0])**2+(xx-centre[1])**2)/(2*radius**2))
    out=lin.copy()
    for c in range(3):
        out[:,:,c]=lin[:,:,c]*np.exp(share*chan_w[c]*wave[:,None])
    return out, share
tests=[('camera, 1 fixture P=22, 0.3st, r=250',clean['camera'],[(22.0,0.3,(1200,1650),250)]),
       ('cat, 1 fixture P=13, 0.15st, r=180',clean['cat'],[(13.0,0.15,(900,700),180)]),
       ('motorcycle, P=30 0.12st r=200',clean['motorcycle'],[(30.0,0.12,(600,1800),200)]),
       *([('real gig frame (contains its own ~22-row flicker)',gig,[])] if HAVE_REAL else []),
       ('astronaut, 2 fixtures P=17 & 41',clean['astronaut'],[(17.0,0.3,(500,600),300),(41.0,0.4,(1200,1900),300)]),
       ('coffee, P=60 big fixture 0.25st',clean['coffee'],[(60.0,0.25,(850,1300),700)])]
for name,base,fx in tests:
    lin=base.copy(); shares=[]
    for per,a,cen,r in fx:
        lin,sh=local_flicker(lin,per,a,cen,r); shares.append(sh)
    p=f'out/calib/flick_{len(shares)}_{abs(hash(name))%1000}.jpg'; to_jpeg(noisy(lin),p)
    pc=p.replace('flick','ref'); to_jpeg(noisy(base),pc)
    lines,corr=analyze_file(p)
    print(f"FLICKER {name}:", [(l.period_rows,round(l.coherence,2),l.z,l.accepted) for l in lines])
    if not shares: continue
    # removal: band-limited row-profile amplitude inside the fixture area, vs flicker-free reference
    img=cv2.imread(p)[:,:,::-1].astype(np.float32)/255; lin_in=db.srgb_to_linear(img)
    ref=load_lin(pc); out=lin_in.copy()
    for ch in range(3):
        g=corr(ch)
        if g is not None: out[:,:,ch]=lin_in[:,:,ch]*np.exp(-g)
    for (per,a,cen,r),sh in zip(fx,shares):
        m=sh>0.5; rows=np.where(m.any(1))[0]; cols=np.where(m.any(0))[0]
        rr,cc=slice(rows.min(),rows.max()),slice(cols.min(),cols.max())
        def band_amp(L):
            ch=0   # fixtures are red-weighted (chan_w)
            d=np.log(L[rr,cc,ch]+2e-3)-np.log(ref[rr,cc,ch]+2e-3)
            prof=np.median(d,axis=1); y=np.arange(prof.size)
            res=[]
            for h in (1,2,3):    # fundamental + harmonics of the PWM wave
                z=np.mean((prof-prof.mean())*np.exp(-2j*np.pi*h*y/per)); res.append(2*abs(z))
            return np.sqrt(np.sum(np.square(res)))*2/np.log(2)    # ~p2p in stops
        b0,b1=band_amp(lin_in),band_amp(out)
        print(f"   fixture P={per}: flicker in its area (red, vs flicker-free ref)  before {b0:.3f} st -> after {b1:.3f} st  = {100*(1-b1/max(b0,1e-9)):.0f}% removed")
