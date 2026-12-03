from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageOps, ImageFilter, ImageEnhance, ImageDraw

def images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"})

def rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def augment(im, k, t=0.5):
    angle = 9 + 15*t
    if k == 0: return ImageOps.mirror(im)
    if k == 1: return im.rotate(angle, Image.Resampling.BICUBIC, fillcolor=im.getpixel((0,0)))
    if k == 2: return ImageEnhance.Brightness(im).enhance(0.78+0.15*t)
    if k == 3: return ImageEnhance.Contrast(im).enhance(1.08+0.25*t)
    if k == 4:
        w,h=im.size
        dx,dy=int(w*(.02+.05*t)),int(h*(.02+.05*t))
        return im.crop((dx,dy,w-dx,h-dy)).resize(im.size)
    return im.transform(im.size,Image.Transform.AFFINE,(1,.08+.09*t,-.05*im.height,0,1,0),Image.Resampling.BICUBIC,fillcolor=im.getpixel((0,0)))

AUG = ["flip","rotate","brightness","contrast","crop","shear"]

def inspect(im):
    im=im.resize((112,112),Image.Resampling.LANCZOS)
    a=np.asarray(im).astype(float)/255
    hsv=np.asarray(im.convert("HSV")).astype(float)/255
    h,s,v=hsv.transpose(2,0,1)
    rough=(s>.13)&(v>.09)
    ids,n=ndi.label(ndi.binary_closing(rough,iterations=2))
    mask=ndi.binary_fill_holes(ids==(1+np.argmax(np.bincount(ids.ravel())[1:]))) if n else np.ones(h.shape,bool)
    spots=mask & ((h<.16)|(v<.32)) & (s>.16)
    ids,n=ndi.label(spots)
    sizes=np.bincount(ids.ravel(),minlength=n+1)
    spots=(ids>0)&(sizes[ids]>=4)
    return im,a,hsv,mask,spots

def features(im):
    im,a,hsv,m,spots=inspect(im)
    f={}
    for name,chan in zip(["R","G","B","H","S","V"],[*a.transpose(2,0,1),*hsv.transpose(2,0,1)]):
        vals=chan[m]
        for j,v in enumerate(np.histogram(vals,bins=16,range=(0,1))[0]/len(vals)):
            f[f"color_{name}_{j}"]=v
        for j,v in zip([10,50,90],np.percentile(vals,[10,50,90])):
            f[f"color_{name}_p{j}"]=v
    y,x=np.where(m)
    area=len(x)
    perimeter=(m ^ ndi.binary_erosion(m)).sum()
    f.update(shape_area=m.mean(),shape_aspect=np.ptp(x)/max(1,np.ptp(y)),shape_circularity=4*np.pi*area/max(1,perimeter**2))
    ids,n=ndi.label(spots)
    sizes=np.bincount(ids.ravel())[1:]
    f.update(spot_ratio=spots.sum()/area,spot_count=n,spot_max=sizes.max()/area if n else 0,spot_mean=sizes.mean()/area if n else 0)
    gray=np.asarray(im.convert("L")).astype(int)
    levels=gray//16
    pair=m[:,1:] & m[:,:-1]
    counts=np.bincount((16*levels[:,1:]+levels[:,:-1])[pair],minlength=256).reshape(16,16)
    p=counts/max(1,counts.sum())
    i,j=np.indices(p.shape)
    f.update(texture_contrast=(p*(i-j)**2).sum(),texture_energy=(p*p).sum()**.5,texture_homogeneity=(p/(1+(i-j)**2)).sum())
    center=gray[1:-1,1:-1]
    bits=np.stack([gray[1+dy:111+dy,1+dx:111+dx]>=center for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]])
    uniform=(bits!=np.roll(bits,1,axis=0)).sum(axis=0)<=2
    codes=np.where(uniform,bits.sum(axis=0),9)
    hist=np.bincount(codes[m[1:-1,1:-1]],minlength=10)
    for k,v in enumerate(hist/max(1,hist.sum())): f[f"texture_lbp{k}"]=v
    return f

def transforms(im):
    im,a,hsv,m,s=inspect(im)
    overlay=np.array(im)
    overlay[s]=[255,60,60]
    return dict(original=im,gray=im.convert("L"),saturation=im.convert("HSV").getchannel("S"),edges=im.filter(ImageFilter.FIND_EDGES),leaf=Image.fromarray(m),spots=Image.fromarray(s),overlay=Image.fromarray(overlay))

def sheet(items):
    out=Image.new("RGB",(160*len(items),185),"white")
    d=ImageDraw.Draw(out)
    for j,(label,im) in enumerate(items.items()):
        out.paste(im.convert("RGB").resize((160,160)),(j*160,0))
        d.text((j*160+4,165),label,fill="black")
    return out
