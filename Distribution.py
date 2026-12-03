import argparse
import math
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw
from vision import images

def chart(root,out):
    counts=Counter(p.parent.name for p in images(root))
    if not counts: raise ValueError(f"No images in {root}")
    names=sorted(counts)
    colors=["#257969","#da913a","#596cad","#a95760","#318a99","#8064a2","#60694b","#b87555"]
    im=Image.new("RGB",(760,320),"white")
    d=ImageDraw.Draw(im)
    d.text((20,12),root.name+" | class distribution",fill="black",font_size=20)
    angle=-90
    for i,k in enumerate(names):
        color=colors[i%len(colors)]
        end=angle+360*counts[k]/counts.total()
        d.pieslice((20,58,250,288),angle,end,fill=color)
        angle=end
        y=55+i*min(55,240//len(names))
        d.text((280,y),f"{k}   {counts[k]}   ({100*counts[k]/counts.total():.1f}%)",fill="black",font_size=15)
        d.rectangle((280,y+21,280+425*counts[k]/max(counts.values()),y+29),fill=color)
    out.mkdir(parents=True,exist_ok=True)
    im.save(out/(root.name+"_distribution.png"))
    print(root.name,dict(counts))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    files=images(a.directory)
    plants=sorted({path.parent.parent for path in files})
    for plant in plants: chart(plant,a.out)
