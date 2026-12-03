import argparse
from pathlib import Path
from vision import AUG,augment,rgb,sheet

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("photos",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("augmentations"))
    p.add_argument("--no-show",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for path in a.photos:
        im=rgb(path)
        variants={name:augment(im,k) for k,name in enumerate(AUG)}
        for name,img in variants.items(): img.save(a.out/(path.stem+"_"+name+".jpg"))
        preview=sheet(variants)
        preview.save(a.out/(path.stem+"_preview.png"))
        if not a.no_show: preview.show()
