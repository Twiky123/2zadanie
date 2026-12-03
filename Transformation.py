import argparse
from pathlib import Path
from vision import images,rgb,transforms,sheet

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path,nargs="?",default=Path("transformed"))
    p.add_argument("--show",action=argparse.BooleanOptionalAction,default=None)
    a=p.parse_args()
    for path in [a.source] if a.source.is_file() else images(a.source):
        folder=a.destination/(path.stem if a.source.is_file() else path.relative_to(a.source).with_suffix(""))
        folder.mkdir(parents=True,exist_ok=True)
        result=transforms(rgb(path))
        for key,im in result.items(): im.save(folder/(key+".png"))
        if a.show or (a.show is None and a.source.is_file()): sheet(result).show()
