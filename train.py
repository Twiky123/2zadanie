import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from vision import AUG, augment, features, images, rgb, sheet, transforms

def score(y, pred):
    return dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average="macro"))

def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    classes=defaultdict(list)
    seen={}
    duplicates=0
    invalid=[]
    resolutions=Counter()
    for path in images(root):
        try:
            im=rgb(path)
        except OSError:
            invalid.append(str(path))
            continue
        key=hashlib.sha256(im.tobytes()).digest()
        if key in seen:
            if seen[key]!=path.parent.name: raise ValueError(f"Conflicting labels: {path}")
            duplicates+=1
            continue
        seen[key]=path.parent.name
        resolutions[str(im.size)]+=1
        classes[path.parent.name].append(path)
    rows=[]
    partitions=[]
    photos=[]
    labels=[]
    keys=None
    def add(path,im,part,label,identifier):
        nonlocal keys
        f=features(im)
        keys=list(f)
        rows.append(list(f.values()))
        partitions.append(part)
        photos.append(identifier)
        labels.append(label)
    train={}
    for label,paths in sorted(classes.items()):
        rng.shuffle(paths)
        n=round(len(paths)*.15)
        train[label]=paths[2*n:]
        for i,path in enumerate(paths):
            part="test" if i<n else "validation" if i<2*n else "train"
            add(path,rgb(path),part,label,path.relative_to(root).as_posix())
    target=max(map(len,train.values()))
    with zipfile.ZipFile(out/"model.zip","w") as z:
        import io
        for label,paths in train.items():
            for j in range(target-len(paths)):
                src=paths[j%len(paths)]
                k=int(rng.integers(6))
                im=augment(rgb(src),k,rng.random())
                buf=io.BytesIO()
                im.save(buf,"JPEG",quality=93)
                name=f"augmented/{label}/{src.stem}_{AUG[k]}_{j}.jpg"
                z.writestr(name,buf.getvalue())
                from PIL import Image
                add(src,Image.open(io.BytesIO(buf.getvalue())).convert("RGB"),"train",label,name)
        with (out/"features.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow(["image_id","split","label",*keys])
            for path,part,label,row in zip(photos,partitions,labels,rows):
                w.writerow([path,part,label,*[f"{v:.8g}" for v in row]])
        X=np.array(rows)
        y=np.array(labels)
        tr,va,te=[np.array(partitions)==p for p in ("train","validation","test")]
        experiments=[]
        best=-1
        for group in range(1,5):
            cols=[i for i,key in enumerate(keys) if key.split("_")[0] in ["color","shape","spot","texture"][:group]]
            for name,model in [("SVM",make_pipeline(StandardScaler(),SVC(C=8))),("RF",RandomForestClassifier(n_estimators=100,max_features="sqrt",n_jobs=2,random_state=42))]:
                model.fit(X[tr][:,cols],y[tr])
                result=score(y[va],model.predict(X[va][:,cols]))
                experiments.append(dict(groups=group,model=name,**result))
                if result["macro_f1"]>best:
                    best=result["macro_f1"]
                    winner=dict(estimator=model,keys=[keys[i] for i in cols],name=name,groups=group)
        cols=[keys.index(k) for k in winner["keys"]]
        pred=winner["estimator"].predict(X[te][:,cols])
        yt=y[te]
        classes_sorted=sorted(classes)
        report=dict(classes=classes_sorted,counts={k:len(v) for k,v in classes.items()},duplicates=duplicates,invalid=invalid,resolutions=dict(resolutions),splits=dict(Counter(partitions)),train_target=target,experiments=experiments,best=[winner["name"],winner["groups"]],test=score(yt,pred),per_class=classification_report(yt,pred,output_dict=True),confusion=confusion_matrix(yt,pred,labels=classes_sorted).tolist())
        errors=[]
        for i in np.flatnonzero(pred!=yt):
            path=np.array(photos)[te][i]
            if (yt[i],pred[i]) in [(e["true"],e["pred"]) for e in errors]: continue
            errors.append(dict(path=path,true=yt[i],pred=pred[i]))
            sheet(transforms(rgb(root/path))).save(out/f"error{len(errors)}.png")
            if len(errors)==5: break
        report["errors"]=errors
        (out/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        joblib.dump(winner,out/"model.joblib",compress=3)
        for file in ["model.joblib","results.json"]: z.write(out/file,file)
    print(report["best"],report["test"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    run(a.directory,a.out)
