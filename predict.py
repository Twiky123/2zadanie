import argparse
import io
import zipfile
import joblib
from vision import rgb,features

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("photo")
    p.add_argument("--model",default="results/model.zip")
    a=p.parse_args()
    with zipfile.ZipFile(a.model) as z:
        model=joblib.load(io.BytesIO(z.read("model.joblib")))
    f=features(rgb(a.photo))
    print(model["estimator"].predict([[f[k] for k in model["keys"]]])[0])
