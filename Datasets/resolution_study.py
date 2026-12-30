from pathlib import Path
import sys, gzip, hashlib, json, csv
root=Path(__file__).resolve().parent
project=Path('C:/xampp/htdocs/Programming/DermaFungi-AI')
sys.path.insert(0,str(project))
import torch,numpy as np
from PIL import Image
from src.models import build
from src.data import tensor
from sklearn.metrics import classification_report,confusion_matrix
torch.set_num_threads(4)
def read(name,digest,header):
    raw=(root/'Datasets'/('t10k-'+name+'.gz')).read_bytes()
    assert hashlib.md5(raw).hexdigest()==digest
    return np.frombuffer(gzip.decompress(raw)[header:],dtype=np.uint8)
x=read('images-idx3-ubyte','9fb629c4189551a2d022fa330f9573f3',16).reshape(10000,28,28)
y=read('labels-idx1-ubyte','ec29112dd5afa0611ce80d1b7f02629c',8)
assert len(y)==len(x)
path=project/'results/digits/model.pth'
ck=torch.load(path,map_location='cpu',weights_only=True)
model,_=build(ck['model'],10)
model.load_state_dict(ck['weights'])
model.eval()
out=[]
with torch.inference_mode():
    for start in range(0,len(x),128):
        batch=torch.stack([tensor(Image.fromarray(a).resize((8,8),Image.Resampling.BOX),ck['size']) for a in x[start:start+128]])
        out.append((model(batch)/ck['temperature']).softmax(1))
conf,pred=torch.cat(out).max(1)
pred=pred.numpy()
conf=conf.numpy()
ok=conf>=ck['threshold']
with open(root/'resolution_predictions.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['index','actual','predicted','confidence','accepted'])
    w.writerows(zip(range(len(x)),y,pred,conf,ok))
r=dict(total=len(x),unique=len(set(a.tobytes() for a in x)),correct=int((pred==y).sum()),accepted=int(ok.sum()),accepted_correct=int((pred[ok]==y[ok]).sum()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),report=classification_report(y,pred,output_dict=True,zero_division=0),matrix=confusion_matrix(y,pred).tolist())
(root/'resolution_results.json').write_text(json.dumps(r,indent=2))
print(str(r)[:230])

