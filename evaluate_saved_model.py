import csv, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
root=Path(__file__).resolve().parent
def rows(split): 
    return list(csv.DictReader((root/split/(split.lower()+'_labels.csv')).open()))
def imagepath(split,r): return root/split/(split.lower()+'_words')/r['IMAGE']
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
classes=sorted({r['MEDICINE_NAME'] for r in rows('Training')})
idx={name:i for i,name in enumerate(classes)}
known={digest(imagepath(s,r)) for s in ['Training','Validation'] for r in rows(s)}
alltest=rows('Testing')
data=[]; labels=[]; hashes=[]; clean=[];seen=set()
for r in alltest:
    path=imagepath('Testing',r);h=digest(path)
    data.append(np.asarray(Image.open(path).convert('RGB').resize((128,128),Image.Resampling.NEAREST),dtype=np.float32)/255.0)
    labels.append(idx[r['MEDICINE_NAME']]); hashes.append(h)
    clean.append(h not in known and h not in seen);seen.add(h)
model=tf.keras.models.load_model(root/'doctor_handwriting_model.keras',compile=False,safe_mode=True)
assert model.output_shape[-1]==len(classes)
pred=model.predict(np.array(data),batch_size=32,verbose=0)
truth=np.array(labels); p=np.argmax(pred,axis=1); top3=np.argsort(pred,axis=1)[:,-3:]; clean=np.asarray(clean)
def metrics(mask):
    y=truth[mask];q=p[mask]
    cm=np.zeros((len(classes),len(classes)),dtype=int)
    np.add.at(cm,(y,q),1)
    tp=np.diag(cm); precision=np.divide(tp,cm.sum(axis=0),out=np.zeros(len(classes)),where=cm.sum(axis=0)>0); recall=np.divide(tp,cm.sum(axis=1),out=np.zeros(len(classes)),where=cm.sum(axis=1)>0); f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(len(classes)),where=precision+recall>0)
    return {'n':int(mask.sum()),'correct':int((q==y).sum()),'top1_accuracy':float((q==y).mean()),'top3_accuracy':float((top3[mask]==y[:,None]).any(axis=1).mean()),'macro_f1':float(f1.mean()),'macro_precision':float(precision.mean()),'macro_recall':float(recall.mean())}
out={'tensorflow_version':tf.__version__,'model_sha256':digest(root/'doctor_handwriting_model.keras'),'all_test':metrics(np.ones(len(truth),dtype=bool)),'exact_dedup_test':metrics(clean),'excluded_exact_duplicate_or_overlap':int((~clean).sum()),'classes':len(classes)}
print(json.dumps(out,indent=2))
(root/'evaluation_results.json').write_text(json.dumps(out,indent=2))
