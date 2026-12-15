"""Evaluate the existing pneumonia_cnn.keras on the public test split. Run: python eval_existing.py <model_dir> <out_json>"""
import sys, json, io, numpy as np
import tensorflow as tf
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_fscore_support, accuracy_score

model_dir, out = sys.argv[1], sys.argv[2]
model = tf.keras.models.load_model(f"{model_dir}/pneumonia_cnn.keras")
ds = load_dataset("hf-vision/chest-xray-pneumonia")
print(ds)
split = "test"
d = ds[split]
print(d.features)
names = d.features["label"].names
print("label names", names)
y, s = [], []
for i, ex in enumerate(d):
    im = ex["image"].convert("RGB").resize((224, 224))
    x = np.asarray(im, dtype="float32")[None]
    s.append(float(model.predict(x, verbose=0)[0][0]))
    y.append(int(ex["label"]))
y, s = np.array(y), np.array(s)
# map so that 1 == PNEUMONIA
if names[1].upper() != "PNEUMONIA":
    y = 1 - y
res = {"n": int(len(y)), "pneumonia": int(y.sum()), "normal": int((1 - y).sum()), "auc": float(roc_auc_score(y, s))}
for t in (0.5, 0.257):
    p = (s >= t).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    res[str(t)] = dict(acc=float(accuracy_score(y, p)), precision=float(pr), recall=float(rc), f1=float(f1),
                       specificity=float(tn / (tn + fp)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
json.dump(res, open(out, "w"), indent=2)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
f,t,_=roc_curve(y,s); plt.figure(figsize=(4.5,4)); plt.plot(f,t,label=f"AUC {res['auc']:.3f}"); plt.plot([0,1],[0,1],"--",c="grey")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC, 624-image test split"); plt.legend(); plt.tight_layout(); plt.savefig(out.replace(".json","_roc.png"),dpi=150)
m=res["0.257"]; M=[[m["tn"],m["fp"]],[m["fn"],m["tp"]]]; plt.figure(figsize=(3.6,3.4)); plt.imshow(M,cmap="Blues")
for (i,j),v in np.ndenumerate(M): plt.text(j,i,v,ha="center",va="center")
plt.xticks([0,1],["Normal","Pneumonia"]); plt.yticks([0,1],["Normal","Pneumonia"]); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix @ 0.257"); plt.tight_layout(); plt.savefig(out.replace(".json","_confusion.png"),dpi=150)
print(json.dumps(res, indent=2))
