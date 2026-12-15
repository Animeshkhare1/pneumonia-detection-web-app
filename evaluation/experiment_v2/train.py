"""Train MobileNetV2 transfer-learning pneumonia classifier.
Data: hf-vision/chest-xray-pneumonia (Kermany chest X-ray set: train 5216 / val 16 / test 624).
The 16-image official val split is too small, so 15% of train is held out (stratified) for validation and threshold selection.
The test split is used once, at the end. Run: python train.py <out_dir>"""
import sys, json, numpy as np, tensorflow as tf
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_fscore_support, accuracy_score, roc_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SEED, IMG = 42, 224
out = sys.argv[1]; import os; os.makedirs(out, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
ds = load_dataset("hf-vision/chest-xray-pneumonia")

def to_arrays(d):
    X = np.stack([np.asarray(e["image"].convert("RGB").resize((IMG, IMG)), dtype="uint8") for e in d])
    return X, np.array(d["label"], dtype="float32")

Xtr_all, ytr_all = to_arrays(ds["train"]); Xte, yte = to_arrays(ds["test"])
Xtr, Xva, ytr, yva = train_test_split(Xtr_all, ytr_all, test_size=0.15, stratify=ytr_all, random_state=SEED)
print("train", Xtr.shape, ytr.mean(), "val", Xva.shape, yva.mean(), "test", Xte.shape, yte.mean(), flush=True)

aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.05),
                           tf.keras.layers.RandomZoom(0.1), tf.keras.layers.RandomContrast(0.15)])
base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
inp = tf.keras.Input((IMG, IMG, 3))
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)   # model takes 0-255 floats, same contract as the web app
x = aug(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
model = tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x))

w = {0: len(ytr) / (2 * (ytr == 0).sum()), 1: len(ytr) / (2 * (ytr == 1).sum())}
def run(lr, epochs, tag):
    model.compile(tf.keras.optimizers.Adam(lr), "binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    cb = [tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=3, restore_best_weights=True)]
    h = model.fit(Xtr.astype("float32"), ytr, validation_data=(Xva.astype("float32"), yva), epochs=epochs,
                  batch_size=32, class_weight=w, callbacks=cb, verbose=2)
    return {f"{tag}_{k}": [float(v) for v in vs] for k, vs in h.history.items()}

hist = run(1e-3, 8, "head")
base.trainable = True
for l in base.layers[:-30]: l.trainable = False      # fine-tune the last 30 layers
hist |= run(1e-5, 8, "finetune")

sva = model.predict(Xva.astype("float32"), batch_size=64, verbose=0).ravel()
fpr, tpr, thr = roc_curve(yva, sva)
ok = tpr >= 0.95                                      # choose threshold on VALIDATION: best specificity with recall >= 95%
thr_sel = float(thr[ok][np.argmin(fpr[ok])]) if ok.any() else 0.5
ste = model.predict(Xte.astype("float32"), batch_size=64, verbose=0).ravel()

def metrics(y, s, t):
    p = (s >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(threshold=float(t), acc=float(accuracy_score(y, p)), precision=float(pr), recall=float(rc), f1=float(f1),
                specificity=float(tn / (tn + fp)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
res = {"val_n": int(len(yva)), "test_n": int(len(yte)), "test_auc": float(roc_auc_score(yte, ste)),
       "val_auc": float(roc_auc_score(yva, sva)), "selected_threshold": thr_sel,
       "test_at_selected": metrics(yte, ste, thr_sel), "test_at_0.5": metrics(yte, ste, 0.5), "history": hist}
json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
model.save(f"{out}/pneumonia_cnn_v2.keras")
json.dump({"model_file": "pneumonia_cnn_v2.keras", "threshold": thr_sel}, open(f"{out}/threshold.json", "w"))
fpt, tpt, _ = roc_curve(yte, ste)
plt.figure(figsize=(4.5, 4)); plt.plot(fpt, tpt, label=f"AUC {res['test_auc']:.3f}"); plt.plot([0, 1], [0, 1], "--", c="grey")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC, test set"); plt.legend(); plt.tight_layout()
plt.savefig(f"{out}/roc.png", dpi=150)
m = res["test_at_selected"]; plt.figure(figsize=(3.6, 3.4))
plt.imshow([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], cmap="Blues")
for (i, j), v in np.ndenumerate([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]): plt.text(j, i, v, ha="center", va="center")
plt.xticks([0, 1], ["Normal", "Pneumonia"]); plt.yticks([0, 1], ["Normal", "Pneumonia"]); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Confusion matrix @ {thr_sel:.3f}"); plt.tight_layout(); plt.savefig(f"{out}/confusion_matrix.png", dpi=150)
print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
