

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline

from fitur import (ALL_FEATURES, RAW_FEATURES, TARGET, TARGET_LABELS, VALID_VALUES,
                   FeatureEngineer, audit_data, build_preprocessor, encode_target, load_data)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "kasus10_titanic.csv"
MODEL_DIR = BASE_DIR / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
IDENTITAS = {
    "nama": "Mochammad Andwi Haikal",
    "nim": "23552011011",
    "kelas": "TIF RP 23D",
    "repo": "https://github.com/andwihaikal/titanic-survival-classification-uts",
}


def buat_pipeline(model, pakai_interaksi=True):
    if pakai_interaksi:
        fitur = ALL_FEATURES
        langkah = [("fitur", FeatureEngineer())]
    else:
        fitur = RAW_FEATURES
        langkah = []
    langkah += [("prep", build_preprocessor(fitur)), ("model", model)]
    return Pipeline(langkah)


def main():
    MODEL_DIR.mkdir(exist_ok=True)


    df = load_data(str(DATA_PATH))
    audit = audit_data(df)
    print("=== AUDIT DATA ===")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    if any(v for v in audit["nilai_tidak_wajar"].values()):
        sys.exit("Ada nilai tidak wajar di data, cek hasil audit.")

    X = df[RAW_FEATURES]
    y = encode_target(df[TARGET])


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTrain: {len(X_train)} baris, Test: {len(X_test)} baris")


    kandidat = {
        "LogReg (fitur dasar)": buat_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), pakai_interaksi=False),
        "LogReg + interaksi": buat_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "RandomForest + interaksi": buat_pipeline(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                   random_state=RANDOM_STATE, n_jobs=-1)),
        "GradientBoosting + interaksi": buat_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE)),
    }
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    hasil_cv = {}
    print(f"\n=== CROSS-VALIDATION {CV_FOLDS}-fold ===")
    for nama, pipe in kandidat.items():
        skor = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        hasil_cv[nama] = {m: {"mean": float(np.mean(skor[f"test_{m}"])),
                              "std": float(np.std(skor[f"test_{m}"]))} for m in scoring}
        r = hasil_cv[nama]
        print(f"{nama:30s} AUC={r['roc_auc']['mean']:.4f} F1={r['f1']['mean']:.4f} "
              f"Acc={r['accuracy']['mean']:.4f} Recall={r['recall']['mean']:.4f}")


    nama_terbaik, auc_terbaik = None, -1.0
    for nama in kandidat:
        auc = hasil_cv[nama]["roc_auc"]["mean"]
        if auc > auc_terbaik + 0.001:
            nama_terbaik, auc_terbaik = nama, auc
    print("\nModel terpilih:", nama_terbaik)


    oof = cross_val_predict(clone(kandidat[nama_terbaik]), X_train, y_train,
                            cv=cv, method="predict_proba")[:, 1]
    daftar_thr = np.round(np.arange(0.10, 0.91, 0.01), 2)
    f1_thr = [f1_score(y_train, (oof >= t).astype(int)) for t in daftar_thr]
    threshold = float(daftar_thr[int(np.argmax(f1_thr))])
    f1_05 = float(f1_score(y_train, (oof >= 0.5).astype(int)))
    print(f"Threshold terpilih: {threshold:.2f} (F1 {max(f1_thr):.4f}, dibanding {f1_05:.4f} di 0.50)")


    final = clone(kandidat[nama_terbaik])
    final.fit(X_train, y_train)


    proba = final.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrik_test = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_test": int(len(y_test)),
    }
    print("\n=== EVALUASI DATA TEST ===")
    print(classification_report(y_test, pred, target_names=["Tidak selamat", "Selamat"], digits=3))
    print(json.dumps(metrik_test, indent=2))


    tabel = X_train.assign(selamat=y_train.values).groupby(RAW_FEATURES)["selamat"].agg(["mean", "count"])
    tabel_peluang = [{"class": k[0], "sex": k[1], "age": k[2],
                      "peluang_selamat": float(r["mean"]), "n": int(r["count"])}
                     for k, r in tabel.iterrows()]
    metadata = {
        "mahasiswa": IDENTITAS,
        "nama_model": nama_terbaik,
        "dilatih_pada": datetime.now().isoformat(timespec="seconds"),
        "versi_sklearn": sklearn.__version__,
        "fitur_input_mentah": RAW_FEATURES,
        "fitur_model": ALL_FEATURES,
        "nilai_kategori": VALID_VALUES,
        "label_kelas": {str(k): v for k, v in TARGET_LABELS.items()},
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratify": True},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "audit": audit,
        "hasil_cv": hasil_cv,
        "metrik_test": metrik_test,
        "threshold": threshold,
        "tabel_peluang_train": tabel_peluang,
    }
    joblib.dump({"pipeline": final, "metadata": metadata}, MODEL_DIR / "titanic_model.joblib")
    print("\nModel tersimpan di models/titanic_model.joblib")


if __name__ == "__main__":
    main()
