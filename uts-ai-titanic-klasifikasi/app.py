

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import fitur

MODEL_PATH = Path(__file__).resolve().parent / "models" / "titanic_model.joblib"

st.set_page_config(page_title="Prediksi Selamat Titanic", layout="centered")


@st.cache_resource
def muat_model():
    bundel = joblib.load(MODEL_PATH)
    return bundel["pipeline"], bundel["metadata"]


st.title("Prediksi Keselamatan Penumpang Titanic")
st.caption("UTS Intelegensi Buatan - Kasus 10")

if not MODEL_PATH.exists():
    st.error("Model belum ada. Jalankan `python latih.py` dulu.")
    st.stop()

pipeline, meta = muat_model()
mhs = meta.get("mahasiswa")
if mhs:
    st.caption(f"{mhs['nama']} - {mhs['nim']} - {mhs['kelas']}")
nilai = meta["nilai_kategori"]
threshold = meta["threshold"]

tab1, tab2, tab3 = st.tabs(["Prediksi", "Metrik evaluasi", "Tentang data"])

with tab1:
    st.subheader("Masukkan data penumpang")
    c1, c2, c3 = st.columns(3)
    kelas = c1.selectbox("Kelas (class)", nilai["class"], index=2)
    jk = c2.selectbox("Jenis kelamin (sex)", nilai["sex"])
    usia = c3.selectbox("Usia (age)", nilai["age"], index=1)

    if kelas == "Crew" and usia == "Child":
        st.warning("Di data asli tidak ada awak kapal (Crew) berusia Child, "
                   "jadi hasilnya tidak didukung data latih.")

    if st.button("Prediksi", type="primary"):
        data = pd.DataFrame([{"class": kelas, "sex": jk, "age": usia}])
        p_selamat = float(pipeline.predict_proba(data)[0, 1])

        if p_selamat >= threshold:
            st.success("Prediksi: **Selamat**")
        else:
            st.error("Prediksi: **Tidak selamat**")

        a, b = st.columns(2)
        a.metric("Probabilitas selamat", f"{p_selamat:.1%}")
        b.metric("Probabilitas tidak selamat", f"{1 - p_selamat:.1%}")
        st.bar_chart(pd.DataFrame({"Probabilitas": [1 - p_selamat, p_selamat]},
                                  index=["Tidak selamat", "Selamat"]))
        st.caption(f"Dianggap selamat jika probabilitas >= {threshold:.2f}.")

with tab2:
    mt = meta["metrik_test"]
    st.subheader(f"Model: {meta['nama_model']}")
    st.write(f"Dihitung satu kali pada data test ({mt['n_test']} baris).")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{mt['accuracy']:.3f}")
    c2.metric("Precision", f"{mt['precision']:.3f}")
    c3.metric("Recall", f"{mt['recall']:.3f}")
    c4.metric("F1", f"{mt['f1']:.3f}")
    c5.metric("ROC-AUC", f"{mt['roc_auc']:.3f}")

    cm = mt["confusion_matrix"]
    st.markdown("**Confusion matrix** (baris = aktual, kolom = prediksi)")
    st.table(pd.DataFrame([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                          index=["Aktual: Tidak selamat", "Aktual: Selamat"],
                          columns=["Prediksi: Tidak selamat", "Prediksi: Selamat"]))
    st.markdown(
        "- **Accuracy**: persentase tebakan yang benar.\n"
        "- **Precision**: dari yang diprediksi selamat, berapa yang benar-benar selamat.\n"
        "- **Recall**: dari yang benar-benar selamat, berapa yang berhasil ditemukan.\n"
        "- **F1**: gabungan precision dan recall.\n"
        "- **ROC-AUC**: kemampuan membedakan yang selamat dan tidak, di semua threshold."
    )
    st.markdown("**Perbandingan model (cross-validation di data train)**")
    baris = [{"Model": n, "ROC-AUC": r["roc_auc"]["mean"], "F1": r["f1"]["mean"],
              "Accuracy": r["accuracy"]["mean"], "Recall": r["recall"]["mean"]}
             for n, r in meta["hasil_cv"].items()]
    st.dataframe(pd.DataFrame(baris).round(4), hide_index=True)

with tab3:
    au = meta["audit"]
    st.subheader("Ringkasan data")
    st.write(f"{au['jumlah_baris']} baris, {au['jumlah_kolom']} kolom, tidak ada missing value. "
             f"Ada {au['baris_duplikat']} baris duplikat tapi hanya {au['kombinasi_unik_fitur']} "
             "kombinasi unik. Duplikat tidak dihapus karena satu baris = satu penumpang.")
    st.markdown("**Peluang selamat per kelompok (data train)**")
    tabel = pd.DataFrame(meta["tabel_peluang_train"]).rename(
        columns={"peluang_selamat": "Peluang selamat", "n": "Jumlah"})
    st.dataframe(tabel.sort_values("Peluang selamat", ascending=False).round(3), hide_index=True)
