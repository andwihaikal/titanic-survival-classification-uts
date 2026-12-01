# UTS Intelegensi Buatan - Kasus 10: Prediksi Keselamatan Penumpang Titanic

- **Nama:** Mochammad Andwi Haikal
- **NIM:** 23552011011
- **Kelas:** TIF RP 23D
- **Dosen:** Muhammad Ikhwan Fathulloh, S.Kom.

Memprediksi apakah penumpang Titanic selamat (`survived`) berdasarkan kelas (`class`), jenis kelamin (`sex`), dan usia (`age`).

Repositori: https://github.com/andwihaikal/titanic-survival-classification-uts

## Isi repositori

| File / folder | Keterangan |
|---|---|
| `dataset/kasus10_titanic.csv` | Data penumpang (2.201 baris) |
| `fitur.py` | Audit data, fitur interaksi, dan One-Hot Encoding |
| `latih.py` | Training, perbandingan model, evaluasi, dan simpan model |
| `app.py` | Aplikasi Streamlit |
| `models/titanic_model.joblib` | Pipeline dan metadata hasil training |
| `notebook/kasus10_colab.ipynb` | Notebook Google Colab (training dan Streamlit) |
| `laporan.pdf` | Laporan singkat |
| `requirements.txt` | Daftar library |

## Menjalankan

```bash
pip install -r requirements.txt
python latih.py
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Untuk Google Colab, buka `notebook/kasus10_colab.ipynb` lalu pilih Runtime > Run all.

## Hasil

Model terpilih adalah Logistic Regression dengan fitur interaksi (ROC-AUC cross-validation 0,767) dan threshold 0,23. Hasil di data test (441 baris, dievaluasi satu kali):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0,744 | 0,604 | 0,592 | 0,598 | 0,768 |

Penjelasan lengkap ada di `laporan.pdf`.
