
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

TARGET = "survived"
RAW_FEATURES = ["class", "sex", "age"]
ALL_FEATURES = RAW_FEATURES + ["class_sex", "sex_age", "class_sex_age"]


VALID_VALUES = {
    "class": ["1st", "2nd", "3rd", "Crew"],
    "sex": ["Male", "Female"],
    "age": ["Child", "Adult"],
}
TARGET_MAP = {"No": 0, "Yes": 1}
TARGET_LABELS = {0: "Tidak selamat", 1: "Selamat"}


def load_data(path):
    df = pd.read_csv(path)
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def audit_data(df):

    hasil = {
        "jumlah_baris": int(len(df)),
        "jumlah_kolom": int(df.shape[1]),
        "tipe_data": {c: str(t) for c, t in df.dtypes.items()},
        "missing_value": {c: int(v) for c, v in df.isna().sum().items()},
        "baris_duplikat": int(df.duplicated().sum()),
        "kombinasi_unik_fitur": int(df[RAW_FEATURES].drop_duplicates().shape[0]),
        "distribusi_target": df[TARGET].value_counts().to_dict(),
        "proporsi_selamat": float((df[TARGET] == "Yes").mean()),
        "nilai_tidak_wajar": {},
    }
    sah = dict(VALID_VALUES)
    sah[TARGET] = list(TARGET_MAP.keys())
    for col, daftar in sah.items():
        hasil["nilai_tidak_wajar"][col] = sorted(set(df[col].unique()) - set(daftar))
    return hasil


def encode_target(y):

    return y.map(TARGET_MAP).astype(int)


class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["class_sex"] = X["class"] + "_" + X["sex"]
        X["sex_age"] = X["sex"] + "_" + X["age"]
        X["class_sex_age"] = X["class"] + "_" + X["sex"] + "_" + X["age"]
        return X[ALL_FEATURES]


def build_preprocessor(features):


    return ColumnTransformer(
        [("kategori", OneHotEncoder(handle_unknown="ignore"), features)],
        remainder="drop",
    )
