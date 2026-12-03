# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — SİZİN İŞİNİZ.

Önce TALIMAT.md dosyasını okuyun (bu dosyayı bir yapay zekâ asistanına verebilirsiniz).
Enerji modülünün modules/enerji/train.py dosyası tam bir örnektir; aynı iskeleti kullanın.

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretmesi gereken dosyalar:        modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# Değiştirilebilir model ayarları
PARAMETRELER = {
    "lojistik": {
        "C": 1.0,
        "class_weight": None,
        "max_iter": 3000,
    },
    "rastgele_orman": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None,
    },
    "gradient_boosting": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 2,
        "subsample": 1.0,
    },
    "random_state": 0,
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)

# 1. Verilerin hazırlanması
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2. Aday sınıflandırma modelleri
adaylar = {
    "Lojistik Regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(
            **PARAMETRELER["lojistik"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
    "Random Forest": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(
            **PARAMETRELER["rastgele_orman"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingClassifier(
            **PARAMETRELER["gradient_boosting"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
}

# 3. Taban model ve çapraz doğrulama
print("--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}

for ad, aday in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday, X, y, gruplar)

# 4. En başarılı modeli seçme
secilen = max(
    sonuclar,
    key=lambda ad: sonuclar[ad]["accuracy"]
)

print("Seçilen model:", secilen)

model = adaylar[secilen].fit(X, y)

if secilen == "Lojistik Regresyon":
    secilen_ayarlar = PARAMETRELER["lojistik"].copy()
elif secilen == "Random Forest":
    secilen_ayarlar = PARAMETRELER["rastgele_orman"].copy()
else:
    secilen_ayarlar = PARAMETRELER["gradient_boosting"].copy()

secilen_ayarlar["random_state"] = PARAMETRELER["random_state"]

# 5. Model dosyalarını kaydetme
model_kaydet(
    MODUL,
    model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "OneHotEncoder + StandardScaler",
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        **secilen_ayarlar,
    },
    sinirlar=[
        "Model yapay bina hasar verileriyle eğitildiğinden gerçek deprem sonrası saha değerlendirmesinin yerine geçmez.",
        "Eğitimde az temsil edilen yapı türleri ve deprem koşullarında hasar seviyesi yanlış sınıflandırılabilir.",
        "Çatlak yoğunluğu ve deformasyon ölçümlerindeki hatalar modelin tahminini olumsuz etkileyebilir.",
    ],
)
