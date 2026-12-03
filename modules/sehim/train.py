# -*- coding: utf-8 -*-
"""
SEHIM MODÜLÜ — SİZİN İŞİNİZ.

Önce TALIMAT.md dosyasını okuyun (bu dosyayı bir yapay zekâ asistanına verebilirsiniz).
Enerji modülünün modules/enerji/train.py dosyası tam bir örnektir; aynı iskeleti kullanın.

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretmesi gereken dosyalar:        modules/sehim/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sehim
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# Değiştirilebilir model ayarları
PARAMETRELER = {
    "ridge_alpha": 2.0,
    "rastgele_orman": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
    "gradient_boosting": {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 2,
        "subsample": 0.85,
        "min_samples_leaf": 2,
    },
    "ridge_log_hedef": True,
    "random_state": 0,
}

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)

# 1. Verilerin hazırlanması
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2. Aday modellerin oluşturulması
adaylar = {
    "Lineer": Pipeline([
        ("on", on_isleme),
        ("model", LinearRegression()),
    ]),
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"])),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestRegressor(
            **PARAMETRELER["rastgele_orman"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(
            **PARAMETRELER["gradient_boosting"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
}

# Log hedef dönüşümü
if PARAMETRELER["ridge_log_hedef"]:
    adaylar["Ridge + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([
            ("on", on_isleme),
            ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"])),
        ]),
        func=np.log,
        inverse_func=np.exp,
    )

# 3. Taban model ve çapraz doğrulama
print("--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}

for ad, aday in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday, X, y, gruplar)

# 4. En başarılı modelin seçilmesi
secilen = max(sonuclar, key=lambda ad: sonuclar[ad]["r2"])

print("Seçilen model:", secilen)

model = adaylar[secilen].fit(X, y)

if secilen == "Rastgele orman":
    secilen_ayarlar = {
        **PARAMETRELER["rastgele_orman"],
        "random_state": PARAMETRELER["random_state"],
    }
elif secilen == "Gradient Boosting":
    secilen_ayarlar = {
        **PARAMETRELER["gradient_boosting"],
        "random_state": PARAMETRELER["random_state"],
    }
elif "Ridge" in secilen:
    secilen_ayarlar = {
        "alpha": PARAMETRELER["ridge_alpha"],
    }
else:
    secilen_ayarlar = {}

# 5. Modelin ve meta.json dosyasının kaydedilmesi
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
        "hedef_donusumu": "log" if "log" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **secilen_ayarlar,
    },
    sinirlar=[
        "Model yapay kiriş verileriyle eğitildiği için gerçek yapı elemanlarında aynı doğruluğu garanti etmez.",
        "Eğitim verisinde olmayan malzemelerde, kesitlerde ve açıklık ya da yük aralıklarında tahmin hatası artabilir.",
        "Mesnet koşulları, çatlak oluşumu ve uzun süreli sünme gibi davranışlar girdi olarak verilmediğinden sehim tahminleri yanıltıcı olabilir.",
    ],
)
