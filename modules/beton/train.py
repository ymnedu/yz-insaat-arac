# -*- coding: utf-8 -*-
"""
BETON MODULU — 2021232074 numarali ogrencinin kendi egitim verisi.
Hocanin hazir veri yukleme, capraz dogrulama ve kaydetme fonksiyonlari kullanilir.
Calistirma: python modules/beton/train.py
Test:      python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# Model turlerini ve denenecek hiperparametreleri yalnizca buradan degistirin.
PARAMETRELER = {
    "random_state": 0,
    "ridge_alpha": 2.0,
    "rastgele_orman": {
        "n_estimators": 220,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
    "gradient_boosting_baslangic": {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 2,
        "subsample": 0.85,
        "min_samples_leaf": 2,
    },
    "gradient_boosting_guclu": {
        "n_estimators": 550,
        "learning_rate": 0.04,
        "max_depth": 3,
        "subsample": 0.85,
        "min_samples_leaf": 2,
    },
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)

# Tum girdiler sayisal. On isleme Pipeline icinde uygulanir.
def boru_hatti(regresor):
    return Pipeline([
        ("on", StandardScaler()),
        ("model", regresor),
    ])

adaylar = {
    "Lineer Regresyon": boru_hatti(LinearRegression()),
    "Ridge": boru_hatti(Ridge(alpha=PARAMETRELER["ridge_alpha"])),
    "Rastgele Orman": boru_hatti(RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"],
        random_state=PARAMETRELER["random_state"],
    )),
    "Gradient Boosting (baslangic)": boru_hatti(GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting_baslangic"],
        random_state=PARAMETRELER["random_state"],
    )),
    "Gradient Boosting (guclu)": boru_hatti(GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting_guclu"],
        random_state=PARAMETRELER["random_state"],
    )),
}

print("--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, aday in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday, X, y, gruplar)

# En yuksek 5 katli CV R2'li modeli secip tum veriyle egit.
secilen = max(sonuclar, key=lambda ad: sonuclar[ad]["r2"])
print("Secilen model:", secilen)
model = adaylar[secilen].fit(X, y)

if secilen == "Ridge":
    ayarlar = {"alpha": PARAMETRELER["ridge_alpha"]}
elif secilen == "Rastgele Orman":
    ayarlar = PARAMETRELER["rastgele_orman"].copy()
    ayarlar["random_state"] = PARAMETRELER["random_state"]
elif secilen == "Gradient Boosting (baslangic)":
    ayarlar = PARAMETRELER["gradient_boosting_baslangic"].copy()
    ayarlar["random_state"] = PARAMETRELER["random_state"]
elif secilen == "Gradient Boosting (guclu)":
    ayarlar = PARAMETRELER["gradient_boosting_guclu"].copy()
    ayarlar["random_state"] = PARAMETRELER["random_state"]
else:
    ayarlar = {}

model_kaydet(
    MODUL,
    model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "StandardScaler (Pipeline icinde)",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        "hedef_donusumu": "yok",
        **ayarlar,
    },
    sinirlar=[
        "Model yapay beton numuneleriyle egitildigi icin gercek santiyelerde ayni dogrulugu garanti etmez.",
        "Egitim verisinin disindaki karisim miktarlari ve numune yaslarinda tahmin hatasi artabilir.",
        "Karisim disindaki kur kosullari, uretim ve uygulama hatalari modelde acikca temsil edilmemistir.",
    ],
)
