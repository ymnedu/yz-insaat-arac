# -*- coding: utf-8 -*-
"""
ZEMIN MODÜLÜ — SİZİN İŞİNİZ.

Önce TALIMAT.md dosyasını okuyun (bu dosyayı bir yapay zekâ asistanına verebilirsiniz).
Enerji modülünün modules/enerji/train.py dosyası tam bir örnektir; aynı iskeleti kullanın.

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Üretmesi gereken dosyalar:        modules/zemin/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py zemin
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# Aday modellerin değiştirilebilir ayarları
PARAMETRELER = {
    "lojistik": {
        "C": 1.0,
        "class_weight": None,
        "max_iter": 3000,
    },
    "lojistik_dengeli": {
        "C": 1.0,
        "class_weight": "balanced",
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

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

# 1. Ön işleme
# Altı girdinin tamamı sayısaldır.
on_isleme = ColumnTransformer([
    ("sayi", StandardScaler(), X.columns.tolist()),
])

# 2. Aday modeller
adaylar = {
    "Lojistik Regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(
            **PARAMETRELER["lojistik"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
    "Dengeli Lojistik Regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(
            **PARAMETRELER["lojistik_dengeli"],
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

# 4. Hem accuracy hem recall dikkate alınarak seçim
# Eşikler hocanın TALIMAT.md dosyasından alınmıştır.
ek_hedef = [
    ad for ad, r in sonuclar.items()
    if r["accuracy"] >= 0.86
    and r["recall_pozitif"] >= 0.80
]

gecer = [
    ad for ad, r in sonuclar.items()
    if r["accuracy"] >= 0.80
    and r["recall_pozitif"] >= 0.65
]

if ek_hedef:
    secilen = max(
        ek_hedef,
        key=lambda ad: sonuclar[ad]["accuracy"]
    )
elif gecer:
    secilen = max(
        gecer,
        key=lambda ad: sonuclar[ad]["accuracy"]
    )
else:
    secilen = max(
        sonuclar,
        key=lambda ad: min(
            sonuclar[ad]["accuracy"] / 0.80,
            sonuclar[ad]["recall_pozitif"] / 0.65,
        )
    )

print("Seçilen model:", secilen)

# 5. Seçilen modeli tüm veriyle eğitme
model = adaylar[secilen].fit(X, y)

ayar_anahtarlari = {
    "Lojistik Regresyon": "lojistik",
    "Dengeli Lojistik Regresyon": "lojistik_dengeli",
    "Random Forest": "rastgele_orman",
    "Gradient Boosting": "gradient_boosting",
}

secilen_ayarlar = PARAMETRELER[
    ayar_anahtarlari[secilen]
].copy()

secilen_ayarlar["random_state"] = PARAMETRELER["random_state"]

# 6. Modelin ve meta.json dosyasının kaydedilmesi
model_kaydet(
    MODUL,
    model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "StandardScaler",
        "cv": "GroupKFold(5), gruplama: sondaj_no",
        **secilen_ayarlar,
    },
    sinirlar=[
        "Model yapay sondaj ve deprem verileriyle eğitildiği için gerçek sahada kesin sıvılaşma değerlendirmesi olarak kullanılamaz.",
        "Eğitimde bulunmayan zemin ve deprem koşullarında modelin doğruluğu ve sıvılaşma olan tabakaları yakalama başarısı düşebilir.",
        "Yeraltı su seviyesi ve SPT ölçümlerindeki hatalar tahminleri etkileyebilir; mühendislik incelemesi gereklidir.",
    ],
)
