# Avtomobil narxini baholash (ko'p o'zgaruvchili chiziqli regressiya)
# Abduraxmonov Shermuxammadjon, 073-24 guruh

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Bajardi: Abduraxmonov Shermuxammadjon, guruh 073-24")

# datasetni ochib olamiz (qayerdan ishga tushirsam ham topishi uchun)
papka = os.path.dirname(os.path.abspath(__file__))
fayl = os.path.join(papka, "car_details.csv")
df_raw = pd.read_csv(fayl)

print("\nJadvalning boshidagi 5 ta qatori:")
print(df_raw[["name", "year", "km_driven", "engine", "selling_price"]].head())
print("Hamma qatorlar soni:", len(df_raw))

# kerakli ustunlarni olib bo'sh joylari bor qatorlarni o'chiramiz
df = df_raw[["name", "year", "km_driven", "engine", "selling_price"]].dropna().copy()

# engine ustunida " CC" yozuvi bor ekan, shuni olib tashlab songa o'tkazamiz
df["engine"] = df["engine"].astype(str).str.replace(" CC", "", regex=False).astype(float)

df = df[df["km_driven"] <= 500000]

# narxni Hindiston rupiyasidan (INR) AQSh dollariga (USD) o'tkazamiz (1 USD ≈ 84 INR)
df["selling_price"] = df["selling_price"] / 84

# mashina nomi ichidan brend (1-so'z) va modelini (dastlabki 2 ta so'z) ajratib olamiz
df["brand"] = df["name"].str.split().str[0]
df["car_model"] = df["name"].str.split().str[:2].str.join(" ")

# matnli ustunlarni (brand, car_model) one-hot encoding orqali 0 va 1 ga o'tkazamiz
X = pd.get_dummies(
    df[["year", "km_driven", "engine", "brand", "car_model"]],
    drop_first=True,
)
y = df["selling_price"]
print("Tozalangandan keyin qolgan qatorlar:", len(df))
print("Noyob brendlar soni:", df["brand"].nunique())
print("Noyob modellar soni:", df["car_model"].nunique())
print("\nQisqacha statistika:")
print(df[["year", "km_driven", "engine", "selling_price"]].describe().round(2))

# ma'lumotni 80% o'qitish va 20% tekshirish test uchun bo'lamiz
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nO'qitish uchun (train): {len(X_train)} ta")
print(f"Tekshirish uchun (test): {len(X_test)} ta")

# chiziqli regressiya modelini log-narxda o'qitamiz (shunda narx hech qachon minusga tushmaydi)
model = LinearRegression()
model.fit(X_train, np.log1p(y_train))

# test qismida narxlarni taxmin qilib, expm1 orqali yana asl narxga qaytaramiz
y_pred = np.expm1(model.predict(X_test))

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n Model natijalari va asosiy koeffitsiyentlar (log-narx) ")
print(f"Ozod had (b0): {model.intercept_:,.4f}")
for ustun, k in zip(X.columns[:3], model.coef_[:3]):
    print(f"  {ustun} koeffitsiyenti: {k:,.6f}")
print(f"  Qo'shimcha brend va model ustunlari soni: {len(X.columns) - 3} ta")

print("\nChiqqan asosiy log-formula:")
print(
    f"ln(1 + Narx) = {model.intercept_:,.4f} "
    f"+ ({model.coef_[0]:,.4f})*year "
    f"+ ({model.coef_[1]:,.6f})*km_driven "
    f"+ ({model.coef_[2]:,.6f})*engine + (brend/model ta'siri)"
)

print("\nXatolik va aniqlik ko'rsatkichlari (USD):")
print(f"  MAE:  ${mae:,.2f}")
print(f"  MSE:  {mse:,.2f}")
print(f"  RMSE: ${rmse:,.2f}")
print(f"  R^2:  {r2:.4f} ({r2 * 100:.2f}%)")
print(f"  Eng kichik bashorat narxi: ${y_pred.min():,.0f} (minus yo'q!)")

# endi o'zimizdan 3 ta mashina kiritib narxini tekshirib ko'ramiz
# dvigatel hajmi bu jadvalda CC da berilgan (masalan 2000 CC = 2.0 litr)
yangi_avto = pd.DataFrame(
    [
        {"year": 2020, "km_driven": 45000, "engine": 2393.0, "brand": "Toyota", "car_model": "Toyota Innova"},
        {"year": 2018, "km_driven": 60000, "engine": 1396.0, "brand": "Hyundai", "car_model": "Hyundai i20"},
        {"year": 2015, "km_driven": 120000, "engine": 1248.0, "brand": "Maruti", "car_model": "Maruti Swift"},
    ]
)
yangi_avto_kod = pd.get_dummies(yangi_avto).reindex(columns=X.columns, fill_value=0)
taxmin_narx = np.expm1(model.predict(yangi_avto_kod))

print("\n Yangi mashinalar uchun bashorat (USD)")
for i, qator in yangi_avto.iterrows():
    print(
        f"{qator['car_model']} | Yili: {int(qator['year'])}, Probeg: {int(qator['km_driven']):,} km, "
        f"Motor: {int(qator['engine'])} CC -> Taxminiy narx: ${taxmin_narx[i]:,.0f}"
    )

# grafiklarni chizib rasm qilib saqlab qo'yamiz 
plt.figure(figsize=(12, 5))

# chap grafik: haqiqiy narx bilan model topgan narxni solishtirish
plt.subplot(1, 2, 1)
plt.scatter(y_test / 1e3, y_pred / 1e3, alpha=0.4, color="royalblue", edgecolors="none", label="Test nuqtalari")
eng_katta = max(y_test.max(), y_pred.max()) / 1e3
plt.plot([0, eng_katta], [0, eng_katta], color="red", linestyle="--", linewidth=2, label="Ideal chiziq (y = x)")
plt.title(f"Haqiqiy va bashorat narxlar (R² = {r2:.2f})")
plt.xlabel("Haqiqiy narx (ming $)")
plt.ylabel("Bashorat narxi (ming $)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)

# o'ng grafik: boshidagi 20 ta test mashinasini yaqindan ko'rish
plt.subplot(1, 2, 2)
soni = 20
x_son = np.arange(soni)
plt.plot(x_son, y_test.values[:soni] / 1e3, marker="o", label="Haqiqiy narx", color="green")
plt.plot(x_son, y_pred[:soni] / 1e3, marker="x", linestyle="--", label="Bashorat narxi", color="darkorange")
plt.title("Boshidagi 20 ta test mashinasi bo'yicha taqqoslash")
plt.xlabel("Mashina raqami")
plt.ylabel("Narx (ming $)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
rasm1 = os.path.join(papka, "natija_grafik.png")
plt.savefig(rasm1, dpi=150)
print("\nGrafik saqlandi:", rasm1)

# yana bitta grafik: yil, probeg va motor hajmi narxga qanday ta'sir qilishini ko'rsatadi
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].scatter(df["year"], df["selling_price"] / 1e3, alpha=0.25, color="teal")
axes[0].set_title("Yili va narxi")
axes[0].set_xlabel("Yil")
axes[0].set_ylabel("Narx (ming $)")
axes[0].grid(True, linestyle=":", alpha=0.5)

axes[1].scatter(df["km_driven"] / 1e3, df["selling_price"] / 1e3, alpha=0.25, color="purple")
axes[1].set_title("Probeg va narx")
axes[1].set_xlabel("Probeg (ming km)")
axes[1].set_ylabel("Narx (ming $)")
axes[1].grid(True, linestyle=":", alpha=0.5)

axes[2].scatter(df["engine"], df["selling_price"] / 1e3, alpha=0.25, color="coral")
axes[2].set_title("Motor hajmi va narx")
axes[2].set_xlabel("Motor (CC)")
axes[2].set_ylabel("Narx (ming $)")
axes[2].grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
rasm2 = os.path.join(papka, "belgilar_grafik.png")
plt.savefig(rasm2, dpi=150)
print("Ikkinchi grafik saqlandi:", rasm2)


