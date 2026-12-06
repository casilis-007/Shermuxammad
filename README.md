# Avtomobil narxini baholash (Ko'p o'zgaruvchili chiziqli regressiya)

- **Talaba:** Abduraxmonov Shermuxammadjon Eminjon o'g'li
- **Guruh:** 073-24
- **Fan:** Sun'iy intellekt asoslari (5-mavzu)
- **Dataset:** CarDekho Vehicle Dataset (`car_details.csv`)

## Ishga tushirish

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib
python car_price_template.py
```

## Asosiy natijalar
- Tozalangan ma'lumotlar: `7904` ta avtomobil (80% o'quv / 20% test)
- `R²`: **0.9445 (94.45%)**
- `MAE`: **$1,106.42**
- `RMSE`: **$2,249.00**
