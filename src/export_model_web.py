"""Export a transparent linear model and summary tables for the web demo (docs/model.json).
Run after clean_data.py:  python src/export_model_web.py"""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

NUM = ["distance_km", "prep_time_min", "multiple_deliveries", "rider_rating", "rider_age", "vehicle_condition"]
CAT = ["traffic", "weather", "vehicle_type", "festival", "order_type", "city", "hour_bucket"]


def bucket(h):
    if h <= 5 or h == 23:
        return "Night"
    return "Morning" if h <= 10 else "Lunch" if h <= 14 else "Afternoon" if h <= 18 else "Dinner"


df = pd.read_csv("data/processed/clean.csv")
df["hour_bucket"] = df.order_hour.apply(bucket)
n0 = len(df)
df = df[~df[CAT].isin(["Unknown"]).any(axis=1)]
print(f"Rows used: {len(df)} of {n0} (rows with unknown categories dropped)")

X = pd.get_dummies(df[NUM + CAT], columns=CAT, drop_first=True).astype(float)
y = df["delivery_time_min"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(Xtr, ytr)
pred = lr.predict(Xte)
coef = dict(zip(X.columns, lr.coef_))

model = {
    "intercept": round(float(lr.intercept_), 3),
    "num": {c: {"coef": round(float(coef[c]), 4), "mean": round(float(df[c].mean()), 3),
                "min": round(float(df[c].min()), 2), "max": round(float(df[c].max()), 2)} for c in NUM},
    "cat": {},
    "mae": round(float(mean_absolute_error(yte, pred)), 2),
    "r2": round(float(r2_score(yte, pred)), 3),
    "n": int(len(df)),
    "avg_time": round(float(y.mean()), 1),
    "by_traffic": df.groupby("traffic").delivery_time_min.mean().round(1).to_dict(),
    "by_weather": df.groupby("weather").delivery_time_min.mean().round(1).to_dict(),
    "hourly": df.groupby("order_hour").size().reindex(range(24), fill_value=0).tolist(),
}
for c in CAT:
    levels = sorted(df[c].unique())
    model["cat"][c] = {"levels": {l: round(float(coef.get(f"{c}_{l}", 0.0)), 3) for l in levels},
                       "default": df[c].mode().iloc[0]}

Path("docs").mkdir(exist_ok=True)
Path("docs/model.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
print(f"Saved docs/model.json | test MAE {model['mae']} min | R2 {model['r2']}")