"""Interactive food-delivery and Indian restaurant dashboard."""
from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Food Delivery Analytics", page_icon="🍔", layout="wide")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TRAFFIC = ["Low", "Medium", "High", "Jam"]

@st.cache_data
def load_delivery():
    return pd.read_csv("data/processed/clean.csv", parse_dates=["order_date"])

@st.cache_data
def load_restaurants(source):
    df = pd.read_csv(source)
    aliases = {"rate":"rating", "aggregate_rating":"rating", "Aggregate rating":"rating",
               "cuisines":"cuisine", "Cuisines":"cuisine", "City":"city", "Location":"locality",
               "approx_cost(for two people)":"cost_for_two", "Average Cost for two":"cost_for_two",
               "approx_cost_for_two":"cost_for_two", "Restaurant Name":"restaurant_name", "name":"restaurant_name",
               "Latitude":"latitude", "Longitude":"longitude"}
    df = df.rename(columns={c: aliases.get(c, c) for c in df.columns})
    for col in ["rating", "cost_for_two", "latitude", "longitude"]:
        if col in df:
            df[col] = pd.to_numeric(df[col].astype(str).str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0], errors="coerce")
    return df

delivery = load_delivery()
st.title("🍔 Indian Food Delivery Analytics")
st.caption("Delivery operations, ETA prediction, and Zomato-style restaurant discovery")
with st.sidebar:
    st.header("Delivery filters")
    city = st.multiselect("City type", sorted(delivery.city.dropna().unique()), default=sorted(delivery.city.dropna().unique()))
    traffic = st.multiselect("Traffic", sorted(delivery.traffic.dropna().unique()), default=sorted(delivery.traffic.dropna().unique()))
    weather = st.multiselect("Weather", sorted(delivery.weather.dropna().unique()), default=sorted(delivery.weather.dropna().unique()))
d = delivery[delivery.city.isin(city) & delivery.traffic.isin(traffic) & delivery.weather.isin(weather)]
if d.empty:
    st.warning("No delivery records match the selected filters."); st.stop()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Orders", f"{len(d):,}"); c2.metric("Avg delivery", f"{d.delivery_time_min.mean():.1f} min")
c3.metric("Avg distance", f"{d.distance_km.mean():.1f} km"); c4.metric("Avg rider rating", f"{d.rider_rating.mean():.2f}")
c5.metric("Slow orders", f"{(d.delivery_time_min > 40).mean() * 100:.1f}%")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Demand", "Delivery performance", "Riders & vehicles", "Predict ETA", "Restaurant explorer", "Model comparison"])
with tab1:
    a, b = st.columns(2)
    a.plotly_chart(px.bar(d.groupby("order_hour").size().reset_index(name="orders"), x="order_hour", y="orders", title="Orders by hour"), use_container_width=True)
    b.plotly_chart(px.line(d.groupby("order_date").size().reset_index(name="orders"), x="order_date", y="orders", title="Daily orders"), use_container_width=True)
    heat = d.pivot_table(index="day_of_week", columns="order_hour", values="order_id", aggfunc="count").reindex(DAYS)
    st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd", title="Demand heatmap"), use_container_width=True)
with tab2:
    a, b = st.columns(2)
    t = d.groupby("traffic").delivery_time_min.mean().reindex([x for x in TRAFFIC if x in d.traffic.unique()]).reset_index()
    a.plotly_chart(px.bar(t, x="traffic", y="delivery_time_min", title="Average time by traffic"), use_container_width=True)
    w = d.groupby("weather").delivery_time_min.mean().sort_values(ascending=False).reset_index()
    b.plotly_chart(px.bar(w, x="weather", y="delivery_time_min", title="Average time by weather"), use_container_width=True)
    sample = d.sample(min(2500, len(d)), random_state=1)
    st.plotly_chart(px.scatter(sample, x="distance_km", y="delivery_time_min", color="traffic", hover_data=["city", "vehicle_type"], title="Distance vs delivery time"), use_container_width=True)
with tab3:
    a, b = st.columns(2)
    vehicles = d.groupby("vehicle_type").agg(avg_time=("delivery_time_min", "mean"), orders=("order_id", "count")).reset_index()
    a.plotly_chart(px.bar(vehicles, x="vehicle_type", y="avg_time", hover_data=["orders"], title="Average time by vehicle"), use_container_width=True)
    multi = d.groupby("multiple_deliveries").delivery_time_min.mean().reset_index()
    b.plotly_chart(px.bar(multi, x="multiple_deliveries", y="delivery_time_min", title="Effect of multiple orders"), use_container_width=True)
    st.plotly_chart(px.box(d, x="order_type", y="delivery_time_min", color="city", title="Delivery time by order type"), use_container_width=True)
with tab4:
    model_path = Path("models/best_model.joblib")
    if not model_path.exists():
        model_path = Path("models/rf_model.joblib")
    if not model_path.exists(): st.info("Train the model first: `python src/model.py`")
    else:
        model = joblib.load(model_path); a, b, c = st.columns(3)
        dist = a.slider("Distance (km)", 0.5, 30.0, 5.0); hour = a.slider("Order hour", 0, 23, 20); prep = a.slider("Prep time (min)", 3, 30, 10); rating = a.slider("Rider rating", 1.0, 5.0, 4.6)
        tr = b.selectbox("Traffic", sorted(delivery.traffic.unique())); we = b.selectbox("Weather", sorted(delivery.weather.unique())); fe = b.selectbox("Festival", sorted(delivery.festival.unique())); multi = b.selectbox("Multiple deliveries", [0, 1, 2, 3])
        ve = c.selectbox("Vehicle", sorted(delivery.vehicle_type.unique())); ot = c.selectbox("Order type", sorted(delivery.order_type.unique())); ci = c.selectbox("City type", sorted(delivery.city.unique()))
        row = pd.DataFrame([{"rider_age":28, "rider_rating":rating, "distance_km":dist, "order_hour":hour, "vehicle_condition":1, "multiple_deliveries":multi, "prep_time_min":prep, "weather":we, "traffic":tr, "order_type":ot, "vehicle_type":ve, "city":ci, "festival":fe}])
        st.metric("Predicted delivery time", f"{model.predict(row)[0]:.0f} min"); st.caption("Random Forest trained on the project's cleaned Indian delivery records.")
with tab5:
    st.subheader("Zomato-style restaurant explorer")
    st.info("Add a CSV at `data/raw/zomato.csv` or upload one below. Restaurant listings are analyzed separately from delivery prediction.")
    uploaded = st.file_uploader("Upload Indian restaurant CSV", type="csv"); restaurant_path = Path("data/raw/zomato.csv")
    if uploaded is not None: restaurants = load_restaurants(uploaded)
    elif restaurant_path.exists(): restaurants = load_restaurants(str(restaurant_path))
    else: st.warning("No Zomato restaurant CSV is connected yet."); st.markdown("Expected fields: restaurant name, city/location, cuisine, rating, cost for two, latitude, longitude."); st.stop()
    r = restaurants.copy(); f1, f2, f3 = st.columns(3)
    if "city" in r:
        cities = f1.multiselect("Restaurant city", sorted(r.city.dropna().astype(str).unique()), default=[])
        if cities: r = r[r.city.astype(str).isin(cities)]
    if "cuisine" in r:
        cuisines = f2.multiselect("Cuisine", sorted(r.cuisine.dropna().astype(str).str.split(",").explode().str.strip().unique()), default=[])
        if cuisines: r = r[r.cuisine.astype(str).apply(lambda x: any(c in x for c in cuisines))]
    if "rating" in r:
        min_rating = f3.slider("Minimum rating", 0.0, 5.0, 0.0, 0.1); r = r[r.rating.fillna(0) >= min_rating]
    st.metric("Matching restaurants", f"{len(r):,}"); left, right = st.columns(2)
    if {"latitude", "longitude"}.issubset(r.columns):
        points = r.dropna(subset=["latitude", "longitude"]); right.map(points[["latitude", "longitude"]].rename(columns={"latitude":"lat", "longitude":"lon"}))
    if "rating" in r and "restaurant_name" in r:
        top = r.sort_values("rating", ascending=False).head(15); left.plotly_chart(px.bar(top, x="rating", y="restaurant_name", orientation="h", title="Top-rated restaurants"), use_container_width=True)
    display = [c for c in ["restaurant_name", "city", "locality", "cuisine", "rating", "cost_for_two"] if c in r.columns]
    st.dataframe(r[display].head(500) if display else r.head(500), use_container_width=True)

    st.subheader("Restaurant recommendations")
    rec = r.copy()
    if "rating" in rec.columns:
        rec["recommendation_score"] = rec["rating"].fillna(0)
        if "votes" in rec.columns:
            rec["recommendation_score"] += pd.to_numeric(rec["votes"], errors="coerce").fillna(0).clip(upper=1000) / 10000
        st.dataframe(rec.sort_values("recommendation_score", ascending=False)[display].head(10), use_container_width=True)

    if {"rest_lat", "rest_lon"}.issubset(d.columns):
        st.subheader("Delivery hotspot map")
        hotspots = d.rename(columns={"rest_lat": "lat", "rest_lon": "lon"})[["lat", "lon", "delivery_time_min"]].dropna()
        st.map(hotspots)

with tab6:
    st.subheader("Model comparison")
    metrics_path = Path("reports/model_metrics.json")
    if metrics_path.exists():
        metrics = pd.DataFrame(json.loads(metrics_path.read_text())).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(metrics, use_container_width=True)
        st.plotly_chart(px.bar(metrics, x="Model", y="MAE", title="Mean absolute error: lower is better", text_auto=True), use_container_width=True)
        st.plotly_chart(px.bar(metrics, x="Model", y="R2", title="R² score: higher is better", text_auto=True), use_container_width=True)
    else:
        st.info("Run `python src/model.py` to generate model metrics.")
with st.expander("View filtered delivery data"):
    st.dataframe(d.head(500), use_container_width=True)
