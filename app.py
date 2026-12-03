from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.express as px
import folium
from streamlit_folium import st_folium

# ==========================================
# 1. PAGE CONFIG & THEME STYLING
# ==========================================
st.set_page_config(
    page_title="Smart Delivery Time Prediction OS",
    page_icon="🚚",
    layout="wide"
)

# Initialize Session State
if "theme" not in st.session_state:
    st.session_state["theme"] = "Dark"
if "language" not in st.session_state:
    st.session_state["language"] = "English"
if "notifications" not in st.session_state:
    st.session_state["notifications"] = True

is_dark = st.session_state["theme"] == "Dark"
bg_color = "#0E1117" if is_dark else "#F8FAFC"
card_bg = "#161B26" if is_dark else "#FFFFFF"
text_color = "#F9FAFB" if is_dark else "#1E293B"
border_color = "#262D3D" if is_dark else "#E2E8F0"

st.markdown(f"""
    <style>
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}
    .block-container {{
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
    }}
    header {{
        visibility: hidden;
    }}
    /* Custom Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: {"#0B0F17" if is_dark else "#F1F5F9"};
        border-right: 1px solid {border_color};
        padding-top: 1.5rem;
    }}
    .sidebar-brand {{
        font-size: 1.15rem;
        font-weight: 800;
        color: #F97316;
        margin-bottom: 0.25rem;
        letter-spacing: 0.05em;
    }}
    .sidebar-subtitle {{
        font-size: 0.78rem;
        color: {"#9CA3AF" if is_dark else "#64748B"};
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 1.5rem;
    }}
    .sub-orange {{
        color: #F97316;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }}
    .kpi-card {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }}
    .kpi-label {{
        color: {"#D1D5DB" if is_dark else "#475569"};
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }}
    .kpi-value {{
        color: {text_color};
        font-size: 1.85rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }}
    .badge-green {{
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }}
    .badge-orange {{
        background-color: rgba(249, 115, 22, 0.15);
        color: #FB923C;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }}
    div.stButton > button {{
        background: linear-gradient(135deg, #F97316 0%, #EA580C 100%);
        color: #FFFFFF;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        width: 100%;
        margin-top: 0.5rem;
    }}
    div.stButton > button:hover {{
        background: linear-gradient(135deg, #EA580C 0%, #C2410C 100%);
        color: #FFFFFF;
    }}
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD & CLEAN DATA + MODEL
# ==========================================
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "train.csv").exists() and (Path(__file__).resolve().parent / "train.csv").exists():
    ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "train.csv"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return float(6371.0 * 2 * np.arcsin(np.sqrt(a)))


@st.cache_data
def load_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"NaN": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})

    column_mapping = {
        "Delivery_person_Age": "Driver_Age",
        "Delivery_person_Ratings": "Driver_Rating",
        "Weatherconditions": "Weather",
        "Weather_conditions": "Weather",
        "Road_traffic_density": "Traffic",
        "Type_of_vehicle": "Vehicle_Type",
        "multiple_deliveries": "Multiple_Deliveries",
        "Festival": "Festival",
        "City": "City",
        "Time_taken(min)": "Delivery_Time",
        "Time_taken (min)": "Delivery_Time",
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

    if "Weather" in df.columns:
        df["Weather"] = df["Weather"].str.replace("conditions ", "", regex=False).str.strip()
    if "City" in df.columns:
        df["City"] = df["City"].replace({"Metropolitian": "Metropolitan"})
    if "Delivery_Time" in df.columns and df["Delivery_Time"].dtype == "object":
        df["Delivery_Time"] = df["Delivery_Time"].str.replace("(min)", "", regex=False).str.strip()

    for col in ["Driver_Age", "Driver_Rating", "Multiple_Deliveries", "Delivery_Time",
                "Restaurant_latitude", "Restaurant_longitude",
                "Delivery_location_latitude", "Delivery_location_longitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    lat_lon = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]
    if "Distance" not in df.columns and all(c in df.columns for c in lat_lon):
        lat1 = np.radians(df["Restaurant_latitude"])
        lon1 = np.radians(df["Restaurant_longitude"])
        lat2 = np.radians(df["Delivery_location_latitude"])
        lon2 = np.radians(df["Delivery_location_longitude"])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        df["Distance"] = 6371.0 * 2 * np.arcsin(np.sqrt(a))
        df = df[(df["Distance"] > 0) & (df["Distance"] <= 60)]

    df = df.dropna(subset=["Delivery_Time"])
    df = df[df["Delivery_Time"] > 0]

    if "Order_Date" in df.columns:
        df["Order_Date_Parsed"] = pd.to_datetime(df["Order_Date"], dayfirst=True, errors="coerce")

    return df


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def predict_eta(bundle, input_dict: dict) -> float:
    pipeline = bundle["pipeline"]
    expected_features = bundle["features"]
    input_df = pd.DataFrame([input_dict])
    for feat in expected_features:
        if feat not in input_df.columns:
            input_df[feat] = np.nan
    input_df = input_df[expected_features]
    return float(pipeline.predict(input_df)[0])


if not DATA_PATH.exists():
    st.error(f"Dataset not found at `{DATA_PATH}`. Please place `train.csv` in your project root folder.")
    st.stop()

df = load_and_clean_data(DATA_PATH)
model_bundle = load_model(MODEL_PATH)

# ==========================================
# 3. SIDEBAR NAVIGATION & SETTINGS
# ==========================================
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🚚 Smart Delivery OS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">Next-Gen Logistics Intelligence</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("**MAIN NAVIGATION**")
    selected_tab = st.radio(
        "Main Navigation",
        ["📊 Dashboard", "🚚 Live Tracking & Predictor", "📈 Dataset Analytics"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("**SETTINGS & PREFERENCES**")
    st.session_state["theme"] = st.selectbox("🎨 Theme Mode", ["Dark", "Light"], index=0 if st.session_state["theme"] == "Dark" else 1)
    st.session_state["language"] = st.selectbox("🌐 Language", ["English", "Hindi (हिन्दी)", "Spanish (Español)"])
    st.session_state["notifications"] = st.checkbox("🔔 Zomato/Swiggy Notifications", value=st.session_state["notifications"])
    
    if st.session_state["theme"] != ("Dark" if is_dark else "Light"):
        st.rerun()

# ==========================================
# 4. MAIN VIEWS SWITCHING
# ==========================================
if selected_tab == "📊 Dashboard":
    st.title("📊 Delivery Operations Dashboard")
    st.markdown("Overview of key performance metrics, regional order densities, and delivery analytics.")

    avg_time = df["Delivery_Time"].mean()
    total_orders = len(df)
    avg_rating = df["Driver_Rating"].mean() if "Driver_Rating" in df.columns else 4.63

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">⏱️ Avg Delivery Time</div>
                <div class="kpi-value">{avg_time:.1f} min</div>
                <span class="badge-green">↓ Optimized Baseline</span>
            </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">📦 Total Valid Orders</div>
                <div class="kpi-value">{total_orders:,}</div>
                <span class="badge-green">↑ Cleaned Dataset</span>
            </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">⭐ Avg Driver Rating</div>
                <div class="kpi-value">{avg_rating:.2f} / 5</div>
                <span class="badge-green">↑ High Satisfaction</span>
            </div>
        """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📍 Order Distribution by City")
        city_col = next((c for c in ["City", "city"] if c in df.columns), None)
        if city_col:
            city_counts = df[city_col].dropna().value_counts().reset_index()
            city_counts.columns = ["City", "Orders"]
            fig_city = px.bar(city_counts, x="City", y="Orders", color_discrete_sequence=["#F97316"])
            fig_city.update_layout(plot_bgcolor=card_bg, paper_bgcolor=card_bg, font_color=text_color, margin=dict(t=20, b=20))
            st.plotly_chart(fig_city, width="stretch")
    with c2:
        st.subheader("📈 Daily Order Volume Trend")
        if "Order_Date_Parsed" in df.columns:
            daily_trend = df.dropna(subset=["Order_Date_Parsed"]).groupby("Order_Date_Parsed").size().reset_index(name="Orders").sort_values("Order_Date_Parsed")
            fig_trend = px.line(daily_trend, x="Order_Date_Parsed", y="Orders", color_discrete_sequence=["#34D399"])
            fig_trend.update_layout(plot_bgcolor=card_bg, paper_bgcolor=card_bg, font_color=text_color, margin=dict(t=20, b=20))
            st.plotly_chart(fig_trend, width="stretch")

elif selected_tab == "🚚 Live Tracking & Predictor":
    st.title("🚚 Live Tracking & ETA Predictor")
    
    if model_bundle is None:
        st.warning("Trained model not found at `models/random_forest.joblib`. Run `python train_model.py` first.")
    else:
        valid_geo = df.dropna(subset=["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"])
        valid_geo = valid_geo[(valid_geo["Restaurant_latitude"].abs() > 1) & (valid_geo["Delivery_location_latitude"].abs() > 1)]

        sample_idx = st.selectbox(
            "📍 Load Sample Order Route from Dataset",
            options=range(min(25, len(valid_geo))),
            format_func=lambda i: (
                f"Order #{valid_geo.iloc[i].get('ID', i)} — "
                f"{valid_geo.iloc[i].get('City', 'City')} | "
                f"{valid_geo.iloc[i]['Distance']:.2f} km | "
                f"Actual: {valid_geo.iloc[i]['Delivery_Time']:.0f} min"
            )
        )
        sample_row = valid_geo.iloc[sample_idx]

        col_d, col_e, col_o = st.columns(3)

        with col_d:
            st.markdown('<div class="sub-orange">Driver & Progress Details</div>', unsafe_allow_html=True)
            driver_age = st.slider("Driver Age", 18, 60, int(sample_row.get("Driver_Age", 28)) if pd.notna(sample_row.get("Driver_Age")) else 28)
            driver_rating = st.slider("Driver Rating", 1.0, 5.0, float(sample_row.get("Driver_Rating", 4.6)) if pd.notna(sample_row.get("Driver_Rating")) else 4.6, 0.05)
            multi_choice = st.selectbox("Multiple Deliveries Assigned", ["0 (Single Delivery)", "1", "2", "3"])
            multiple_deliveries = int(multi_choice.split(" ")[0])
            trip_progress = st.slider("🛵 Live Rider Progress (%)", 0, 100, 35, 5)

        with col_e:
            st.markdown('<div class="sub-orange">Environment & Vehicle</div>', unsafe_allow_html=True)
            weather_options = sorted(df["Weather"].dropna().unique().tolist()) if "Weather" in df.columns else ["Sunny", "Cloudy", "Fog", "Windy", "Stormy"]
            row_w = sample_row.get("Weather", "Sunny")
            weather = st.selectbox("Weather Condition", weather_options, index=weather_options.index(row_w) if row_w in weather_options else 0)

            traffic_options = ["Low", "Medium", "High", "Jam"]
            row_t = sample_row.get("Traffic", "Medium")
            traffic = st.selectbox("Road Traffic Density", traffic_options, index=traffic_options.index(row_t) if row_t in traffic_options else 1)

            vehicle_options = sorted(df["Vehicle_Type"].dropna().unique().tolist()) if "Vehicle_Type" in df.columns else ["motorcycle", "scooter", "bicycle"]
            row_v = sample_row.get("Vehicle_Type", "motorcycle")
            vehicle_type = st.selectbox("Type of Vehicle", vehicle_options, index=vehicle_options.index(row_v) if row_v in vehicle_options else 0)

        with col_o:
            st.markdown('<div class="sub-orange">GPS Coordinates & Location</div>', unsafe_allow_html=True)
            rest_lat = st.number_input("Restaurant Latitude", value=float(sample_row["Restaurant_latitude"]), format="%.5f")
            rest_lon = st.number_input("Restaurant Longitude", value=float(sample_row["Restaurant_longitude"]), format="%.5f")
            cust_lat = st.number_input("Delivery Latitude", value=float(sample_row["Delivery_location_latitude"]), format="%.5f")
            cust_lon = st.number_input("Delivery Longitude", value=float(sample_row["Delivery_location_longitude"]), format="%.5f")

            city_options = sorted(df["City"].dropna().unique().tolist()) if "City" in df.columns else ["Metropolitan", "Urban", "Semi-Urban"]
            row_c = sample_row.get("City", "Metropolitan")
            city = st.selectbox("City Type", city_options, index=city_options.index(row_c) if row_c in city_options else 0)
            festival = st.selectbox("Festival Rush?", ["No", "Yes"], index=1 if sample_row.get("Festival") == "Yes" else 0)

        distance_km = max(0.2, haversine_km(rest_lat, rest_lon, cust_lat, cust_lon))
        frac = trip_progress / 100.0
        rider_lat = rest_lat + (cust_lat - rest_lat) * frac
        rider_lon = rest_lon + (cust_lon - rest_lon) * frac
        remaining_km = distance_km * (1.0 - frac)

        input_dict = {
            "Driver_Age": driver_age,
            "Driver_Rating": driver_rating,
            "Weather": weather,
            "Traffic": traffic,
            "Vehicle_Type": vehicle_type,
            "Multiple_Deliveries": multiple_deliveries,
            "Festival": festival,
            "City": city,
            "Distance": distance_km,
        }
        total_est_min = predict_eta(model_bundle, input_dict)
        remaining_min = max(0.0, total_est_min * (1.0 - frac))

        if st.session_state["notifications"]:
            if traffic in ["High", "Jam"] or weather in ["Stormy", "Sandstorms"]:
                st.markdown(f"""
                    <div style="background-color: rgba(249, 115, 22, 0.15); border: 1px solid #F97316; padding: 12px; border-radius: 8px; margin-bottom: 1rem;">
                        <strong>🔔 Zomato/Swiggy Alert:</strong> Delivery may be delayed due to <strong>{traffic.lower()} traffic</strong> and <strong>{weather.lower()}</strong> weather. Estimated arrival updated!
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div style="background-color: rgba(16, 185, 129, 0.15); border: 1px solid #10B981; padding: 12px; border-radius: 8px; margin-bottom: 1rem;">
                        <strong>🔔 Zomato/Swiggy Notification:</strong> Order on track! Rider will reach your doorstep in approximately <strong>{remaining_min:.1f} minutes</strong>.
                    </div>
                """, unsafe_allow_html=True)

        map_col, status_col = st.columns([2, 1])

        with map_col:
            center_lat = (rest_lat + cust_lat) / 2
            center_lon = (rest_lon + cust_lon) / 2
            m = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")

            folium.Marker([rest_lat, rest_lon], tooltip="Restaurant Pickup", icon=folium.Icon(color="orange", icon="cutlery", prefix="fa")).add_to(m)
            folium.Marker([cust_lat, cust_lon], tooltip="Customer Drop-off", icon=folium.Icon(color="green", icon="home", prefix="fa")).add_to(m)
            
            # Explicit Rider Marker Position
            folium.Marker([rider_lat, rider_lon], tooltip=f"Delivery Rider Live Location ({remaining_min:.1f} min away)", icon=folium.Icon(color="blue", icon="motorcycle", prefix="fa")).add_to(m)

            folium.PolyLine([[rest_lat, rest_lon], [rider_lat, rider_lon]], color="#10B981", weight=5, opacity=0.9).add_to(m)
            folium.PolyLine([[rider_lat, rider_lon], [cust_lat, cust_lon]], color="#F97316", weight=4, opacity=0.8, dash_array="8").add_to(m)

            st_folium(m, width=700, height=410)

        with status_col:
            st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">⏱️ REMAINING ETA</div>
                    <div class="kpi-value">{remaining_min:.1f} min</div>
                    <span class="badge-orange">Total Est: {total_est_min:.1f} min</span>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">🛣️ DISTANCE LEFT</div>
                    <div class="kpi-value">{remaining_km:.2f} km</div>
                    <span class="badge-green">{trip_progress}% completed</span>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">📍 RIDER LIVE COORDINATES</div>
                    <div style="font-size:0.95rem; font-weight:600; margin-bottom:0.35rem;">{rider_lat:.4f}, {rider_lon:.4f}</div>
                    <span class="badge-green">{city} • {traffic} Traffic • {weather}</span>
                </div>
            """, unsafe_allow_html=True)

elif selected_tab == "📈 Dataset Analytics":
    st.title("📊 Dataset Analytics & Impact Analysis")
    c1, c2 = st.columns(2)

    time_col = next((c for c in ["Delivery_Time", "Time_taken (min)", "Time_taken(min)"] if c in df.columns), None)

    with c1:
        st.subheader("🚦 Traffic Impact on Delivery Time")
        traffic_col = next((c for c in ["Traffic", "Road_traffic_density"] if c in df.columns), None)
        if traffic_col and time_col:
            traffic_order = ["Low", "Medium", "High", "Jam"]
            tr_df = df.dropna(subset=[traffic_col]).groupby(traffic_col)[time_col].mean().reindex(traffic_order).dropna().reset_index()
            fig_tr = px.bar(tr_df, x=traffic_col, y=time_col, color_discrete_sequence=["#F97316"])
            fig_tr.update_layout(
                plot_bgcolor=card_bg,
                paper_bgcolor=card_bg,
                font_color=text_color,
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_tr, width="stretch")

    with c2:
        st.subheader("🌦️ Weather Impact on Delivery Time")
        weather_col = next((c for c in ["Weather", "Weather_conditions", "Weatherconditions"] if c in df.columns), None)
        if weather_col and time_col:
            we_df = df.dropna(subset=[weather_col]).groupby(weather_col)[time_col].mean().reset_index().sort_values(time_col)
            fig_we = px.bar(we_df, x=weather_col, y=time_col, color_discrete_sequence=["#34D399"])
            fig_we.update_layout(
                plot_bgcolor=card_bg,
                paper_bgcolor=card_bg,
                font_color=text_color,
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_we, width="stretch")