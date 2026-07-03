import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# -----------------------------------
# Load Dataset
# -----------------------------------
df = pd.read_csv("Bike_Sharing_Ridge_Regression_Dataset.csv")

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# -----------------------------------
# Prepare Features
# -----------------------------------
X = df.drop("Bike_Rental_Count", axis=1)

# Fit Scaler
scaler = StandardScaler()
scaler.fit(X)

# -----------------------------------
# Load Trained Model
# -----------------------------------
with open("model_pickle", "rb") as f:
    model = pickle.load(f)

# -----------------------------------
# Streamlit Page
# -----------------------------------
st.set_page_config(
    page_title="Bike Sharing Prediction",
    page_icon="🚲",
    layout="centered"
)

st.title("🚲 Bike Sharing Cost Prediction")
st.write("Predict the number of bike rentals using Ridge Regression.")

st.divider()

# -----------------------------------
# Input Fields
# -----------------------------------

season = st.selectbox(
    "Season",
    [1, 2, 3, 4],
    help="1=Spring, 2=Summer, 3=Fall, 4=Winter"
)

year = st.selectbox(
    "Year",
    [0, 1],
    help="0=2011, 1=2012"
)

month = st.selectbox(
    "Month",
    list(range(1, 13))
)

holiday = st.selectbox(
    "Holiday",
    [0, 1]
)

weekday = st.selectbox(
    "Weekday",
    list(range(7))
)

workingday = st.selectbox(
    "Working Day",
    [0, 1]
)

weather = st.selectbox(
    "Weather",
    [1, 2, 3, 4],
    help="1=Clear, 2=Mist, 3=Light Rain/Snow, 4=Heavy Rain/Snow"
)

temperature = st.slider(
    "Temperature",
    0.10,
    0.90,
    0.50
)

feels_like = st.slider(
    "Feels Like Temperature",
    0.10,
    0.90,
    0.50
)

humidity = st.slider(
    "Humidity",
    0.20,
    0.95,
    0.50
)

windspeed = st.slider(
    "Wind Speed",
    0.00,
    0.60,
    0.20
)

# -----------------------------------
# Prediction
# -----------------------------------

if st.button("Predict Bike Rentals"):

    input_df = pd.DataFrame({
        "Season":[season],
        "Year":[year],
        "Month":[month],
        "Holiday":[holiday],
        "Weekday":[weekday],
        "WorkingDay":[workingday],
        "Weather":[weather],
        "Temperature":[temperature],
        "FeelsLikeTemp":[feels_like],
        "Humidity":[humidity],
        "WindSpeed":[windspeed]
    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    st.success(
        f"🚲 Predicted Bike Rental Count : {prediction[0]:.0f}"
    )

    st.subheader("Input Summary")
    st.dataframe(input_df)