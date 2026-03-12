"""
Session 04 – Streamlit App
Serve the trained Iris Random Forest classifier via a web UI.
Run with: streamlit run app_streamlit.py
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import mlflow
from pathlib import Path
from pre_processing import preprocess
from feat_eng import feature_engineering

# Load preprocessor and model
label = joblib.load(Path(__file__).parent/"artifacts/preprocessor_le.pkl")
model  = joblib.load(Path(__file__).parent/"artifacts/model_logreg.pkl")
# model  = mlflow.sklearn.load_model("models:/../iris_rf/latest")

def main():
    st.title("ASG 04 MD - Beatrice - Spaceship Titanic Model Deployment")

    st.subheader("Passenger Information")

    Name = st.text_input("Name", "Palis")
    id_num = st.text_input("PassengerId", "0001_01")
    cabin = st.text_input("Cabin", "B/10/P")
    HomePlanet = st.selectbox("Home Planet", ["Europa", "Earth", "Mars"])
    cryosleep = st.checkbox("Cryo Sleep")
    destination = st.selectbox("Destination", ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"])
    age = st.number_input("Age", 0, 100, 20)
    vip = st.checkbox("VIP")
    room_service = st.number_input("Room service", 0.0, 20000.0,5.0)
    FoodCourt = st.number_input("Food Court", 0.0, 20000.0, 10.0)
    ShoppingMall = st.number_input("Shopping Mall", 0.0, 20000.0, 5.0)
    Spa = st.number_input("Spa", 0.0, 20000.0, 5.0)
    VRDeck = st.number_input("VR Deck", 0.0, 20000.0, 8.0)

    if st.button("Make Prediction"):
        features = [[Name, id_num, HomePlanet, cryosleep, destination, vip, age, room_service, FoodCourt, ShoppingMall, Spa, VRDeck, cabin]]
        features = pd.DataFrame(features, columns= ['Name','PassengerId','HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Cabin'])
        result = make_prediction(features)
        if result == 1:
            st.success("Passenger Transported ✅")
        else:
            st.error("Passenger Not Transported ❌")


def make_prediction(features):
    feat = feature_engineering(features)
    feature_col = preprocess(feat, False)
    feat = feat[feature_col]
    cat = feat.select_dtypes(include = ["object", "string"]).columns

    for i in cat :
        feat[i] = label[i].transform(feat[i])

    prediction = model.predict(feat)
    return prediction[0]


if __name__ == "__main__":
    main()
