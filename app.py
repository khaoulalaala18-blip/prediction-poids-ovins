import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Prédiction du poids des ovins")

st.title("Prédiction du poids des ovins")
st.write("Estimation du poids à partir des mesures corporelles.")

# Charger le modèle
model = joblib.load("modele_prediction_ovins.pkl")

st.subheader("Mesures corporelles de l'ovin")

h1 = st.number_input("Wither Height (cm)", value=54.0)
h2 = st.number_input("Croup Height (cm)", value=53.5)
l = st.number_input("Body Length (cm)", value=50.0)
d = st.number_input("Chest Depth (cm)", value=24.0)
c = st.number_input("Chest Circumference (cm)", value=74.0)
w = st.number_input("Chest Width Behind Shoulders (cm)", value=13.5)
t = st.number_input("Head Length (cm)", value=14.0)

if st.button("Prédire le poids"):
    nouvel_ovin = pd.DataFrame([{
        "Wither_Height": h1,
        "Croup_Height": h2,
        "Body_Length": l,
        "Chest_Depth": d,
        "Chest_Circumference": c,
        "Chest_Width_Behind_Shoulders": w,
        "Head_Length": t
    }])

    resultat = model.predict(nouvel_ovin)
    st.success(f"Poids prédit : {resultat[0]:.2f} kg")
