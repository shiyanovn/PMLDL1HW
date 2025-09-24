import streamlit as st
import requests

st.title('Онлайн-классификатор опухолей')
features = []
for i in range(30):
    features.append(st.number_input(f'Feature {i+1}', 0.0))

if st.button('Predict'):
    response = requests.post(
        "http://api:8000/predict",
        json={'data': features}
    )
    st.write(f"Prediction: {response.json()['prediction']}")
