from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

with open('/models/model.pkl', 'rb') as f:
    model = pickle.load(f)

class InputData(BaseModel):
    data: list

@app.post('/predict')
def predict(input_data: InputData):
    arr = np.array(input_data.data).reshape(1, -1)
    pred = model.predict(arr)[0]
    return {"prediction": int(pred)}
