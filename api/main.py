from fastapi import FastAPI
from catboost import CatBoostRegressor
import pandas as pd
from pydantic import BaseModel # описывает какие признаки передаем в API

app = FastAPI()

model = CatBoostRegressor()
model.load_model("models/catboost_model_diamonds.cbm")

# создадим класс Pydantic, какие данные мы передаем API
class Diamond(BaseModel):
    carat: float
    cut: str
    color: str
    clarity: str
    depth: float
    table: float
    x: float
    y: float
    z: float

@app.post("/predict") # POST - мы отправляем данные на сервер (на адрес /predict)
def predict(diamond: Diamond): # ожидать объект с параметрами Diamond'а
    data = pd.DataFrame([diamond.model_dump()]) # превращаем полученные данные JSON в df pandas
    prediction = model.predict(data)[0] # отдаем на предикт уже обученной модели и забираем первый результат

    return {"predicted_price": prediction} # результат снова в виде JSON

@app.get("/") # GET - получить сообщение
def home():
    return {"message": "Diamonds API is running"}
