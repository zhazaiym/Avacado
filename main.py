from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel


model = joblib.load('log_model (2).pkl')
scaler = joblib.load('scalers.pkl')

avacado_app = FastAPI()

class AvacadoSchema(BaseModel):
    firmness: float
    hue: int
    saturation: int
    brightness: int
    color_category: str
    sound_db: int
    weight_g: int
    size_cm3: int


@avacado_app.post('/predict/', response_model=dict)
async def avacado_photo(avacado: AvacadoSchema):
    avacado_dict =avacado.dict()

    avacado_color = avacado_dict.pop('color_category')
    avacado_color_1_0 = [
        1 if avacado_color == 'dark_green' else 0,
        1 if avacado_color == 'green' else 0,
        1 if avacado_color == 'purple' else 0
    ]


    avacado_data = (list(avacado_dict.values()) + avacado_color_1_0 )

    scaled_data = scaler.transform([avacado_data])
    pred = model.predict(scaled_data)[0]
    labels = {
        0: 'hard',
        1: 'pre-conditioned',
        2: 'breaking',
        3: 'firm-ripe',
        4: 'ripe',
    }

    pred = labels[int(pred)]
    return {'predict': pred}

if __name__ == '__main__':
    uvicorn.run(avacado_app, host='127.0.0.1', port=8008)