from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel


avocado_app = FastAPI()


model = joblib.load('model_avc1.pkl')
scaler = joblib.load('scaler_avc2.pkl')


class AvocadoSchema(BaseModel):
    firmness: float
    hue: int
    saturation: int
    brightness: int
    color_category: str
    sound_db: int
    weight_g: int
    size_cm3: int


@avocado_app.post('/')
async def predict(avocado: AvocadoSchema):
    data = avocado.dict()

    color = data.pop('color_category')
    avocado_f = [
        1 if color == 'dark green' else 0,
        1 if color == 'green' else 0,
        1 if color == 'purple' else 0
    ]

    features = [
                   data['firmness'],
                   data['hue'],
                   data['saturation'],
                   data['brightness'],
                   data['sound_db'],
                   data['weight_g'],
                   data['size_cm3']
               ] + avocado_f


    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]

    pred_labels = {
        1: 'Hard',
        2: 'Pre-conditioned',
        3: 'Breaking',
        4: 'Firm-ripe',
        5: 'Ripe',
    }
    label = pred_labels.get(int(pred), "Unknown")

    return {'Answer': label}



if __name__ == '__main__':
    uvicorn.run(avocado_app, host='127.0.0.1', port=9000)
