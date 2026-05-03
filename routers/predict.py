from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, Field
import numpy as np

app = FastAPI()
router = APIRouter()

REPO_ID = "miguelpaixao2004/fraud-detector-v1"
_model = None

def get_model():
    global _model
    if _model is None:
        from ..models_utils import load_model
        _model = load_model(REPO_ID)
    return _model


class PredictInput(BaseModel):
    valor_transacao: float = Field(gt=0, description="Valor em reais")
    hora_transacao: int = Field(ge=0, le=23, description="Hora do dia")
    distancia_ultima_compra: float = Field(ge=0, description="Distância em km")
    tentativas_senha: int = Field(ge=1, description="Tentativas de senha")
    pais_diferente: int = Field(ge=0, le=1, description="1 se país diferente")


class PredictOutput(BaseModel):
    prediction: int
    probability: float
    label: str
    model_version: str


@router.post("/predict", response_model=PredictOutput)
async def predict(input: PredictInput):
    model = get_model()

    features = np.array([[
        input.valor_transacao,
        input.hora_transacao,
        input.distancia_ultima_compra,
        input.tentativas_senha,
        input.pais_diferente
    ]])

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])
    label = "fraude" if prediction == 1 else "legítimo"

    return PredictOutput(
        prediction=prediction,
        probability=round(probability, 4),
        label=label,
        model_version=REPO_ID
    )

@router.get("/health")
async def health():
    try:
        model = get_model()
        test_input = np.zeros((1, 5))
        model.predict(test_input)
        model_status = "ok"
        model_info = REPO_ID
    except Exception as e:
        model_status = "degraded"
        model_info = str(e)

    return {
        "api": "ok",
        "model": model_status,
        "model_repo": model_info
    }