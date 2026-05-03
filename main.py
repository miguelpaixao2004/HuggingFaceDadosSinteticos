import time
import joblib
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, Field  
from huggingface_hub import hf_hub_download
import routers.predict

app = FastAPI()

app.include_router(routers.predict.router, prefix="/ml", tags=["ML"])

def load_model(repo_id: str, filename: str = "model.pkl", force_download: bool = False):
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        force_download=force_download
    )
    model = joblib.load(local_path)
    origem = "Hub (forçado)" if force_download else "cache local"
    print(f"✅ Modelo carregado de: {origem} ({local_path})")
    return model

repo = "miguelpaixao2004/fraud-detector-v1"

print("--- 1ª Chamada (Download inicial) ---")
inicio = time.time()
model_1 = load_model(repo_id=repo)
print(f"Tempo gasto: {time.time() - inicio:.4f} segundos\n")

print("--- 2ª Chamada (Usando Cache) ---")
inicio = time.time()
model_2 = load_model(repo_id=repo)
print(f"Tempo gasto: {time.time() - inicio:.4f} segundos\n")

print("--- 3ª Chamada (Forçando Download) ---")
inicio = time.time()
model_3 = load_model(repo_id=repo, force_download=True)
print(f"Tempo gasto: {time.time() - inicio:.4f} segundos\n")