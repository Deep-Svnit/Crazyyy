from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
import torch
import torch.nn.functional as F

MODEL_NAME = "TheDeepDas/Medhavi"

# -----------------------------
# Load once at startup
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Ensure label metadata (defensive)
model.config.id2label = {
    0: "SAFE",
    1: "INJECTION"
}
model.config.label2id = {
    "SAFE": 0,
    "INJECTION": 1
}

model.eval()

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Medhavi Prompt Analyzer")

class AnalyzeRequest(BaseModel):
    prompt: str

class AnalyzeResponse(BaseModel):
    label: str
    score: float


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    inputs = tokenizer(
        req.prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)

    score, pred = torch.max(probs, dim=-1)

    label = model.config.id2label[pred.item()]

    return {
        "label": label,
        "score": float(score.item())
    }