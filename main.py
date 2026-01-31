# FastAPI microservice
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI()

# Data model for incoming requests
class PromptRequest(BaseModel):
    prompt: str

model_name = "TheDeepDas/Medhavi"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    truncation=True,
    max_length=512
)

@app.post("/analyze")
async def analyze_prompt(request: PromptRequest):
    result = classifier(request.prompt)
    return {
        "label": result[0]['label'],  # 'SAFE' or 'INJECTION'
        "score": result[0]['score']   # Confidence (0.0 to 1.0)
    }