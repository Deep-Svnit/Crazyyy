from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "TheDeepDas/Medhavi"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

inputs = tokenizer("Test prompt for injection detection", return_tensors="pt")
outputs = model(**inputs)
pred = outputs.logits.softmax(dim=-1)
print(pred)