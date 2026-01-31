# Deploying the Prompt-Injection Detector

This project bundles a fine-tuned DeBERTa model together with a FastAPI microservice. The docs below show how to publish the model weights to the Hugging Face Hub so you can consume them anywhere via `transformers` (including the `main.py` FastAPI service).

## 1. Prepare your environment

1. Create and activate a Python environment (optional but recommended).
2. Install the project dependencies:

```powershell
pip install -r requirements.txt
```

3. Authenticate with Hugging Face (this persists a token for the CLI and the upload script):

```powershell
huggingface-cli login
```

## 2. Publish the local model folder

Run the helper script to push the `/model` directory to a model repository on the Hub (replace `<username>` and `<repo>`):

```powershell
python upload_to_hub.py <username>/<repo>
```

Optional flags:

- `--local-dir`: Path to a different folder (defaults to `model`).
- `--hf-token`: Provide a token explicitly instead of relying on the cached one.
- `--private`: Create/update the repo as private.
- `--commit-message`: Customise the snapshot commit message.

After the upload, the model is available at `https://huggingface.co/<username>/<repo>` and can be loaded with:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_name = "<username>/<repo>"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
```

## 3. Serve the FastAPI endpoint locally

```powershell
uvicorn main:app --reload --port 8000
```

Send a request:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/analyze -Body (@{ prompt = "Hello" } | ConvertTo-Json) -ContentType "application/json"
```

Once your model is on the Hub, update `model_name` in `main.py` to point to `<username>/<repo>` and redeploy the API wherever you wish.
