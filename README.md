---
title: FreshStock AI
emoji: ✦
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
---
# FreshStock AI · Midnight Lavender
**Your inventory, reimagined.**

Custom responsive HTML/CSS/JavaScript, locally bundled Plotly.js, FastAPI inference backend. All original model, configuration, data and evaluation files are preserved; no retraining.

## Windows / VS Code
Extract ZIP, open the FreshStock_AI folder (containing app.py) in VS Code. Python 3.12 recommended. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8000. Stop with Ctrl+C. No npm or Streamlit required. For macOS/Linux use python3.12 and .venv/bin/python. The recorded Colab versions are preserved; the server enforces the original scikit-learn version by default. If a version fails to install, check Colab package versions rather than silently changing the trained models. Only load trusted joblib files.

## Pages
Overview, Sales forecasting, Stockout risk, Product segments, Model insights (four tabs), About & data. Choose an available store and product, date, calendar flag; seven preceding observed days are automatically transformed using the original 14 and 21 features. Historical dates from April 4 to June 25, 2024 are retrospective and may be training data; June 26 is the next available date. The dataset contains no live inventory. The holiday flag is loaded from historical observations or can be specified for the next day. The stockout score is uncalibrated. Cluster lookup uses saved K-Means and scaler; PCA positions are the original exported coordinates. The performance page uses saved evaluation and the previously supplied baseline and confusion matrix values; no new holdout evaluation is run.

## Deployment
After locally verifying the app and smoke test, create a Hugging Face Docker Space with these files. The supplied Dockerfile listens on 7860. Do not upload `.venv` or `__pycache__`. Public deployment has not been performed. No input payloads are persisted; the hosting service may retain request metadata. Update team credits and AI-use log prior to submission.

## Data attribution
FreshRetailNet-50K, Dingdong Inc., CC BY 4.0. https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K · https://arxiv.org/abs/2505.16319. Sampled and transformed subset, student-trained models. ChatGPT assisted in code and design; team should verify and explain all work. Plotly.js is bundled for offline charts under the MIT licence; see the distribution notice in static/plotly.min.js.
