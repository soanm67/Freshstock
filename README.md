# FreshStock AI · Midnight Lavender (Website v1.1)

**Your inventory, reimagined.**

[Live website — Render](https://freshstock-u8ig.onrender.com)  
[Source code — GitHub](https://github.com/soanm67/Freshstock)

A historical retail forecasting and inventory decision-support demonstration. Built with a custom HTML/CSS/JavaScript frontend, bundled Plotly.js charts, and a FastAPI backend. It uses the original exported Random Forest models and K-Means segmentation without retraining or changing the trained files.

## Team Glitch

Four members; **planned responsibilities** (add names once agreed):

| Role | Team member |
| --- | --- |
| Project Coordinator & Evaluation Lead | Name pending |
| Data Preparation & Analysis Lead | Name pending |
| Machine Learning Lead | Name pending |
| Website Development Lead | Name pending |

The final report and presentation are shared by all members. An initial individual prototype exists; the team review and reproduction are planned for **25 November 2026**. Please avoid claiming team-wide verification until that process is completed.

## Run locally (VS Code, Windows)

Open the folder containing `app.py` in VS Code, then run:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python smoke_test.py
python app.py
```

Open http://127.0.0.1:8000. Python 3.12 matches the deployment Docker image. If Python 3.12 isn't available, Python 3.13 may also work with the pinned requirements in your environment. Use the smoke test to verify the exported models. **Only load trusted `.joblib` files.**

## Pages and limitations

1. **Overview:** historical sales and evaluation metrics, including 46.15% MAE reduction vs Dummy median and 6.52% reduction vs seven-day average.
2. **Sales forecasting:** next-day normalized recorded sales estimate for a selected historical store–product pair.
3. **Stockout risk:** uncalibrated classification score compared with an alert threshold of 0.35, not a calibrated probability.
4. **Product segments:** four K-Means behaviour groups, PCA visualization and historical profiles.
5. **Model insights:** final test metrics, feature importances, category performance and error analysis.
6. **About & data:** dataset attribution, methodology, model limitations, and current team/AI-use status.

Historical data cover 28 March–25 June 2024, and independent test data cover 26 June–2 July 2024. The website supports retrospective scenarios and the immediately following day for each stored series; **it does not forecast today or access live inventory**. Recorded sales are normalized rather than units sold, and can be constrained by stockouts. Final supervised test results apply only to the sampled 400 store-product combinations, not unseen products or stores.

## Deployment — Render

The website is deployed as a **Docker Web Service on Render**:

- Repository: https://github.com/soanm67/Freshstock
- Branch: `main`
- Runtime: `Docker`, using the included `Dockerfile`
- Service: https://freshstock-u8ig.onrender.com
- Docker listens on port **7860**; local `python app.py` listens on port **8000**.
- The free Render service may pause when idle. A new GitHub push to `main` normally triggers automatic redeployment if Auto-Deploy is enabled.

Do not commit `.venv`, secrets, or private user data. Prediction choices are processed in memory; the app doesn't save request payloads, although the hosting provider may retain operational request metadata.

## AI assistance and verification

ChatGPT assisted with brainstorming, dataset exploration, Python code, debugging, model interpretation, and website design/development. The initial technical prototype was completed individually. Team reproduction and independent review are **pending the 25 November 2026 checkpoint**; the website and report should be updated only after verification actually occurs.

See [`AI_USE_LOG.md`](AI_USE_LOG.md) for a transparent working log, to be completed by team members as they review the experiments.

## Data attribution

- [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), Dingdong Inc., CC BY 4.0.
- [Dataset research paper](https://arxiv.org/abs/2505.16319).
- [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
- Plotly.js is bundled in `static/plotly.min.js`, subject to its included licence notice.
