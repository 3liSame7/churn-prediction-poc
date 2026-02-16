# Churn Prediction PoC

ML-powered customer churn prediction with an LLM chatbot interface for the marketing team.

The chatbot has two modes:

- **Prediction**: describe a customer in plain English -> LLM extracts features -> ML model predicts churn -> LLM formats a clear response with retention suggestions
- **Analytics**: ask about data trends -> SQL agent queries the dataset directly (e.g., "What is the churn rate for fiber optic customers?")

## Quick Start

```bash
# 1. create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 2. install dependencies
pip install -r requirements.txt

# 3. train the model
python -m src.ml.trainer

# 4. start the API
uvicorn src.api.app:app --reload

# 5. (optional) start the Streamlit UI
streamlit run frontend/app.py
```

## Project Structure

``` bash
├── data/raw/                 - Telco Customer Churn CSV dataset
├── models/                   - saved model artifacts (after training)
├── docs/
│   ├── DOCUMENTATION.md      - full technical documentation
│   ├── architecture_diagram.png
│   └── generate_diagram.py   - script to regenerate the diagram
├── frontend/
│   └── app.py                - Streamlit UI for the marketing team
├── src/
│   ├── config.py             - central configuration
│   ├── data/
│   │   ├── loader.py         - CSV loading and cleaning
│   │   ├── preprocessor.py   - sklearn ColumnTransformer pipeline
│   │   └── schema.py         - Pydantic models for features and predictions
│   ├── ml/
│   │   ├── feature_eng.py    - derived feature creation (8 engineered features)
│   │   ├── models.py         - model registry (4 classifiers + param grids)
│   │   ├── evaluator.py      - metrics computation
│   │   ├── trainer.py        - training loop with RandomizedSearchCV + SMOTE
│   │   └── predictor.py      - inference with saved model
│   ├── chat/
│   │   ├── llm_client.py     - Groq API wrapper
│   │   ├── prompts.py        - prompt templates
│   │   ├── feature_extractor.py - LLM -> structured JSON extraction
│   │   ├── response_formatter.py - prediction -> plain English
│   │   ├── analytics.py      - SQL Agent for data queries
│   │   ├── session.py        - conversation state management
│   │   └── pipeline.py       - main orchestrator (routes prediction vs analytics)
│   └── api/
│       ├── app.py            - FastAPI application factory
│       ├── dependencies.py   - dependency injection
│       └── routes/           - API endpoints (health, predict, chat)
└── requirements.txt
```

## API Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

### Direct Prediction

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 3,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "monthly_charges": 95.0,
    "total_charges": 285.0,
    "tech_support": "No",
    "online_security": "No"
  }'
```

### Chat Interface

```bash
# prediction query
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Will a senior citizen on month-to-month contract paying $95/month with fiber optic churn?"}'

# analytics query
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the churn rate for customers with fiber optic internet?"}'
```

## Streamlit UI

The project includes a user-friendly web interface built with Streamlit for the marketing team. It has three pages:

1. **💬 Chat**: Natural language conversation with the churn model — just describe a customer or ask analytics questions
2. **🔧 Manual Prediction**: Fill in customer details through a form and get instant predictions with risk factors
3. **📈 Dashboard**: Explore dataset statistics with interactive charts (churn rate by contract type, internet service, payment method, tenure distribution, etc.)

To run the UI:

```bash
# make sure the API is running first
# Terminal 1:
uvicorn src.api.app:app --reload

# Terminal 2:
streamlit run frontend/app.py
```

The UI will open automatically at `http://localhost:8501`.

## Architecture

See `docs/architecture_diagram.png` for the full system diagram.
See `docs/DOCUMENTATION.md` for full technical documentation including business motivation, model selection rationale, and design patterns.
