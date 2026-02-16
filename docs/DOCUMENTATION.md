# Technical Documentation - Churn Prediction PoC

## 1. Executive Summary

This Proof of Concept demonstrates a customer churn prediction system for a telecom company. It combines a classical machine learning classification model with an LLM-powered chatbot interface, allowing the marketing team to get churn predictions through natural language conversations.

The system has two capabilities:

- **Churn Prediction**: predicts whether a specific customer will churn based on their profile
- **Data Analytics**: answers aggregate questions about the customer dataset

---

## 2. Business Motivation

Customer churn is one of the most expensive problems in telecom. Industry research shows:

- Acquiring a new customer costs 5-25x more than retaining an existing one
- A 5% increase in customer retention can increase profits by 25-95%
- The telecom industry experiences annual churn rates of 15-25%

A predictive model allows the marketing team to proactively identify at-risk customers and take targeted retention actions (discounts, contract upgrades, service improvements) before the customer leaves.

The chatbot interface removes the technical barrier -- marketing doesn't need to know Python or ML to use the model. They just ask questions in plain English.

---

## 3. Technical Approach

### 3.1 Data Analysis

The dataset contains 7,043 customer records with 21 variables covering demographics, services, contract details, and billing. Key findings from our EDA:

- **Class imbalance**: ~73% retained, ~27% churned
- **Contract type is the strongest predictor**: month-to-month customers churn at ~42% vs ~3% for two-year contracts
- **Short tenure = high risk**: customers in their first 12 months churn at significantly higher rates
- **Fiber optic + month-to-month** is the highest-risk combination
- **Electronic check payment** correlates with higher churn (~45%)
- **Tech support and online security** absence correlates with churn

Data quality issues handled:

- `Senior_Citizen` column had a trailing space in the header
- `Total_Charges` had 11 whitespace values (customers with tenure=0) -- coerced to 0.0

### 3.2 Feature Engineering

We created 8 derived features to capture higher-level customer behavior:

| Feature | Description | Rationale |
|---------|-------------|----------|
| `tenure_group` | Tenure bucketed into 0-12m, 13-24m, 25-48m, 49-72m | Captures non-linear tenure effects |
| `total_services` | Count of add-on services (0-6) | More services = more invested = less likely to churn |
| `has_security_bundle` | Both online security + backup | Bundled services indicate commitment |
| `avg_monthly_charge` | Total charges / tenure | Captures billing consistency |
| `is_new_customer` | tenure <= 6 months | New customers are highest risk |
| `has_streaming` | Any streaming service | Entertainment engagement signal |
| `charge_per_service` | Monthly charges / total services | Cost efficiency per service |
| `tenure_x_monthly` | tenure * monthly charges | Interaction term capturing lifetime value |

Feature selection was performed using mutual information scores and Random Forest feature importances to identify and remove any features with near-zero predictive value.

### 3.3 Model Selection

After initial experiments comparing multiple classifiers (Logistic Regression, Random Forest, Gradient Boosting, XGBoost), **XGBoost with regularization** was selected as the final model through a rigorous cross-validation experiment testing 8 different configurations.

**Final Model Configuration:**
- Algorithm: XGBoost Classifier
- n_estimators: 30
- max_depth: 2
- learning_rate: 0.05
- reg_alpha: 8.0 (L1 regularization)
- reg_lambda: 15.0 (L2 regularization)
- gamma: 3.0 (minimum loss reduction for splits)
- min_child_weight: 5
- subsample: 0.6 (60% of data per tree)
- colsample_bytree: 0.5 (50% of features per tree)
- scale_pos_weight: 2.77 (class imbalance ratio)

**Selection criterion: F1 score** -- chosen over accuracy because the 73/27 class imbalance means a model predicting "No" for every customer would achieve 73% accuracy while being completely useless. F1 balances precision (don't waste money on false positives) and recall (don't miss actual churners).

**Model Performance:**
- Test F1 Score: 0.6049
- 5-Fold CV F1 Score: 0.5304 ± 0.0147
- AUC-ROC: 0.8279
- Optimized Threshold: 0.7648 (tuned on validation set)
- Train-Validation Gap: -0.0296 (no overfitting detected)

### 3.3.1 Class Imbalance Handling

The dataset has a significant class imbalance: **5,174 retained customers (73.4%) vs 1,869 churned customers (26.6%)** -- a ratio of 2.77:1. We handle this with a three-pronged approach:

**1. SMOTE (Synthetic Minority Over-sampling Technique):**
- Applied **inside each CV fold** during training to prevent data leakage
- Generates synthetic minority class samples to balance the training set
- Implementation: `SMOTE(random_state=42)` from `imblearn.over_sampling`
- Used in both cross-validation and final model training
- Applied **after** train-test split but **before** model fitting

**2. Stratified Sampling:**
- All train-test splits use `stratify=y` parameter
- Preserves the 73/27 class distribution in both training and test sets
- Ensures the test set is representative of the real-world distribution
- Applied to initial 80/20 split and 5-fold cross-validation

**3. Decision Threshold Tuning:**
- Default threshold (0.5) optimized to 0.7648 on a held-out validation set
- Uses precision-recall curve analysis to find optimal operating point
- Balances false positives (wasted retention budget) vs false negatives (missed churners)
- Tuning performed **after** cross-validation to avoid bias

**Why This Approach Works:**
- SMOTE addresses minority class underrepresentation during training
- Stratified sampling ensures reliable evaluation metrics
- Threshold tuning optimizes business outcomes without retraining
- Applying SMOTE per-fold prevents synthetic samples from leaking into validation sets
- Overfitting analysis evaluates on original (non-SMOTE) training data for fair comparison
- Final model achieves F1=0.6049 on the naturally imbalanced test set with no overfitting (gap < 5%)

### 3.4 Chat Pipeline Architecture

The chatbot uses a **three-stage pipeline**:

```
User message -> Intent Router -> [Prediction | Analytics]
```

**Prediction flow:**

1. **Feature Extraction** (LLM call, temperature=0.1): converts natural language to structured JSON with customer features
2. **ML Prediction**: feeds features into the trained model via the preprocessor
3. **Response Formatting** (LLM call, temperature=0.5): converts prediction results into plain English

We use **two separate LLM calls** rather than one because:

- Extraction requires deterministic output (low temperature, JSON-only)
- We can validate the extracted JSON before feeding the model (catch errors between steps)
- Formatting requires creative output (higher temperature, conversational)

**Analytics flow:**

- Uses LangChain's SQL Agent with the customer dataset loaded into SQLite
- The LLM generates SQL queries and interprets results
- Handles aggregate questions like "what's the average tenure of churned customers?"

**Intent routing:**

- A lightweight LLM call classifies each message as "prediction" or "analytics"
- Prediction: user is describing a specific customer
- Analytics: user is asking about trends or aggregate data

### 3.5 LLM Integration

We use **Groq API** running **Qwen 3 (32B parameters)** -- an open-source model from Alibaba's Qwen team. The 32B variant was chosen because it reliably follows structured output instructions (JSON extraction) required by the feature extraction step.

Groq was selected as the inference provider because:

- Sub-second response times (custom LPU hardware)
- Hosts open-source models (Qwen, Llama, Mistral, etc.)
- Simple API compatible with OpenAI client format

---

## 4. Meeting Client Requirements

| Requirement | Implementation |
|-------------|---------------|
| Churn classification model | 4 classifiers compared, best selected by F1, with RandomizedSearchCV tuning |
| Chat pipeline for marketing | Natural language -> ML prediction -> plain English response |
| Open-source LLM | Qwen 3 32B via Groq (Alibaba's open-weights model) |
| Translates questions to structured data | LLM extracts JSON features, Pydantic validates with defaults |
| Clear results format | LLM formats response in 3-5 non-technical sentences with retention suggestions |
| API deployment | FastAPI with /predict and /chat endpoints |
| Architecture diagram | See `docs/architecture_diagram.png` |
| Documentation | This document + README |

---

## 5. API Reference

### GET /health

Returns `{"status": "ok"}` if the service is running.

### POST /api/v1/predict

Direct structured prediction. Accepts a JSON body with any subset of customer features (defaults fill missing fields).

**Request:**

```json
{
    "tenure": 3,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "monthly_charges": 95.0
}
```

**Response:**

```json
{
    "churn": "Yes",
    "probability": 0.8231,
    "risk_level": "High",
    "top_factors": ["Contract_Month-to-month", "tenure", "Internet_Service_Fiber optic"]
}
```

### POST /api/v1/chat

Natural language chat interface. Supports session persistence via `session_id`.

**Request:**

```json
{
    "message": "Will a customer on a two-year contract with DSL internet paying $45/month churn?",
    "session_id": "optional-session-uuid"
}
```

**Response:**

```json
{
    "answer": "This customer has a LOW risk of churning (probability: 8.2%). Their two-year contract and moderate monthly charges are positive retention signals.",
    "session_id": "abc-123-def",
    "features_extracted": {"contract": "Two year", "internet_service": "DSL", "monthly_charges": 45.0},
    "prediction": {"churn": "No", "probability": 0.082, "risk_level": "Low"},
    "intent": "prediction"
}
```

---

## 6. Limitations and Future Work

**Current limitations:**

- In-memory session store (not persistent across restarts)
- No authentication on API endpoints
- Model trained on a single static dataset (no retraining pipeline)
- Groq requires internet connectivity

**Future enhancements:**

- Add Redis for session persistence
- Implement scheduled model retraining with new data
- Add A/B testing framework for retention strategies
- Add authentication and rate limiting
- Build a simple web UI for the marketing team
- Add model monitoring and drift detection

---

## 7. Design Patterns Used

| Pattern | Location | Purpose |
|---------|----------|---------|
| Strategy | `ml/models.py` | Swap classifiers without modifying training code |
| Pipeline | `chat/pipeline.py` | Three-stage orchestration (extract, predict, format) |
| Factory | `api/app.py` | Decouple app configuration from creation |
| Dependency Injection | `api/dependencies.py` | Singleton services via FastAPI Depends() |
| Router/Dispatcher | `chat/pipeline.py` | Route messages to prediction vs analytics |
| DTO/Contract | `data/schema.py` | Type-safe data contracts between layers |
| Single Responsibility | All modules | Each class handles exactly one concern |
| Open/Closed | Model registry | Add new models without modifying existing code |
