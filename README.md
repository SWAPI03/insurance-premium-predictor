# Insurance Premium Category Predictor

A machine learning model served as a REST API with **FastAPI**, with a **Streamlit** web frontend.
Enter a person's age, weight, height, income, smoking status, city and occupation, and the API
predicts their insurance premium category (**High**, **Medium** or **Low**) together with a
confidence score for every class.

## How it works

```mermaid
flowchart LR
    A[Streamlit form] -->|POST /predict, JSON| B[FastAPI app.py]
    B --> C[schema/user_input.py: validate 7 inputs, compute 4 features]
    C --> D[model/predict.py: scikit-learn pipeline]
    D -->|category + confidence| A
```

## Endpoints

| Method | Path | Returns |
| --- | --- | --- |
| `GET` | `/` | A welcome message (human-readable check) |
| `GET` | `/health` | Status, model version and whether the model is loaded (for load balancers and monitoring) |
| `POST` | `/predict` | Predicted category, confidence and probabilities for all classes |

Interactive docs: `http://127.0.0.1:8000/docs`

## Feature engineering

The user sends raw values; the API turns them into the 6 features the model was trained on.

| Raw input(s) | Model feature | Rule |
| --- | --- | --- |
| `weight`, `height` | `bmi` | weight / height squared |
| `age` | `age_group` | young (under 25), adult (under 45), middle_aged (under 60), senior |
| `smoker`, `bmi` | `lifestyle_risk` | high (smoker and BMI over 30), medium (smoker or BMI over 27), low |
| `city` | `city_tier` | 1, 2 or 3 from lists of Indian cities; the name is cleaned first, so `" mumbai "` counts as Mumbai |
| `income_lpa` | `income_lpa` | unchanged |
| `occupation` | `occupation` | unchanged, one of 7 options |

## Project structure

```
app.py                        FastAPI routes: /, /health, /predict
schema/user_input.py          Input validation and feature engineering (Pydantic)
schema/prediction_response.py Shape of the /predict output
config/city_tier.py           Tier 1 and tier 2 city lists
model/predict.py              Loads the model once, MODEL_VERSION, predict_output()
model/model.pkl               Trained pipeline (scikit-learn 1.10.0)
frontend/frontend.py          Streamlit UI that calls the API
training/                     Notebook that trains and exports model.pkl, plus the dataset
requirements.txt              API dependencies (pinned)
```

## Run locally

```bash
git clone https://github.com/SWAPI03/insurance-premium-predictor.git
cd insurance-premium-predictor
python -m venv myenv
myenv\Scripts\activate             # macOS/Linux: source myenv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload           # API at http://127.0.0.1:8000
```

Frontend, in a second terminal with the environment activated:

```bash
pip install -r frontend/requirements.txt
streamlit run frontend/frontend.py   # UI at http://localhost:8501
```

## API example

`POST /predict`

```json
{
  "age": 31,
  "weight": 91,
  "height": 1.72,
  "income_lpa": 10,
  "smoker": true,
  "city": "Mumbai",
  "occupation": "retired"
}
```

Response:

```json
{
  "response": {
    "predicted_category": "Low",
    "confidence": 0.39,
    "class_probabilities": { "High": 0.36, "Low": 0.39, "Medium": 0.25 }
  }
}
```

Invalid input (for example an occupation outside the 7 options) returns `422` with the reason.

## Notes

- The dataset is a small toy dataset (100 rows) from the course. This project shows how to serve a
  model, not a production insurance model; a confidence of 0.39 across 3 classes is a weak answer.
- `model.pkl` must be loaded with the scikit-learn version it was saved with (1.10.0, pinned in
  `requirements.txt`). The training notebook was written for Google Colab: when running it locally,
  change `/content/insurance.csv` to `insurance.csv`.

## Roadmap

- [x] Serve the model with FastAPI and a Streamlit frontend
- [x] Production-style improvements: own project folder, city validation, home and health routes,
      model version, separation of concerns, error handling, confidence scores, response model
- [ ] Dockerize the API
- [ ] Deploy on AWS

## Credits

Built while following CampusX's *FastAPI for Machine Learning* course by Nitish Singh
([course code](https://github.com/campusx-official/insurance-premium-prediction-fastapi)).
The dataset and base code come from the course.
