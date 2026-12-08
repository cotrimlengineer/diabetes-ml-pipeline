import joblib
import pandas as pd
from src.config import MODEL_PATH


def predict_patient(patient_data: dict) -> dict:
    """Executa inferência em um registro de paciente usando o pipeline treinado."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artefato não encontrado em {MODEL_PATH}. Execute 'python -m src.train' primeiro."
        )

    pipeline = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([patient_data])

    prediction = int(pipeline.predict(input_df)[0])
    probability = float(pipeline.predict_proba(input_df)[0][1])

    return {
        "prediction": prediction,
        "label": "diabetes" if prediction == 1 else "no_diabetes",
        "diabetes_probability": round(probability, 4),
    }


if __name__ == "__main__":
    sample_patient = {
        "Pregnancies": 5,
        "Glucose": 120,
        "BloodPressure": 72,
        "SkinThickness": 20,
        "Insulin": 100,
        "BMI": 25.0,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 30,
    }
    print(predict_patient(sample_patient))