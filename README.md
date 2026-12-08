# Diabetes Risk Classification Pipeline

Pipeline modular de Machine Learning end-to-end para predição de risco de diabetes utilizando o dataset *Pima Indians Diabetes*, estruturado com foco em reprodutibilidade, prevenção de vazamento de dados (*data leakage*) e prontidão para deploy.

## Arquitetura do Projeto

```text
├── models/                 # Artefatos serializados (.joblib)
├── reports/                # Gráficos de avaliação (Confusion Matrix)
├── src/
│   ├── config.py           # Configurações, paths e hiperparâmetros
│   ├── data_loader.py      # Ingestão e split estratificado
│   ├── pipeline.py         # ColumnTransformer + Imputer + Scaler + Modelo
│   ├── train.py            # Treinamento, métricas e persistência
│   └── predict.py          # Módulo de inferência desacoplado
├── tests/                  # Testes unitários e de contrato de dados
├── requirements.txt
└── README.md


# Me contrata Suzano!!