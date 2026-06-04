# 📡 Network Monitoring — 2 Streamlit Apps

## Structure des fichiers

├── Internet-Speed.csv          ← Dataset (obligatoire)
├── requirements.txt
├── app_forecasting.py          ← PROJET 1 : Forecasting
├── app_anomaly.py              ← PROJET 2 : Anomaly Detection
├── forecasting_model.pkl       ← Généré automatiquement
└── anomaly_model.pkl           ← Généré automatiquement

## ⚙️ Installation

dans : anaconda prompt:

cd chemin..

pip install -r requirements.txt
```

---

🚀 Lancer les apps

 Projet 1 — Network Speed Forecasting

lancer anaconda prompt:

cd chemin/vers/dossier

python train_models.py

streamlit run app_forecasting.py

une interface va s'afficher qui contient l'execution


### Projet 2 — AI-Driven Anomaly Detection
lancer un autre anaconda prompt en parallele du 1er anaconda prompt:

pip install groq

streamlit run app_anomaly.py


> ⚠️ **Important** : Les fichiers `Internet-Speed.csv`, `forecasting_model.pkl` 
> et `anomaly_model.pkl` doivent être dans le même dossier que les apps.

---

## 🔑 Clé api groq (gratuite)

1. Aller sur https://aistudio.google.com
2. Cliquer "Get API Key" → "Create API key" : 
3. Copier la clé:
4. La coller dans la sidebar de l'interface `app_anomaly.py`

---

## 📋 Description des 3 tâches (Projet 2)

| Tâche       | Description |
|------------ |-------------|
| **Tâche 1** | Modèle Isolation Forest entraîné sur les données réseau |
| **Tâche 2** | Dashboard temps réel — simulation ligne par ligne avec alertes |
| **Tâche 3** | Rapport d'incident auto-généré par groq AI |
