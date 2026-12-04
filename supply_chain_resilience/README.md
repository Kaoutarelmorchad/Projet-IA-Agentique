# Prévision et résilience de la chaîne d'approvisionnement
Système multi-agents (IA agentique · Machine Learning · Supply Chain) : prévoit la demande, détecte les perturbations maritimes (AIS), simule les ruptures de stock (SimPy) et recommande des stratégies de contingence, le tout orchestré par LangGraph.

## Structure
```
notebooks/   8 notebooks à exécuter dans l'ordre (00 → 07)
src/         modules Python (générés/écrits par les notebooks, déjà fournis)
app/         interface Streamlit
api/         API FastAPI
data/raw/m5/   <- placer ici calendar.csv, sell_prices.csv, sales_train_evaluation.csv
data/raw/ais/  <- (optionnel) AIS_2023_01_01.zip, ...
```

## Installation
```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks && jupyter lab
```
**Google Colab** : décompresser le zip, ouvrir les notebooks, puis `%cd /content/<dossier>/notebooks` avant d'exécuter, et décommenter la cellule `%pip install` du notebook 00.

## Données
- **M5** (Kaggle) : https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
- **AIS** (MarineCadastre) : https://coast.noaa.gov/accessais/
- **Mode secours** : sans fichiers réels, le notebook 00 génère des données synthétiques de même format (le pipeline reste exécutable ; l'origine des données est affichée partout).

## Ordre d'exécution
00 configuration & données → 01 EDA → 02 Agent 2 (prévision) → 03 Agent 1 (AIS) → 04 Agent 3 (SimPy) → 05 Agent 4 (optimiseur) → 06 LangGraph → 07 évaluation.

## Lancer l'application
Depuis la racine du projet, après les notebooks 00 à 03 :
```bash
streamlit run app/streamlit_app.py
uvicorn api.main:app --reload --port 8000     # documentation : http://localhost:8000/docs
```

## Notes
- Si vous modifiez un module dans un notebook (`%%writefile`), redémarrez le noyau avant de relancer les notebooks suivants.
- Résumé LLM optionnel : définir `GOOGLE_API_KEY` (Gemini) ; sans clé, le rapport est généré par gabarit.
