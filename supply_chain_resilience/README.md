# Agent 1 — Collecte et analyse des signaux AIS
## Projet : Supply Chain Resilience & Forecasting

### 1. Présentation générale

Agent 1 est le premier agent de notre architecture multi-agent. Son rôle est de collecter, nettoyer et analyser les données AIS (*Automatic Identification System*) afin d'identifier des signaux maritimes pouvant indiquer des situations d'attente, des anomalies ou une congestion portuaire.

Il transforme les données AIS brutes en signaux structurés qui pourront être exploités par les autres agents du projet.

**Objectifs principaux :**
- Charger et préparer les données AIS.
- Identifier les séquences d'attente des navires.
- Détecter les comportements inhabituels.
- Analyser l'activité et les indicateurs de congestion.
- Calculer des indicateurs de durée d'attente.
- Générer un fichier JSON structuré pour l'intégration dans l'architecture multi-agent.

### 2. Source de données

**Fichier source :** `data/ais/1499365.csv`

Le jeu de données contient :
- 541 978 observations initiales.
- 17 colonnes.
- 356 navires identifiés par MMSI.
- Une période d'observation allant du 1er au 30 juin 2026.
- Des informations de position, de vitesse, de direction et de statut de navigation.

**Principales variables utilisées :**
- `mmsi` : identifiant du navire.
- `base_date_time` : date et heure de l'observation.
- `longitude`, `latitude` : position géographique.
- `sog` : vitesse du navire.
- `cog` : direction de déplacement.
- `heading` : cap du navire.
- `navigation_status` : statut de navigation.
- `vessel_length`, `width`, `draft` : caractéristiques du navire.

---

## 3. Travail réalisé dans les notebooks

### Notebook 01 — Exploration et nettoyage des données AIS

**Objectif :** comprendre les données brutes et construire un jeu de données propre et exploitable.

**Entrée :**
- `data/ais/1499365.csv`
- 541 978 observations et 17 variables.

**Traitements réalisés :**
1. Exploration des dimensions, des types de variables et des valeurs manquantes.
2. Conversion des dates en format datetime UTC.
3. Analyse des coordonnées géographiques.
4. Filtrage spatial de la zone d'étude :
   - Longitude : -118.35 à -118.00.
   - Latitude : 33.60 à 33.82.
5. Filtrage temporel sur juin 2026.
6. Suppression des doublons strictement identiques.
7. Vérification des variables essentielles.
8. Normalisation des statuts de navigation.
9. Tri des observations par navire et par date.

**Techniques utilisées :**
- Exploration de données (EDA).
- Filtrage temporel et géographique.
- Nettoyage avec Pandas.
- Conversion et validation des types.
- Déduplication stricte.
- Normalisation des catégories.

**Sortie :**
- Un dataset AIS nettoyé contenant 509 763 observations.
- 19 colonnes après enrichissement.
- 356 MMSI uniques.
- 87 observations supprimées au cours du nettoyage final.

**Résultat :** les données sont prêtes pour l'analyse des comportements des navires.

### Notebook 02 — Analyse des attentes, anomalies et congestion

**Objectif :** identifier les comportements d'attente, les observations inhabituelles et les périodes de forte activité maritime.

**Entrée :**
- Dataset AIS nettoyé issu du Notebook 01.

**Traitements réalisés :**

**A. Analyse des attentes**
- Identification des navires au mouillage (`at anchor`).
- Identification des navires amarrés (`moored`).
- Identification des navires à faible vitesse dans un autre statut.
- Construction de séquences temporelles d'attente.
- Durée minimale d'une séquence : 30 minutes.
- Écart temporel maximal entre deux observations : 60 minutes.

**Résultat :**
- 726 séquences d'attente retenues.
- 364 séquences `moored`.
- 193 séquences `at anchor`.
- 169 séquences `low_speed_other_status`.

**B. Détection des anomalies**

Deux approches ont été étudiées :

1. Validation par règles :
   - Vitesse négative.
   - Direction COG invalide.
   - Coordonnées géographiques physiquement invalides.

2. Détection non supervisée par Isolation Forest :
   - 200 arbres (`n_estimators=200`).
   - Contamination : 0.01.
   - `random_state=42`.
   - 14 variables explicatives, incluant des indicateurs de valeurs manquantes.

**Résultat :**
- 5 067 observations détectées comme anomalies par Isolation Forest.
- Taux d'anomalies : environ 0,994 %.
- 0 anomalie détectée par les règles sur le dataset étudié.

**C. Analyse de congestion**

Calcul d'indicateurs horaires :
- Nombre de messages AIS.
- Nombre de navires distincts.
- Messages et navires au mouillage.
- Messages à faible vitesse.
- Part des observations d'attente.
- Part des anomalies ML.
- Indicateurs glissants sur 24 heures.

**Technique utilisée :**
- Agrégation temporelle horaire.
- Fenêtre glissante de 24 heures.
- Seuil exploratoire au 90e percentile (P90) du nombre de navires distincts par heure.

**Résultat :**
- 710 heures avec observations.
- 81 heures classées en forte activité.
- Seuil exploratoire : 45 navires distincts par heure.
- 10 heures sans messages AIS.

**Sorties :**
- Séquences d'attente.
- Résultats de détection des anomalies.
- Indicateurs de congestion horaires.
- Indicateurs synthétiques de risque.

### Notebook 03 — Validation, estimation et génération des signaux

**Objectif :** contrôler la qualité des résultats et préparer les données pour l'intégration multi-agent.

**Entrées :**
- Séquences d'attente.
- Résultats de détection des anomalies.
- Indicateurs horaires de congestion.
- Données AIS nettoyées.

**Traitements réalisés :**

1. Validation structurelle des séquences d'attente.
2. Vérification des dates, MMSI, durées, messages et catégories.
3. Calcul d'un score de qualité des données.
4. Classification des séquences selon leur qualité.
5. Conversion des durées d'attente de minutes en heures.
6. Classification des durées en catégories :
   - ≤ 1 heure.
   - 1 à 3 heures.
   - 3 à 6 heures.
   - 6 à 12 heures.
   - Plus de 12 heures.
7. Préparation des signaux d'attente, de congestion et d'anomalie.
8. Construction du JSON final.

**Techniques utilisées :**
- Validation par règles structurelles.
- Scoring de qualité des données.
- Agrégation statistique.
- Transformation des unités.
- Sérialisation JSON.
- Vérification de la compatibilité des types et des valeurs.

**Résultat de validation :**
- 726 séquences d'attente analysées.
- 726 séquences avec un score structurel de qualité de 100/100.
- Aucune séquence invalide détectée.
- Aucune séquence nécessitant une revue selon les contrôles actuels.

**Sortie principale :**
`outputs/agent1_signals.json`

---

## 4. Architecture Python de l'Agent 1

Les traitements des notebooks ont été organisés en modules Python réutilisables dans `src/agent1/`.

| Fichier | Rôle dans le projet |
|---|---|
| `__init__.py` | Identifie le dossier comme package Python et facilite les imports. |
| `config.py` | Centralise les chemins, dates d'étude, limites géographiques et paramètres de traitement. |
| `ais_loader.py` | Charge les données AIS depuis le fichier CSV et gère les erreurs de chargement. |
| `ais_cleaning.py` | Nettoie les données, filtre la zone et la période, normalise les statuts et supprime les doublons stricts. |
| `waiting_analysis.py` | Identifie les observations d'attente et construit les séquences temporelles par navire. |
| `anomaly_detection.py` | Prépare les variables et applique Isolation Forest pour détecter les anomalies. |
| `rule_validation.py` | Vérifie les règles de validité des données et compare les anomalies détectées par règles et par ML. |
| `congestion_analysis.py` | Calcule les indicateurs horaires et les indicateurs de congestion. |
| `delay_estimation.py` | Convertit les durées observées en heures et les classe par intervalles. |
| `signal_generator.py` | Valide les séquences, calcule leur qualité et construit la structure JSON des signaux. |
| `agent.py` | Orchestre l'exécution de l'Agent 1, charge les fichiers intermédiaires et génère le JSON final. |

### 5. Architecture d'exécution

Le fonctionnement général est le suivant :

1. Chargement des données AIS.
2. Nettoyage des données.
3. Analyse des séquences d'attente.
4. Détection des anomalies.
5. Analyse de congestion.
6. Estimation des durées d'attente.
7. Validation et scoring de qualité.
8. Génération des signaux.
9. Export du JSON final.

### 6. Fichier de sortie et contrat de données

**Fichier principal :** `outputs/agent1_signals.json`

Il contient les sections suivantes :

| Clé JSON | Contenu |
|---|---|
| `schema_version` | Version du format des données. |
| `agent_id` | Identifiant de l'agent producteur. |
| `generated_at_utc` | Date de génération. |
| `source` | Informations sur les données sources et la période étudiée. |
| `metrics` | Indicateurs statistiques généraux. |
| `waiting_signals` | Signaux liés aux séquences d'attente. |
| `congestion_signals` | Signaux horaires de congestion. |
| `anomaly_signals` | Observations détectées comme anomalies. |
| `risk_indicators` | Indicateurs synthétiques de risque. |
| `limitations` | Limites méthodologiques et précautions d'interprétation. |
| `integration_guidance` | Informations destinées à faciliter l'intégration dans le système multi-agent. |

**Volumes actuellement générés :**
- 726 signaux d'attente.
- 710 signaux horaires de congestion.
- 5 067 signaux d'anomalie.
- 12 indicateurs de risque.
- 8 limitations documentées.

### 7. Tests et validation technique

Les tests automatisés sont organisés dans le dossier `tests/`.

Fichiers de tests :
- `test_agent.py`
- `test_agent1_modules.py`
- `test_signal_generator.py`

Commande d'exécution :

```powershell
python -m pytest .\tests -v
```

**Dernier résultat obtenu :**
- 37 tests réussis.
- 0 échec.
- Durée : 4,02 secondes.
- 17 avertissements de dépréciation provenant de LangSmith, sans échec des tests.

L'orchestrateur Agent 1 a également été testé avec une génération JSON vers un fichier temporaire.

### 8. Limites méthodologiques importantes

Les résultats doivent être interprétés avec prudence :

- Une durée d'attente AIS correspond à une durée observée dans les données, pas nécessairement à un retard logistique réel.
- Le système ne calcule pas encore un retard réel de livraison ou de transport faute de données de référence telles que ETA, ATA ou dates logistiques réelles.
- Une anomalie Isolation Forest est un comportement statistiquement inhabituel, pas automatiquement une perturbation.
- Le seuil P90 de congestion est exploratoire et ne représente pas la capacité officielle du port.
- Les heures sans messages AIS représentent une absence d'observations, pas une activité portuaire nulle.
- Un score de qualité de 100/100 mesure la complétude structurelle des séquences selon les règles implémentées, pas la certitude d'un événement de perturbation.

### 9. État d'avancement

**Agent 1 : implémentation et tests automatisés validés.**

Le travail restant concerne notamment :
- La validation définitive du contrat JSON.
- La vérification des champs attendus par les autres composants.
- La stabilisation de la version finale du fichier de sortie.
- La documentation des interfaces d'intégration.

Les Agents 2, 3 et 4 ne sont pas considérés comme développés ou intégrés dans cette étape.

### 10. Conclusion

Agent 1 constitue la couche de collecte et d'analyse des signaux maritimes du projet Supply Chain Resilience & Forecasting. Il transforme des observations AIS brutes en indicateurs structurés d'attente, d'anomalie et de congestion, avec une architecture Python modulaire, un orchestrateur et une suite de tests automatisés.

Sa sortie JSON constitue une base de données structurée destinée à être exploitée par les autres composants de l'architecture multi-agent.
