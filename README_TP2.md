# TP2 – Déploiement, Monitoring et CI/CD

**Projet :** Prédiction de l'attrition client (Customer Churn)
**Module :** MLOps – EILCO, Ing 3 Informatique, parcours IA

Chaîne mise en place :
`MLflow Registry → Export de l'artefact → API FastAPI → Conteneur Docker → Monitoring (Evidently) & CI/CD (GitHub Actions)`

---

## 1. API REST avec FastAPI et Pydantic

L'API expose deux routes :
- `GET /health` : vérifie que le serveur tourne et que le modèle est chargé.
- `POST /predict` : renvoie la prédiction de churn pour un client. Les données entrantes sont validées par un schéma Pydantic.

**Prédiction d'un client à risque (code 200, `churn_prediction: 1`)**
![Requête 200](captures/swagger_200_requete.png)
![Prédiction 200](captures/swagger_200.png)

**Rejet d'une facture négative (code 422)**
![Requête 422](captures/swagger_422_requete.png)
![Erreur 422](captures/swagger_422.png)

Pydantic bloque la requête avant qu'elle n'atteigne le modèle.

---

## 2. Export de l'artefact et conteneurisation Docker

Le modèle `churn-predictor@production` a été exporté depuis le registre MLflow vers `models/production_model/`, puis embarqué dans une image Docker `churn-api:v1`.

**Sonde de santé du conteneur (`model_loaded: true`)**
![curl health](captures/docker_health.png)

**Prédiction depuis le conteneur (client fidèle, `churn_prediction: 0`)**
![curl predict](captures/docker_predict.png)

**Conteneur en cours d'exécution dans Docker Desktop**
![Docker Desktop](captures/docker_desktop.png)

---

## 3. Monitoring du Data Drift (Evidently AI)

Un lot de 600 clients « de production » a été généré avec une dérive simulée : factures +35 % et forte bascule vers les contrats mensuels. Il a ensuite été comparé aux données d'entraînement (1500 clients).

**Alerte dans le terminal**
![monitor.py](captures/monitor_terminal.png)

**Rapport Evidently : dérive détectée sur 2 colonnes sur 4**
![Rapport drift](captures/drift_resume.png)
![Détail par variable](captures/drift_detail.png)

---

## 4. Tests automatisés et pipeline CI/CD

**Tests locaux : 3 passed**
![pytest](captures/pytest.png)

**Pipeline GitHub Actions au vert**
![GitHub Actions](captures/github_actions.png)

---

## 5. Questions de synthèse

### Q1 – Architecture de serving

**Rôle de la validation Pydantic avant `model.predict()` :**
- Elle définit un **contrat d'interface** strict : types attendus, bornes (`facture_mensuelle > 0`, `appels_sav ≤ 50`…) et valeurs autorisées pour `type_contrat`.
- Les données invalides sont rejetées **avant** d'atteindre le modèle, avec une erreur 422 explicite pour l'appelant.
- Sans cette validation, le modèle pourrait planter (type inconnu pour l'encodeur) ou, pire, renvoyer **silencieusement** une prédiction absurde à partir de valeurs aberrantes.

**Pourquoi exporter l'artefact au lieu d'utiliser `mlruns/` :**
- Les métadonnées de `mlruns/` contiennent les **chemins absolus** de la machine de développement (`C:\Users\...`). Ces chemins n'existent pas dans le conteneur Linux, donc le chargement échoue.
- `mlruns/` contient **toutes** les expériences, ce qui est lourd et inutile en production. On n'embarque que le modèle validé.
- Le registre est un outil **d'expérimentation**, l'artefact exporté est un livrable **de production** : il est autonome, portable et identique sur toutes les machines.

### Q2 – Analyse du Data Drift

**Variables en dérive :**

| Variable | Type | Test utilisé | Score | Dérive |
|---|---|---|---|---|
| `facture_mensuelle` | numérique | Distance de Wasserstein (normalisée) | 1.091 | Oui |
| `type_contrat` | catégorielle | Distance de Jensen-Shannon | 0.217 | Oui |
| `appels_sav` | numérique | Distance de Wasserstein (normalisée) | 0.034 | Non |
| `anciennete_mois` | numérique | Distance de Wasserstein (normalisée) | 0.031 | Non |

- **`facture_mensuelle`** : les factures ont augmenté d'environ 35 % en production.
- **`type_contrat`** : la part des contrats mensuels passe d'environ 55 % à 80 %.
- Les deux autres variables sont stables, ce qui est cohérent avec le script de génération, qui ne modifie que ces deux variables.
- Avec 2 colonnes sur 4 en dérive (50 %), le seuil de 0.5 est atteint : **la dérive globale du jeu de données est détectée**.

**Remarque sur le choix des tests :** Evidently choisit le test automatiquement selon la taille des données. Le jeu de référence dépasse 1000 lignes (1500), donc il utilise des **distances** (Wasserstein pour les variables numériques, Jensen-Shannon pour les catégorielles), avec un seuil de 0.1. Sous 1000 lignes, il aurait utilisé des tests statistiques classiques : **Kolmogorov-Smirnov** (numérique) et **Chi²** (catégoriel).

### Q3 – Boucle de rétroaction (Continuous Training)

Pour relier automatiquement la détection de dérive au réentraînement :

1. **Rendre la sortie de `monitor.py` exploitable** : terminer le script par `sys.exit(1)` quand `dataset_drift == True`, ou écrire le résultat dans un fichier (`drift.json`). Un outil d'automatisation peut alors réagir.
2. **Lancer le monitoring régulièrement** : ajouter un workflow GitHub Actions planifié (`on: schedule` avec une expression cron, par exemple chaque nuit) qui récupère les nouvelles données (`dvc pull`) et exécute `monitor.py`.
3. **Déclencher le réentraînement si dérive** : une étape conditionnelle (`if:`) lance `src/train.py` sur les données à jour, versionnées avec DVC (`dvc add` + tag Git). Le nouveau run est tracé dans MLflow.
4. **Promouvoir seulement si c'est mieux** : comparer les métriques (F1, ROC-AUC) du nouveau modèle à celles du modèle `@production`. S'il est meilleur, déplacer l'alias `production`, réexporter l'artefact puis relancer le pipeline CI existant (tests + build Docker).

On obtient ainsi une boucle complète : **surveiller → détecter → réentraîner → valider → redéployer**, sans intervention manuelle, avec une validation humaine possible avant la mise en production.

### Q4 – Preuves de validation

Voir les captures des sections 3 (rapport `drift_report.html`) et 4 (pipeline GitHub Actions au vert).

---

## 6. Difficultés rencontrées

- **Reprise du TP1 sur un autre poste** : le TP1 a été réalisé par un autre membre du binôme. Les données (stockées par DVC dans un dossier local) et le dossier `mlruns/` (chemins absolus) ne peuvent pas être transférés tels quels. Les données ont été regénérées (le script donne toujours les mêmes données) et le modèle a été réentraîné puis enregistré à nouveau dans MLflow (`churn-predictor`, version 1, alias `@production`).

  ![Run MLflow](captures/mlflow_run.png)
- **Versions de Python** : les versions fixées dans `requirements.txt` ne s'installent pas avec Python 3.13+. L'environnement a été recréé avec **Python 3.11**.
- **Compatibilité MLflow** : `train.py` utilisait une syntaxe de MLflow 3 (`name=`, `skops_trusted_types`), incompatible avec la version 2.17.2 du TP. Le code a été ramené à `artifact_path="model"`.
- **Python 3.9 indisponible sur GitHub Actions** : Python 3.9 n'est plus maintenu et n'existe plus sur les machines Ubuntu récentes de GitHub. Le pipeline et le Dockerfile ont été passés à **Python 3.11**, ce qui aligne aussi les versions entre l'entraînement, les tests et le conteneur.
- **Import du module `src` par pytest** : ajout d'un fichier `conftest.py` vide à la racine pour que pytest trouve le dossier `src`.
