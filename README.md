# Phish or Legit

Détection du smishing (SMS de phishing) : comparaison d'une **régression logistique**, d'un **MLP**, d'un **SimpleRNN** et d'un **LSTM** sous un protocole commun et sans fuite de données, avec une application Streamlit.

Projet du Master SDIA, module Traitement Automatique du Langage Naturel, ENSET Mohammedia (Université Hassan II de Casablanca), encadré par Pr. Zakariae EN-NAIMANI.

> Outil pédagogique d'aide à la décision. Il ne bloque ni ne supprime aucun message et n'est pas un système de sécurité prêt pour la production.

## Sommaire

1. [Question étudiée](#1-question-étudiée)
2. [Résultats principaux](#2-résultats-principaux)
3. [Données](#3-données)
4. [Prétraitement](#4-prétraitement)
5. [Modèles](#5-modèles)
6. [Protocole expérimental](#6-protocole-expérimental)
7. [Résultats détaillés](#7-résultats-détaillés)
8. [Conclusions](#8-conclusions)
9. [Limites et éthique](#9-limites-et-éthique)
10. [Installation et utilisation](#10-installation-et-utilisation)
11. [Scénarios de test de l'application](#11-scénarios-de-test-de-lapplication)
12. [Tests automatiques](#12-tests-automatiques)
13. [Reproductibilité](#13-reproductibilité)
14. [Structure du dépôt](#14-structure-du-dépôt)
15. [Auteur](#15-auteur)

## 1. Question étudiée

**Dans quelles conditions les modèles non linéaires (MLP) et séquentiels (SimpleRNN, LSTM) améliorent-ils la détection du smishing par rapport à une régression logistique ?**

| Comparaison | Ce qui est commun | Ce qui change |
|---|---|---|
| LR → MLP | mêmes features TF-IDF | la non-linéarité (ainsi que la régularisation et l'optimisation) |
| SimpleRNN → LSTM | même vocabulaire, mêmes séquences | la cellule récurrente (portes et état de cellule) |
| TF-IDF → séquences | mêmes SMS | sac de n-grammes contre ordre des mots avec embeddings appris |

Les conditions examinées sont : la quantité de données, la longueur des messages, la présence d'une URL ou d'un numéro, la provenance, le changement de domaine et le choix du découpage.

Ce projet est la version 2 d'un laboratoire qui classait 2 000 messages synthétiques avec TF-IDF, Naive Bayes et régression logistique (`src/pipeline.py`, `src/evaluate.py`). La version 2 reconstruit l'étude sur de vrais SMS.

## 2. Résultats principaux

| Modèle | F1 interne | AP interne | F1 externe | AP externe |
|---|---:|---:|---:|---:|
| Régression logistique | **0,951** | **0,986** | 0,631 | 0,498 |
| MLP | 0,920 | 0,978 | **0,658** | **0,598** |
| LSTM | 0,911 | 0,931 | 0,618 | 0,578 |
| SimpleRNN | 0,886 | 0,931 | 0,536 | 0,504 |

*Test interne : 786 SMS du même corpus que l'entraînement. Test externe : 2 511 SMS d'autres sources. Seuil choisi sur la validation ; moyenne sur 5 graines pour les réseaux.*

- **En distribution**, la régression logistique fait aussi bien que les réseaux, sans différence significative, pour 0,5 s d'entraînement et 36 812 paramètres.
- **Hors distribution**, tous les modèles s'effondrent. Le MLP classe mieux que la régression logistique.
- **La donnée, et non l'architecture, limite la détection.**

![Comparaison des performances](reports/figures/performance_comparison.png)

## 3. Données

### 3.1 Définition

Le **smishing** est un SMS non sollicité qui cherche, par tromperie, à obtenir de l'argent, des identifiants ou des données personnelles, ou à faire suivre un lien ou appeler un numéro qui mène à cette fraude. Le **spam** (publicité, promotions) n'est pas du phishing : il est exclu de la tâche binaire et sert seulement de sonde.

Étiquettes : `0` = légitime, `1` = phishing.

### 3.2 Sources

| Rôle | Source | Volume | Licence |
|---|---|---:|---|
| Entraînement, validation, test interne | [SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1), S. Mishra et D. Soni, Mendeley Data (2022) | 5 668 SMS | CC BY 4.0 |
| Test externe, positifs | SmishTank, D. Timko et M. L. Rahman (2024), États-Unis, 2022-2023 | 950 | non précisée |
| Test externe, négatifs | [ExAIS_SMS](https://github.com/AbayomiAlli/SMS-Spam-Dataset), O. Abayomi-Alli et al., Nigeria, 2014-2015 | 1 561 | non précisée |
| Sonde spam externe | ExAIS_SMS, partie spam | 1 251 | non précisée |
| Robustesse (jamais pour décider) | 40 cas écrits à la main et 1 548 messages générés du laboratoire | 1 588 | code du projet |

**Les données ne sont pas incluses dans ce dépôt** (voir [Reproductibilité](#13-reproductibilité)). Le téléchargement officiel Mendeley passant par une vérification de navigateur, `src/data/fetch.py` récupère une copie du fichier dans le dépôt de recherche [SMISH_DT](https://github.com/MarazMia/SMISH_DT), à un commit fixé, avec contrôle de l'empreinte SHA-256.

### 3.3 Nettoyage

| Étape | Effet |
|---|---|
| Lignes brutes | 5 971 (labels à casse incohérente, harmonisés) |
| Textes étiquetés à la fois spam et smishing | 37 textes, 74 lignes retirées |
| Doublons exacts | 229 retirés |
| Corpus final | **5 668 SMS** : 4 826 légitimes, 412 smishing, 430 spam |
| Quasi-doublons (cosinus des n-grammes de caractères ≥ 0,9) | 141 groupes, 334 messages |
| Anonymisation | 727 téléphones, 23 e-mails, 4 identifiants ou mots de passe masqués |

Les artefacts qui auraient permis de reconnaître la source au lieu du contenu sont supprimés : tabulations issues de l'OCR (présentes dans 19,6 % des smishing bruts contre 0,1 % des messages légitimes) et entités HTML présentes seulement dans les messages légitimes. Aucun lien contenu dans les messages n'a été visité.

### 3.4 Découpage

Découpage 70 / 15 / 15 **stratifié et groupé** (graine 42) : un groupe de quasi-doublons reste entier dans une seule partition.

| Partition | SMS (tâche binaire) | Smishing | Taux | Spam (sonde) |
|---|---:|---:|---:|---:|
| Entraînement | 3 667 | 288 | 7,85 % | 303 |
| Validation | 785 | 62 | 7,90 % | 64 |
| Test interne | 786 | 62 | 7,89 % | 63 |
| Test externe | 2 511 | 950 | 37,8 % | 1 251 |

### 3.5 Décalage de domaine

| Indicateur | Corpus d'entraînement | Test externe |
|---|---:|---:|
| Smishing contenant une URL | 21 % | 85 % |
| Smishing contenant un numéro de téléphone | 74 % | 9 % |
| Mots hors vocabulaire | 8,5 % (validation) | 17 % (SmishTank), 22 % (ExAIS) |

219 des 412 smishing du corpus viennent de la collection UCI de 2011, surtout des arnaques britanniques à numéros surtaxés.

![Décalage de domaine](reports/figures/eda_domain_shift.png)

## 4. Prétraitement

Chaîne commune aux quatre modèles et à l'application (`src/preprocessing/`) :

1. `clean_text` : entités HTML, normalisation Unicode NFKC, caractères de contrôle, espaces.
2. `mask_pii` : e-mails, téléphones et mots de passe remplacés par des tokens.
3. `normalize` : minuscules, `<url>`, `<phone>`, `<email>`, `<num>`.
4. `tokenize` : expression régulière qui conserve `acc0unt`, `paypa1` et `don't`. Les mots vides sont gardés (les négations comptent) et il n'y a pas de racinisation.

| Branche | Modèles | Représentation |
|---|---|---|
| A | LR, MLP | TF-IDF, n-grammes de mots 1-2 et de caractères 2-5, `min_df = 2` : **36 811 features** |
| B | SimpleRNN, LSTM | identifiants de mots, vocabulaire de **2 876** entrées (`min_freq = 2`), 64 tokens au plus, *padding* masqué |

Tout ce qui s'apprend (vocabulaire, IDF, poids) est appris **sur l'entraînement seul**.

## 5. Modèles

Les quatre modèles produisent un logit z et un score σ(z) = 1 / (1 + e^(−z)). La décision est « Phishing » si le score atteint le seuil.

| Modèle | Architecture retenue | Paramètres |
|---|---|---:|
| Régression logistique | TF-IDF → z = wᵀx + b, pénalité L2 (C = 0,3) | 36 812 |
| MLP | 36 811 → 512 → 128 → 1, ReLU, dropout 0,2 | 18 913 537 |
| SimpleRNN | Embedding 128 → RNN 64 (tanh) → dropout 0,5 → Dense 1 | 380 609 |
| LSTM | Embedding 64 → LSTM 128 → dropout 0,5 → Dense 1 | 283 521 |

SimpleRNN, avec les mêmes poids à chaque pas de temps :

```text
h_t = tanh(W_xh x_t + b_xh + W_hh h_(t-1) + b_hh)
```

LSTM :

```text
i_t = σ(W_ii x_t + W_hi h_(t-1) + b_i)       porte d'entrée
f_t = σ(W_if x_t + W_hf h_(t-1) + b_f)       porte d'oubli
g_t = tanh(W_ig x_t + W_hg h_(t-1) + b_g)    candidat
o_t = σ(W_io x_t + W_ho h_(t-1) + b_o)       porte de sortie
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t              état de cellule
h_t = o_t ⊙ tanh(c_t)                        état caché
```

Les trois réseaux utilisent Adam, l'entropie croisée binaire, l'écrêtage du gradient (norme 1,0) et un arrêt précoce sur l'AP de validation (patience 6). Le LSTM retenu pondère la classe positive (`pos_weight` ≈ 11,7).

## 6. Protocole expérimental

| Élément | Choix |
|---|---|
| Sélection des hyperparamètres | AP de validation, puis log-loss (tolérance 0,002), puis nombre de paramètres |
| Budget de recherche | LR : grille de 42 configurations ; MLP : 16 sur 192 ; SimpleRNN : 16 sur 384 ; LSTM : les mêmes 16 |
| Seuils | 0,5 (référence) et seuil maximisant le F1 sur la validation |
| Graines | 5 pour les réseaux (0 à 4) ; modèle déployé : graine 0, fixée à l'avance |
| Test interne | lu à la fin, jamais pour décider |
| Test externe | jamais utilisé pour entraîner, régler, seuiller ou sélectionner |
| Incertitude | IC bootstrap à 95 % (2 000 tirages), McNemar exact avec correction de Bonferroni, 5 découpages alternatifs |

| Modèle | Seuil de validation |
|---|---:|
| Régression logistique | 0,187 |
| MLP | 0,493 |
| SimpleRNN | 0,417 |
| LSTM | 0,918 |

## 7. Résultats détaillés

### 7.1 Test interne (786 SMS, 62 smishing)

| Modèle | F1 | IC 95 % du F1 (graine 0) | Précision | Rappel | AP | ROC-AUC |
|---|---:|---|---:|---:|---:|---:|
| LR | **0,951** | [0,909 ; 0,984] | 0,967 | **0,935** | **0,986** | **0,998** |
| MLP | 0,920 ± 0,014 | [0,878 ; 0,968] | 0,938 | 0,903 | 0,978 | 0,996 |
| SimpleRNN | 0,886 ± 0,027 | [0,838 ; 0,951] | 0,926 | 0,852 | 0,931 | 0,976 |
| LSTM | 0,911 ± 0,014 | [0,873 ; 0,975] | **0,968** | 0,861 | 0,931 | 0,970 |

Les intervalles se recouvrent tous et aucune paire n'est significative au test de McNemar (p brut ≥ 0,146).

### 7.2 Test externe (950 smishing, 1 561 légitimes)

| Modèle | F1 | Rappel SmishTank | Fausses alertes ExAIS | AP | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LR | 0,631 | 0,705 | 32,2 % | 0,498 | 0,721 |
| MLP | **0,658 ± 0,007** | **0,707** | 26,9 % | **0,598** | 0,763 |
| SimpleRNN | 0,536 ± 0,071 | 0,520 | 25,2 % | 0,504 | 0,686 |
| LSTM | 0,618 ± 0,086 | 0,600 | **19,7 %** | 0,578 | **0,769** |

L'AP perd de 35 à 49 points. Sur le découpage principal, le MLP et le LSTM font significativement mieux que la régression logistique (p < 10⁻⁶ et p = 0,002).

Les positifs et les négatifs de ce test viennent de sources, de pays et d'époques différents. Le rappel et les fausses alertes sont donc donnés séparément.

### 7.3 Rappel par catégorie SmishTank

| Catégorie (n) | LR | MLP | SimpleRNN | LSTM |
|---|---:|---:|---:|---:|
| Alerte de compte (275) | 0,92 | 0,92 | 0,57 | 0,76 |
| Publicité (237) | 0,60 | 0,64 | 0,59 | 0,52 |
| Livraison (141) | 0,82 | 0,80 | 0,42 | 0,69 |
| Prix et concours (53) | 0,85 | 0,84 | 0,60 | 0,66 |
| Finance et crypto (60) | 0,58 | 0,65 | 0,48 | 0,47 |
| Faux numéro et romance (65) | 0,06 | 0,15 | 0,35 | 0,19 |

Les arnaques conversationnelles n'ont aucun équivalent dans le corpus d'entraînement et passent presque toutes inaperçues.

![Rappel externe par catégorie](reports/figures/external_recall_by_category.png)

### 7.4 SimpleRNN contre LSTM à configuration égale

Les configurations retenues diffèrent entre les deux réseaux (embedding, taille cachée, pondération), donc leur écart ne mesure pas seulement l'effet des portes. Les versions de référence partagent exactement la même configuration :

| Versions de référence (5 graines) | SimpleRNN | LSTM |
|---|---:|---:|
| F1, test interne | 0,874 | 0,906 |
| AP, test interne | 0,930 | 0,939 |
| AP, test externe | 0,524 | 0,520 |
| F1, test externe | 0,506 ± 0,058 | 0,555 ± 0,067 |

À configuration égale, le LSTM garde un léger avantage en distribution. Hors distribution, il n'a aucun avantage en AP ; en F1, l'écart (0,555 contre 0,506) reste de l'ordre de la variabilité entre graines.

### 7.5 Sensibilité au découpage (5 autres partitions, graine 0)

| Modèle | F1 interne | AP interne | AP externe |
|---|---:|---:|---:|
| LR | 0,957 ± 0,017 | 0,993 | 0,497 ± 0,015 |
| MLP | 0,961 ± 0,015 | 0,995 | 0,561 ± 0,034 |
| SimpleRNN | 0,934 ± 0,015 | 0,975 | 0,562 ± 0,024 |
| LSTM | 0,955 ± 0,009 | 0,983 | 0,547 ± 0,040 |

Le MLP devance la régression logistique en AP externe sur les six découpages évalués. L'ordre entre les trois réseaux, lui, n'est pas stable. Ces découpages partagent le même test externe : ils montrent la stabilité vis-à-vis des données d'entraînement, pas vis-à-vis d'une autre source externe.

### 7.6 Quantité de données (AP de validation)

| Part de l'entraînement | LR | MLP | SimpleRNN | LSTM |
|---|---:|---:|---:|---:|
| 10 % | 0,973 | 0,954 | 0,880 | 0,878 |
| 25 % | 0,990 | 0,978 | 0,932 | 0,943 |
| 50 % | 0,989 | 0,991 | 0,933 | 0,975 |
| 100 % | 0,990 | 0,997 | 0,982 | 0,984 |

La régression logistique sature dès 25 % des données ; les réseaux ont besoin de beaucoup plus d'exemples.

![Courbes d'apprentissage](reports/figures/learning_curves.png)

### 7.7 Raccourcis appris et sonde spam

| Rappel sur le test interne | LR | MLP | SimpleRNN | LSTM |
|---|---:|---:|---:|---:|
| SMS sans numéro de téléphone | 0,79 | 0,73 | 0,62 | 0,59 |
| SMS avec numéro de téléphone | 1,00 | 0,98 | 0,95 | 0,98 |
| SMS de plus de 25 tokens | 0,96 | 0,92 | 0,86 | 0,87 |

| Spam signalé comme phishing | LR | MLP | SimpleRNN | LSTM |
|---|---:|---:|---:|---:|
| Spam du corpus, test (63) | 73 % | 71 % | 57 % | 64 % |
| Spam ExAIS (1 251) | 39 % | 28 % | 24 % | 27 % |

Les modèles détectent en bonne partie le message commercial non sollicité, et pas uniquement la fraude.

### 7.8 Seuil et calibration

| Modèle | Brier | ECE |
|---|---:|---:|
| LR | 0,020 | 0,057 |
| MLP | 0,008 | 0,010 |
| SimpleRNN | 0,014 | 0,012 |
| LSTM | 0,010 | 0,010 |

La régression logistique est sous-confiante. Au seuil 0,5, son F1 interne tombe de 0,951 à 0,819 et elle ne détecte plus que 5,1 % des smishing SmishTank. Le choix du seuil compte autant que celui du modèle.

![Diagramme de fiabilité](reports/figures/calibration_test.png)

### 7.9 Coût (modèles déployés, CPU Apple M1 Pro)

| Modèle | Paramètres | Fichier | Entraînement | Latence pour 1 SMS |
|---|---:|---:|---:|---:|
| LR | 36 812 | 0,95 Mo | 0,5 s | ≈ 0,7 ms |
| MLP | 18 913 537 | 72,8 Mo | 26,6 s | ≈ 3 ms |
| SimpleRNN | 380 609 | 1,5 Mo | 11,3 s | ≈ 0,15 ms |
| LSTM | 283 521 | 1,1 Mo | 23,2 s | ≈ 0,3 ms |

## 8. Conclusions

1. **En distribution**, la non-linéarité et l'ordre des mots n'apportent rien : le corpus se sépare bien avec des indices lexicaux.
2. **Sous changement de domaine**, le MLP classe mieux que la régression logistique, mais ce gain reste petit devant la perte due au domaine.
3. **Les réseaux ne sont utiles que** si les données sont suffisantes, le seuil choisi sur la validation et l'évaluation faite hors distribution.
4. **Recommandation** : la régression logistique avec un seuil de validation, éventuellement le MLP en second avis, et un effort porté sur des données récentes et variées.

## 9. Limites et éthique

- Test interne petit (62 smishing) : les intervalles de confiance sont larges.
- Données d'entraînement anciennes et étroites.
- La frontière entre spam et smishing est floue et les étiquettes viennent des auteurs du corpus.
- Recherche d'hyperparamètres limitée à 16 configurations par réseau.
- SMS en anglais uniquement : ni e-mails ni autres langues.
- Les scores ne sont pas des probabilités fiables, surtout hors distribution.
- Un attaquant qui connaît les mots déclencheurs peut les éviter.
- Une fausse alerte peut faire ignorer un vrai message et un oubli donne une fausse assurance : la décision reste humaine.

## 10. Installation et utilisation

Prérequis : Python 3.14 et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/hichamouaouche/Phish_or_Legit.git
cd Phish_or_Legit
uv sync --dev
uv run streamlit run app/streamlit_app.py
```

L'application s'ouvre sur `http://localhost:8501`. Elle charge les modèles de `artifacts/` et ne réentraîne rien.

| Onglet | Contenu |
|---|---|
| Analyser un message | scores et décisions des 4 modèles, exemples, seuil réglable, explication de la régression logistique |
| Résultats comparatifs | tableaux, tests statistiques, coût, figures |
| Test externe & robustesse | généralisation, sonde spam, cas synthétiques |
| Limites | limites et éthique |
| Méthode | architectures et configurations |
| Projet | contexte et auteur |

Déploiement sur Streamlit Community Cloud : fichier principal `app/streamlit_app.py`, dépendances dans `requirements.txt`.

Utilisation depuis Python, à la racine du dépôt :

```python
from src.models.registry import load_model
from src.paths import ARTIFACTS

model = load_model("logreg", ARTIFACTS)   # logreg, mlp, simplernn ou lstm
print(model.predict_proba(["Your parcel is on hold, confirm at parcel-help.info"]))
```

## 11. Scénarios de test de l'application

Captures réalisées avec l'application lancée en local. Les messages sont les exemples intégrés à l'application : ils illustrent le comportement des modèles et ne constituent pas une mesure de performance.

| N° | Scénario | Attendu | LR | MLP | SimpleRNN | LSTM |
|---:|---|---|---|---|---|---|
| 1 | Arnaque au lot | phishing | 0,895 ✅ | 1,000 ✅ | 0,985 ✅ | 1,000 ✅ |
| 2 | Colis bloqué, seuil de validation | phishing | 0,207 ✅ | 0,987 ✅ | 0,739 ✅ | 0,566 ❌ |
| 3 | Colis bloqué, seuil 0,5 | phishing | 0,207 ❌ | 0,987 ✅ | 0,739 ✅ | 0,566 ✅ |
| 4 | Compte bancaire | phishing | 0,230 ✅ | 0,987 ✅ | 0,869 ✅ | 0,361 ❌ |
| 5 | Message amical | légitime | 0,046 ✅ | 0,000 ✅ | 0,001 ✅ | 0,000 ✅ |
| 6 | Code de vérification | légitime | 0,138 ✅ | 0,031 ✅ | 0,000 ✅ | 0,000 ✅ |
| 7 | Alerte bancaire (Nigeria) | légitime | 0,203 ❌ | 0,977 ❌ | 0,996 ❌ | 0,006 ✅ |

*Chaque case donne le score du modèle et indique si sa décision est correcte.*

### Scénario 1 : arnaque au lot
Proche du style du corpus d'entraînement : les quatre modèles sont d'accord.

![Arnaque au lot](assets/screenshots/01_arnaque_lot.jpg)

### Scénarios 2 et 3 : colis bloqué, effet du seuil
Les scores ne changent pas, seule la règle de décision change. Au seuil 0,5, la régression logistique manque le message et le LSTM le détecte.

![Colis bloqué au seuil de validation](assets/screenshots/02_colis_seuil_validation.jpg)

![Colis bloqué au seuil 0,5](assets/screenshots/03_colis_seuil_05.jpg)

### Scénario 4 : compte bancaire
Smishing moderne à lien : le LSTM reste sous son seuil élevé (0,918).

![Compte bancaire](assets/screenshots/04_compte_bancaire.jpg)

### Scénario 5 : message amical

![Message amical](assets/screenshots/05_message_amical.jpg)

### Scénario 6 : code de vérification
Message légitime contenant des termes sensibles, correctement classé par les quatre modèles.

![Code de vérification](assets/screenshots/06_code_verification.jpg)

### Scénario 7 : alerte bancaire légitime
Fausse alerte de trois modèles sur un style peu représenté dans le corpus d'entraînement.

![Alerte bancaire légitime](assets/screenshots/07_alerte_banque_legitime.jpg)

### Explication d'une décision
Contribution de chaque n-gramme au score de la régression logistique (scénario 1).

![Explication de la régression logistique](assets/screenshots/08_explication_logreg.jpg)

### Onglets de résultats et de limites

![Résultats comparatifs](assets/screenshots/09_resultats_comparatifs.jpg)

![Test externe](assets/screenshots/10_test_externe.jpg)

![Limites](assets/screenshots/11_limites.jpg)

## 12. Tests automatiques

```bash
uv run pytest -q
```

La suite compte 35 tests : intégrité des données et absence de fuite, dimensions et équations des réseaux, métriques, prétraitement, chargement des modèles et reproductibilité.

| Situation | Résultat |
|---|---|
| Clone du dépôt, sans données | 22 réussis, 13 ignorés |
| Corpus présent, test externe non construit | 33 réussis, 2 ignorés |

## 13. Reproductibilité

**Depuis un clone**, l'application, les modèles sauvegardés, les métriques (`reports/`) et les tests indépendants des données fonctionnent.

**Le réentraînement complet demande des fichiers non distribués ici** :

| Fichier | Utilisé par | Origine |
|---|---|---|
| `data/sms_spam_collection.tsv` | `src.data.build_dataset` (repère la provenance) | UCI SMS Spam Collection |
| `data/messages_synthetic.csv` | `src.data.build_robustness` | laboratoire d'origine |
| `data/raw/hard_cases.csv` | `src.data.build_robustness` | 40 cas écrits à la main |
| `data/messages.csv` | `src/pipeline.py`, `src/evaluate.py` | laboratoire d'origine |

Une fois ces fichiers en place, la chaîne complète dure environ une heure sur CPU :

```bash
uv run python -m src.data.fetch              # télécharge et vérifie les SHA-256
uv run python -m src.data.build_dataset      # corpus et découpage groupé
uv run python -m src.data.build_external     # test externe
uv run python -m src.data.build_robustness   # jeux de robustesse
uv run python -m src.evaluation.eda          # analyse exploratoire
uv run python -m src.training.search         # recherche d'hyperparamètres
uv run python -m src.training.final          # entraînement final, 5 graines
uv run python -m src.training.learning_curves
uv run python -m src.evaluation.evaluate_all # métriques, tests statistiques, figures
```

`training.final` écrase `artifacts/` ; `eda`, `search`, `final`, `learning_curves` et `evaluate_all` réécrivent des fichiers de `reports/`. Les résultats publiés ont été produits sur Apple M1 Pro (CPU) ; un autre matériel ou une autre version de PyTorch peut changer les dernières décimales.

## 14. Structure du dépôt

```text
app/          application Streamlit
artifacts/    modèles, vectoriseurs, vocabulaires, seuils, manifest.json
configs/      graines, ratios de découpage, règles de sélection
notebooks/    analyse exploratoire et comparaison des modèles
reports/      figures et métriques (CSV, JSON)
src/          data, preprocessing, models, training, evaluation
tests/        tests pytest
assets/       captures d'écran de l'application
```

## 15. Auteur

Hicham Ouaouche
