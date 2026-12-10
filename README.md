# OTTO – Multi-Objective Recommender System

 🎥 **Vidéo de présentation** : [Regarder sur Google Drive](https://drive.google.com/file/d/1TlXlYQq90L_q49nQjV5IZGqnAqNu6fB0/view?usp=sharing)

 
Solution à la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).
 
**Score Kaggle (privé) : 0,56526**
 
## Architecture
 
### Le problème
 
```mermaid
flowchart LR
    classDef in fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef task fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef out fill:#E1F5EE,stroke:#0F6E56,color:#085041
 
    S["Session d'un utilisateur<br/>clics · paniers · commandes<br/>dans l'ordre du temps"]:::in --> P["Prédire les<br/>prochaines actions"]:::task
    P --> C["20 articles<br/>qu'il va cliquer"]:::out
    P --> K["20 articles<br/>qu'il va mettre au panier"]:::out
    P --> O["20 articles<br/>qu'il va commander"]:::out
```
 
- **Données** : ≈ 12,9 M sessions d'entraînement (2 M utilisées), 1,67 M sessions de test.
- **Métrique** : Recall@20 pondéré = **0,10** × clics + **0,30** × paniers + **0,60** × commandes.
 
### Vue d'ensemble
 
```mermaid
flowchart LR
    classDef data fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef cov fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef rr fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef out fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
 
    D["Train (2 M sessions)<br/>+ Test"]:::data --> M["3 matrices de<br/>co-visitation"]:::cov
    M --> R["Re-ranking<br/>par session"]:::rr
    T["Historique de la<br/>session de test"]:::data --> R
    R --> SUB(["Soumission<br/>5 015 409 lignes"]):::out
```
 
- **Étape 1 (hors ligne)** : apprendre quels articles vont ensemble.
- **Étape 2 (par session)** : classer les candidats et garder les 20 meilleurs.
 
### Les matrices de co-visitation
 
```mermaid
flowchart TB
    classDef data fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef step fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef cov fill:#EEEDFE,stroke:#534AB7,color:#3C3489
 
    D["30 derniers événements<br/>de chaque session"]:::data --> PAIR["Paires d'articles (A, B)<br/>vus dans la même session"]:::step
    PAIR --> M1["Clicks<br/>écart < 24 h<br/>poids : plus récent = plus fort"]:::cov
    PAIR --> M2["Carts-orders<br/>écart < 24 h<br/>poids : clic 1 · panier 6 · commande 3"]:::cov
    PAIR --> M3["Buy2buy<br/>paniers et commandes<br/>écart < 14 jours"]:::cov
    M1 --> TOP["Pour chaque article :<br/>ses 20 voisins les plus liés"]:::step
    M2 --> TOP
    M3 --> TOP
```
 
- Idée : **« ceux qui ont regardé A ont aussi regardé B »**, compté sur des millions de sessions.
 
### Le re-ranking
 
```mermaid
flowchart TB
    classDef in fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef dec fill:#FAEEDA,stroke:#854F0B,color:#633806
    classDef a fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef b fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef out fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
 
    H["Historique de la session"]:::in --> Q{"20 articles<br/>différents ou plus ?"}:::dec
    Q -->|"oui"| A["Classer l'historique<br/>récence × type d'événement"]:::a
    Q -->|"non"| B["Garder l'historique<br/>+ ajouter les voisins<br/>des matrices"]:::b
    B --> F["Compléter avec les<br/>articles populaires"]:::b
    A --> OUT(["Top 20 par type<br/>clics · paniers · commandes"]):::out
    F --> OUT
```
 
- **Clics** : matrice *clicks*. **Paniers et commandes** : matrices *carts-orders* + *buy2buy*.
 
## Réglages
 
| Paramètre | Valeur |
|---|---|
| Sessions d'entraînement utilisées | 2 000 000 (sur ≈ 12,9 M) |
| Voisins gardés par article (`TOPK`) | 20 |
| Poids des événements | clic 1 · panier 6 · commande 3 |
| Lignes soumises | 5 015 409 (1 671 803 sessions × 3 types) |
 
## Reproduire
 
Le notebook `otto_baseline.ipynb` tourne sur Kaggle, avec le jeu de données de la compétition ajouté en entrée. `otto_baseline.py` contient le même code en script.
 
```bash
pip install -r requirements.txt
python otto_baseline.py
```
 
## Pistes d'amélioration
 
- utiliser toutes les sessions d'entraînement ;
- entraîner un modèle de classement (par exemple LightGBM ranker) sur les candidats générés par les matrices.
 
