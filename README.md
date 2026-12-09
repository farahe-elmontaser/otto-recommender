# OTTO – Multi-Objective Recommender System

Solution à la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

**Score Kaggle (privé) : 0,56526**

## Le problème

Chaque utilisateur a une **session** : une suite de clics, d'ajouts au panier et de commandes sur le site e-commerce OTTO. Pour chaque session de test, il faut prédire 20 articles pour chacun des trois types d'action :

- les **clics** ;
- les **ajouts au panier** ;
- les **commandes**.

La métrique est le Recall@20 pondéré : 0,10 × clics + 0,30 × paniers + 0,60 × commandes.

## Méthode : co-visitation + re-ranking

```mermaid
flowchart LR
    D["Train (2 M sessions) + Test"] --> M["3 matrices de co-visitation"]
    M --> R["Re-ranking par session"]
    T["Historique de la session"] --> R
    R --> S(["20 articles × 3 types"])
```

**1. Matrices de co-visitation.** Sur les 30 derniers événements de chaque session, on compte les paires d'articles vus ensemble :

| Matrice | Paires gardées | Poids |
|---|---|---|
| Clicks | écart < 24 h | plus fort pour les événements récents |
| Carts-orders | écart < 24 h | clic 1 · panier 6 · commande 3 |
| Buy2buy | paniers et commandes, écart < 14 jours | 1 |

Pour chaque article, on garde ses 20 voisins les plus liés.

**2. Re-ranking.** Pour chaque session :

- si l'historique contient au moins 20 articles différents, on le classe selon la récence et le type d'événement ;
- sinon, on garde l'historique, on ajoute les voisins des matrices (*clicks* pour les clics, *carts-orders* et *buy2buy* pour les paniers et commandes), puis on complète avec les articles les plus populaires.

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
