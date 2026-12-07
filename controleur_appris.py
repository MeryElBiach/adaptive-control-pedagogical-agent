"""Étape 3 : le contrôleur appris (Q-learning).

Le contrôleur apprend seul, par essais et erreurs, quand arrêter, vérifier ou corriger.
    - Entraînement : 80 % des exercices (800), en rejouant les chaînes enregistrées.
    - Test         : les 20 % restants (200), jamais vus pendant l'entraînement.

Le Q-learning remplit un tableau Q[état, action] : la valeur moyenne (en points) qu'on
obtient en choisissant cette action dans cet état. À la fin, dans chaque état, le contrôleur
choisit l'action qui a la plus grande valeur.

Utilisation :
    python controleur_appris.py
"""

import os

import numpy as np
import pandas as pd

from config import RESULTATS_DIR
from env_rl import (ARRETER, CORRIGER, ERREUR, MAX_CORRECTIONS, NOMS_ACTIONS, NON_VERIFIEE, VERIFIER,
                    EnvControleur, actions_possibles, charger_chaines, politique_fixe,
                    politique_heuristique, politique_sans_verification, rejouer, separer_train_test)

VERSION = "v1"            # v1 = vérification par le LLM (chaines_*.csv)

NB_EPISODES = 30_000      # nombre d'exercices joués pendant l'entraînement
ALPHA_MIN = 0.01          # vitesse d'apprentissage : 1/n au début (n = nombre d'essais), puis au moins 0,01
GAMMA = 1.0               # pas de dévalorisation : un épisode dure au plus 5 actions
EPSILON_DEBUT = 1.0       # au début, le contrôleur essaie des actions au hasard...
EPSILON_FIN = 0.05        # ... puis il suit de plus en plus ce qu'il a appris
GRAINE = 0


def nouvelle_table():
    """Tableau Q : longueur (2) x tours (3) x verdict (3) x action (3), rempli de zéros."""
    return np.zeros((2, MAX_CORRECTIONS + 1, 3, 3))


def meilleure_action(Q, etat):
    """L'action autorisée qui a la plus grande valeur dans cet état."""
    possibles = actions_possibles(etat)
    valeurs = [Q[tuple(etat)][a] for a in possibles]
    return possibles[int(np.argmax(valeurs))]


def entrainer(env, rng):
    """Q-learning : joue NB_EPISODES exercices et met à jour le tableau Q après chaque action."""
    Q = nouvelle_table()
    visites = np.zeros_like(Q)       # nombre de fois où chaque action a été essayée dans chaque état
    recompenses = []
    for episode in range(NB_EPISODES):
        # epsilon diminue de EPSILON_DEBUT à EPSILON_FIN pendant les 80 % premiers épisodes
        epsilon = max(EPSILON_FIN, EPSILON_DEBUT - (EPSILON_DEBUT - EPSILON_FIN) * episode / (0.8 * NB_EPISODES))
        etat, _ = env.reset(seed=int(rng.integers(1_000_000_000)))
        total, fini = 0.0, False
        while not fini:
            possibles = actions_possibles(etat)
            if rng.random() < epsilon:
                action = int(rng.choice(possibles))          # explorer
            else:
                action = meilleure_action(Q, etat)            # exploiter
            nouvel_etat, recompense, fini, _, _ = env.step(action)

            futur = 0.0 if fini else max(Q[tuple(nouvel_etat)][a] for a in actions_possibles(nouvel_etat))
            cible = recompense + GAMMA * futur
            case = tuple(etat) + (action,)
            visites[case] += 1
            alpha = max(ALPHA_MIN, 1.0 / visites[case])   # on apprend vite au début, puis de plus en plus doucement
            Q[case] += alpha * (cible - Q[case])

            etat, total = nouvel_etat, total + recompense
        recompenses.append(total)
    return Q, recompenses


def politique_apprise(Q):
    """Transforme le tableau Q en stratégie utilisable par rejouer()."""
    return lambda etat: meilleure_action(Q, etat)


def afficher_regle(Q):
    """Affiche, pour chaque état où il y a un vrai choix, les valeurs et l'action apprise."""
    situations = [
        (0, NON_VERIFIEE, "réponse initiale, pas encore vérifiée", VERIFIER),
        (0, ERREUR, "erreur signalée à la 1re vérification", CORRIGER),
        (1, NON_VERIFIEE, "réponse corrigée, pas encore vérifiée", VERIFIER),
        (1, ERREUR, "erreur signalée à la 2e vérification", CORRIGER),
    ]
    lignes = []
    for longueur, nom_longueur in [(0, "court"), (1, "long")]:
        for tours, verdict, description, autre in situations:
            etat = (longueur, tours, verdict)
            lignes.append({
                "énoncé": nom_longueur,
                "situation": description,
                "Q(arrêter)": round(Q[etat][ARRETER], 3),
                "Q(autre action)": f"{NOMS_ACTIONS[autre]} : {Q[etat][autre]:.3f}",
                "action apprise": NOMS_ACTIONS[meilleure_action(Q, etat)],
            })
    print("\n=== Règle apprise ===")
    print(pd.DataFrame(lignes).to_string(index=False))


if __name__ == "__main__":
    rng = np.random.default_rng(GRAINE)
    chaines = charger_chaines()
    train, test = separer_train_test(chaines)
    print(f"Entraînement : {len(train)} exercices | Test : {len(test)} exercices")

    # 1. Entraînement
    Q, recompenses = entrainer(EnvControleur(train), rng)
    print(f"\n=== Apprentissage ({NB_EPISODES} épisodes) : récompense moyenne par tranche ===")
    taille = NB_EPISODES // 6
    for debut in range(0, NB_EPISODES, taille):
        print(f"Épisodes {debut + 1:>6} à {debut + taille:>6} : {np.mean(recompenses[debut:debut + taille]):.3f}")

    afficher_regle(Q)

    os.makedirs(RESULTATS_DIR, exist_ok=True)
    chemin_q = os.path.join(RESULTATS_DIR, f"q_table_{VERSION}.npy")
    np.save(chemin_q, Q)
    print(f"\nTableau Q enregistré : {chemin_q}")

    # 2. Test sur les 200 exercices jamais vus, avec les mêmes exercices pour toutes les stratégies
    strategies = {
        "Sans vérification": politique_sans_verification,
        "Fixe": politique_fixe,
        "Heuristique": politique_heuristique,
        "Appris (Q-learning)": politique_apprise(Q),
    }
    env_test = EnvControleur(test)
    resultats = pd.DataFrame({nom: rejouer(env_test, p) for nom, p in strategies.items()}).T
    print(f"\n=== Test sur les {len(test)} exercices jamais vus ===")
    print(resultats.round(3).to_string())