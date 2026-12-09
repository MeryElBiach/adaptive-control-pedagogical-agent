"""Version 2 — contrôleur fixe, rejoué sur les chaînes v2 (vérification par self-consistency).

Règle (identique à la version 1) :
    résoudre -> vérifier -> corriger seulement si le verdict est WRONG -> arrêter

Aucun appel au modèle : la règle est rejouée sur les chaînes de resultats/v2/,
avec le même environnement que le contrôleur appris (env_rl.py). Pour comparer,
la même règle est aussi rejouée sur les chaînes de la version 1.

Utilisation : python controleur_fixe_v2.py
Résultat    : resultats/v2/fixe.csv (une ligne par exercice)
"""

import os

import pandas as pd

from config import RESULTATS_DIR
from env_rl import EnvControleur, charger_chaines, politique_fixe, separer_train_test
from resultats import tableau_resultats

DOSSIER_V2 = os.path.join(RESULTATS_DIR, "v2")


def rejouer_par_exercice(chaines, politique):
    """Applique une règle à chaque exercice et renvoie une ligne par exercice."""
    env = EnvControleur(chaines)
    lignes = []
    for index in range(len(env.chaines)):
        etat, info = env.reset(options={"index": index})
        fini = False
        while not fini:
            etat, _, fini, _, info = env.step(politique(etat))
        exercice = env.chaines.iloc[index]
        lignes.append({
            "id": int(exercice["id"]),
            "longueur": exercice["longueur"],
            "verdict_1": exercice["verdict_1"],
            "juste_initiale": bool(exercice["juste_0"]),
            "juste_finale": bool(info["juste"]),
            "nb_appels": int(info["nb_appels"]),
        })
    return pd.DataFrame(lignes)


def bilan(chaines, politique, titre):
    """Affiche les résultats sur les 1 000 exercices et sur les 200 exercices de test."""
    _, test = separer_train_test(chaines)
    tous = rejouer_par_exercice(chaines, politique)
    sur_test = tous[tous["id"].isin(test["id"])]
    print(f"\n=== {titre} : tous les exercices ({len(tous)}) ===")
    print(tableau_resultats(tous).to_string())
    print(f"\n=== {titre} : exercices de test ({len(sur_test)}) ===")
    print(tableau_resultats(sur_test).to_string())
    return tous, sur_test


if __name__ == "__main__":
    print("--- Version 2 ---")
    v2, v2_test = bilan(charger_chaines(dossier=DOSSIER_V2), politique_fixe, "Fixe v2")
    os.makedirs(DOSSIER_V2, exist_ok=True)
    chemin = os.path.join(DOSSIER_V2, "fixe.csv")
    v2.to_csv(chemin, index=False)
    print(f"\nRésultats enregistrés dans {chemin}")

    print("\n--- Version 1 (même règle, pour comparer) ---")
    _, v1_test = bilan(charger_chaines(), politique_fixe, "Fixe v1")

    print("\n=== Comparaison sur les exercices de test ===")
    for nom, df in (("Fixe v1", v1_test), ("Fixe v2", v2_test)):
        print(f"{nom} : {100 * df['juste_finale'].mean():.1f} % juste, {df['nb_appels'].mean():.2f} appels "
              f"(sans vérification : {100 * df['juste_initiale'].mean():.1f} %)")