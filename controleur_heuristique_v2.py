"""Version 2 — contrôleur heuristique, rejoué sur les chaînes v2 (vérification par self-consistency).

Règle (identique à la version 1) : vérifier seulement si l'énoncé est long (plus de 43 mots).
    énoncé court : résoudre -> arrêter                                   (1 appel)
    énoncé long  : résoudre -> vérifier -> corriger si WRONG -> arrêter  (2 ou 3 appels)

Aucun appel au modèle : la règle est rejouée sur les chaînes de resultats/v2/,
avec le même environnement que le contrôleur appris (env_rl.py). Pour comparer,
la même règle est aussi rejouée sur les chaînes de la version 1.

Utilisation : python controleur_heuristique_v2.py
Résultat    : resultats/v2/heuristique.csv (une ligne par exercice)
"""

import os

from controleur_fixe_v2 import DOSSIER_V2, bilan
from env_rl import charger_chaines, politique_heuristique

if __name__ == "__main__":
    print("--- Version 2 ---")
    v2, v2_test = bilan(charger_chaines(dossier=DOSSIER_V2), politique_heuristique, "Heuristique v2")
    os.makedirs(DOSSIER_V2, exist_ok=True)
    chemin = os.path.join(DOSSIER_V2, "heuristique.csv")
    v2.to_csv(chemin, index=False)
    print(f"\nRésultats enregistrés dans {chemin}")

    print("\n--- Version 1 (même règle, pour comparer) ---")
    _, v1_test = bilan(charger_chaines(), politique_heuristique, "Heuristique v1")

    print("\n=== Comparaison sur les exercices de test ===")
    for nom, df in (("Heuristique v1", v1_test), ("Heuristique v2", v2_test)):
        print(f"{nom} : {100 * df['juste_finale'].mean():.1f} % juste, {df['nb_appels'].mean():.2f} appels "
              f"(sans vérification : {100 * df['juste_initiale'].mean():.1f} %)")