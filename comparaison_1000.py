"""Fixe et heuristique sur les 1 000 exercices (annexe du rapport).

Le fixe et l'heuristique n'ont pas besoin d'entraînement : on peut donc les évaluer sur les
1 000 exercices. On compare ces résultats à ceux des 200 exercices de test, pour vérifier que
les tendances sont les mêmes. Le contrôleur appris n'est pas inclus : il a appris sur 800 de
ces exercices, donc il ne peut être évalué que sur les 200 de test.

Ce fichier ne modifie aucun fichier existant : il réutilise env_rl.py.

Utilisation : python comparaison_1000.py
Résultat    : resultats/comparaison_1000.csv
"""

import os

import pandas as pd

from config import RESULTATS_DIR
from env_rl import (EnvControleur, charger_chaines, politique_fixe, politique_heuristique,
                    politique_sans_verification, rejouer, separer_train_test)

VERSIONS = {"v1": RESULTATS_DIR, "v2": os.path.join(RESULTATS_DIR, "v2")}
STRATEGIES = {"Sans vérification": politique_sans_verification, "Fixe": politique_fixe,
              "Heuristique": politique_heuristique}

lignes = []
for version, dossier in VERSIONS.items():
    chaines = charger_chaines(dossier)
    _, test = separer_train_test(chaines)
    groupes = {"1 000 exercices": chaines, "200 de test": test}
    for groupe, df in groupes.items():
        for longueur in ["tous", "courts", "longs"]:
            if longueur == "tous":
                partie = df
            else:
                partie = df[df["long"] == (1 if longueur == "longs" else 0)]
            env = EnvControleur(partie)
            for nom, politique in STRATEGIES.items():
                r = rejouer(env, politique)
                lignes.append({"version": version, "exercices": groupe, "énoncés": longueur,
                               "n": len(partie), "stratégie": nom,
                               "exactitude (%)": round(r["exactitude (%)"], 1),
                               "appels moyens": round(r["appels moyens"], 2),
                               "récompense moyenne": round(r["récompense moyenne"], 3)})

resultats = pd.DataFrame(lignes)
for (version, longueur), bloc in resultats.groupby(["version", "énoncés"], sort=False):
    print(f"\n=== Version {version}, énoncés : {longueur} ===")
    tableau = bloc.pivot_table(index="stratégie", columns="exercices",
                               values=["exactitude (%)", "appels moyens"], sort=False)
    print(tableau.to_string())

chemin = os.path.join(RESULTATS_DIR, "comparaison_1000.csv")
resultats.to_csv(chemin, index=False)
print(f"\nRésultats enregistrés dans {chemin}")
