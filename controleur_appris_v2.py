"""Version 2 — contrôleur appris (Q-learning), entraîné avec plusieurs coûts d'appel.

Même Q-learning qu'en version 1 (fonctions reprises de controleur_appris.py, sans le modifier), mais :
    - il s'entraîne sur les chaînes v2 (vérification par self-consistency, resultats/v2/) ;
    - il est entraîné plusieurs fois, avec un coût d'appel différent à chaque fois ;
    - l'entraînement est plus long et plus précis (100 000 épisodes, moyenne exacte des essais),
      car en v2 les valeurs des actions sont très proches les unes des autres.

Pourquoi plusieurs coûts : la récompense vaut +1 pour une bonne réponse et -coût pour chaque
vérification ou correction. Si un appel coûte cher, vérifier ne vaut pas la peine ; s'il coûte
peu, vérifier devient rentable. On montre ainsi DANS QUELLES CONDITIONS l'adaptation apporte
un bénéfice, ce qui est la question du sujet.

Contrôle : pour chaque coût, on calcule aussi la meilleure règle EXACTE (en essayant toutes les
règles possibles sur les exercices d'entraînement) et on vérifie que le Q-learning l'a retrouvée.
Pour comparer, tout est refait sur les chaînes de la version 1.

Utilisation : python controleur_appris_v2.py      (quelques minutes)
Résultats   : resultats/v2/q_table_v2_cout_*.npy, resultats/v2/comparaison_couts.csv,
              resultats/v2/sortie_appris_v2.txt (tout ce qui s'affiche, en UTF-8)
"""

import contextlib
import itertools
import os
import sys

import numpy as np
import pandas as pd

import controleur_appris
import env_rl
from config import RESULTATS_DIR
from controleur_appris import GRAINE, afficher_regle, entrainer, meilleure_action, politique_apprise
from env_rl import (ARRETER, CORRIGER, ERREUR, NON_VERIFIEE, VERIFIER, EnvControleur, charger_chaines,
                    politique_fixe, politique_heuristique, politique_sans_verification, rejouer,
                    separer_train_test)

DOSSIER_V2 = os.path.join(RESULTATS_DIR, "v2")
COUTS = [0.10]                        # même récompense qu'en version 1     # pénalité par vérification ou correction
NB_EPISODES_V2 = 100_000              # entraînement plus long qu'en v1 (30 000)
ALPHA_MIN_V2 = 0.0                    # vitesse 1/n jusqu'au bout : la valeur devient la moyenne exacte des essais

# Les 4 décisions possibles pour un exercice, dans l'ordre où elles arrivent
DECISIONS = [
    ((0, NON_VERIFIEE), VERIFIER),    # vérifier la réponse initiale ?
    ((0, ERREUR), CORRIGER),          # corriger après la 1re erreur signalée ?
    ((1, NON_VERIFIEE), VERIFIER),    # revérifier la réponse corrigée ?
    ((1, ERREUR), CORRIGER),          # corriger après la 2e erreur signalée ?
]
NOMS_REGLES = {0: "arrêter", 1: "vérifier une fois", 2: "vérifier et corriger",
               3: "vérifier, corriger, revérifier", 4: "chaîne complète"}


# ---------------------------------------------------------------------------
# Une règle = jusqu'où aller dans la chaîne, pour un énoncé court et pour un énoncé long
# ---------------------------------------------------------------------------

def profondeur(choix):
    """Nombre de décisions « continuer » avant le premier « arrêter » (0 à 4)."""
    n = 0
    for continuer in choix:
        if not continuer:
            break
        n += 1
    return n


def regle_depuis_q(Q):
    """La règle suivie par le Q-learning : une profondeur pour les courts, une pour les longs."""
    return {longueur: profondeur([meilleure_action(Q, (longueur,) + etat) == action for etat, action in DECISIONS])
            for longueur in (0, 1)}


def politique_profondeur(regle):
    """Stratégie qui va jusqu'à la profondeur donnée dans la chaîne, selon la longueur de l'énoncé."""
    def politique(etat):
        longueur, tours, verdict = (int(x) for x in etat)
        for rang, ((t, v), action) in enumerate(DECISIONS):
            if (tours, verdict) == (t, v):
                return action if rang < regle[longueur] else ARRETER
        return ARRETER
    return politique


def regle_optimale_exacte(train):
    """Essaie toutes les profondeurs (0 à 4) sur l'entraînement et garde la meilleure, par longueur."""
    meilleure = {}
    for longueur in (0, 1):
        env = EnvControleur(train[train["long"] == longueur])
        recompenses = {p: rejouer(env, politique_profondeur({0: p, 1: p}))["récompense moyenne"] for p in range(5)}
        meilleure[longueur] = max(recompenses, key=recompenses.get)
    return meilleure


def texte_regle(regle):
    return f"court : {NOMS_REGLES[regle[0]]} | long : {NOMS_REGLES[regle[1]]}"


# ---------------------------------------------------------------------------
# Une expérience = une version (v1 ou v2) et un coût d'appel
# ---------------------------------------------------------------------------

def experience(version, chaines, cout):
    env_rl.COUT_APPEL = cout                       # le coût utilisé par l'environnement pour ce tour
    train, test = separer_train_test(chaines)
    Q, _ = entrainer(EnvControleur(train), np.random.default_rng(GRAINE))

    print(f"\n##### {version} — coût d'un appel : {cout} #####")
    afficher_regle(Q)
    if version == "v2":
        np.save(os.path.join(DOSSIER_V2, f"q_table_v2_cout_{cout}.npy"), Q)

    apprise, exacte = regle_depuis_q(Q), regle_optimale_exacte(train)
    print(f"\nRègle apprise (Q-learning) : {texte_regle(apprise)}")
    print(f"Meilleure règle exacte     : {texte_regle(exacte)}"
          f"  -> {'identique' if apprise == exacte else 'DIFFÉRENTE'}")

    env_test = EnvControleur(test)
    strategies = {
        "Sans vérification": politique_sans_verification,
        "Fixe": politique_fixe,
        "Heuristique": politique_heuristique,
        "Appris (Q-learning)": politique_apprise(Q),
    }
    lignes = []
    for nom, politique in strategies.items():
        mesures = rejouer(env_test, politique)
        lignes.append({"version": version, "coût": cout, "stratégie": nom,
                       "exactitude (%)": round(mesures["exactitude (%)"], 1),
                       "appels moyens": round(mesures["appels moyens"], 2),
                       "récompense moyenne": round(mesures["récompense moyenne"], 3)})
    resultats = pd.DataFrame(lignes)
    print(f"\n=== Test ({len(test)} exercices jamais vus) ===")
    print(resultats.drop(columns=["version", "coût"]).to_string(index=False))

    appris = resultats.iloc[-1]
    resume = {"version": version, "coût": cout, "règle apprise": texte_regle(apprise),
              "= règle exacte": "oui" if apprise == exacte else "non",
              "exactitude (%)": appris["exactitude (%)"], "appels moyens": appris["appels moyens"]}
    return resultats, resume


class Double:
    """Écrit à la fois à l'écran et dans un fichier (UTF-8, lisible sur GitHub)."""

    def __init__(self, *flux):
        self.flux = flux

    def write(self, texte):
        for f in self.flux:
            f.write(texte)

    def flush(self):
        for f in self.flux:
            f.flush()


def main():
    controleur_appris.NB_EPISODES = NB_EPISODES_V2
    controleur_appris.ALPHA_MIN = ALPHA_MIN_V2

    tous, resumes = [], []
    for version, chaines in [("v2", charger_chaines(dossier=DOSSIER_V2)), ("v1", charger_chaines())]:
        for cout in COUTS:
            resultats, resume = experience(version, chaines, cout)
            tous.append(resultats)
            resumes.append(resume)

    pd.concat(tous, ignore_index=True).to_csv(os.path.join(DOSSIER_V2, "comparaison_couts.csv"), index=False)

    print("\n" + "=" * 100)
    print("=== Règle apprise selon le coût d'un appel (test : 200 exercices) ===")
    print(pd.DataFrame(resumes).to_string(index=False))
    print(f"\nTableau complet enregistré dans {os.path.join(DOSSIER_V2, 'comparaison_couts.csv')}")


if __name__ == "__main__":
    os.makedirs(DOSSIER_V2, exist_ok=True)
    with open(os.path.join(DOSSIER_V2, "sortie_appris_v2.txt"), "w", encoding="utf-8") as fichier:
        with contextlib.redirect_stdout(Double(sys.stdout, fichier)):
            main()