"""Étape 2 du contrôleur appris : l'environnement de RL.

L'environnement rejoue les chaînes enregistrées par collecte_rl.py, sans appeler le modèle.
Un épisode = un exercice. À chaque pas, le contrôleur choisit une action :
    0 = arrêter    -> l'épisode se termine avec la réponse actuelle
    1 = vérifier   -> on lit le verdict enregistré pour la réponse actuelle
    2 = corriger   -> possible seulement si le vérificateur a signalé une erreur

État observé (3 nombres) :
    longueur : 0 = énoncé court, 1 = énoncé long
    tours    : nombre de corrections déjà faites (0, 1 ou 2)
    verdict  : 0 = réponse actuelle pas encore vérifiée
               1 = réponse vérifiée et acceptée
               2 = réponse vérifiée, erreur signalée

Récompense : +1 si la réponse finale est juste, 0 sinon,
             -0,1 pour chaque vérification ou correction (la réponse initiale est gratuite).

Utilisation :
    python env_rl.py     # contrôle les chaînes et rejoue les stratégies de référence
"""

import glob
import os

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from config import RESULTATS_DIR

# Actions
ARRETER, VERIFIER, CORRIGER = 0, 1, 2
NOMS_ACTIONS = {ARRETER: "arrêter", VERIFIER: "vérifier", CORRIGER: "corriger"}

# Valeurs possibles du verdict dans l'état
NON_VERIFIEE, ACCEPTEE, ERREUR = 0, 1, 2

COUT_APPEL = 0.1        # pénalité pour chaque vérification ou correction
MAX_CORRECTIONS = 2     # la chaîne enregistrée contient au maximum 2 corrections


# ---------------------------------------------------------------------------
# Chargement et séparation des données
# ---------------------------------------------------------------------------

def _en_booleen(colonne):
    """Convertit une colonne True/False/vide du CSV en vrais booléens (vide = False)."""
    return colonne.astype(str).str.strip().str.lower() == "true"


def charger_chaines(dossier=RESULTATS_DIR):
    """Lit tous les fichiers chaines_*.csv et les réunit en un seul tableau."""
    fichiers = sorted(glob.glob(os.path.join(dossier, "chaines_*.csv")))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier chaines_*.csv dans « {dossier} ». Lance d'abord collecte_rl.py.")
    print("Fichiers lus :", ", ".join(os.path.basename(f) for f in fichiers))

    df = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    df = df.drop_duplicates(subset="id").sort_values("id").reset_index(drop=True)

    for etape in (0, 2, 4):
        df[f"juste_{etape}"] = _en_booleen(df[f"juste_{etape}"])
    for etape in (1, 3):
        df[f"verdict_{etape}"] = df[f"verdict_{etape}"].fillna("").astype(str).str.strip().str.upper()
    df["long"] = (df["longueur"].astype(str).str.strip().str.lower() == "long").astype(int)
    return df


def separer_train_test(df, part_test=0.2, graine=42):
    """Sépare les exercices en 80 % / 20 %, avec la même proportion d'énoncés courts et longs.

    La graine fixe garantit la même séparation dans controleur_appris.py et comparaison.py.
    """
    test = df.groupby("long", group_keys=False).sample(frac=part_test, random_state=graine)
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Actions autorisées
# ---------------------------------------------------------------------------

def actions_possibles(etat):
    """Actions autorisées dans un état, d'après ce que la chaîne enregistrée permet de rejouer."""
    _, tours, verdict = (int(x) for x in etat)
    actions = [ARRETER]
    if verdict == NON_VERIFIEE and tours < MAX_CORRECTIONS:
        actions.append(VERIFIER)   # après 2 corrections, aucune vérification n'est enregistrée
    if verdict == ERREUR:
        actions.append(CORRIGER)   # on ne corrige qu'après une erreur signalée
    return actions


# ---------------------------------------------------------------------------
# L'environnement
# ---------------------------------------------------------------------------

class EnvControleur(gym.Env):
    """Rejoue les chaînes enregistrées : chaque action lit la bonne case du tableau."""

    def __init__(self, chaines):
        super().__init__()
        self.chaines = chaines.reset_index(drop=True)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.MultiDiscrete([2, MAX_CORRECTIONS + 1, 3])
        self.ligne = None

    def reset(self, seed=None, options=None):
        """Commence un épisode : un exercice tiré au hasard, ou celui donné par options={"index": i}."""
        super().reset(seed=seed)
        if options is not None and "index" in options:
            index = int(options["index"])
        else:
            index = int(self.np_random.integers(len(self.chaines)))
        self.ligne = self.chaines.iloc[index]
        self.etape = 0                   # étape de la chaîne où se trouve la réponse actuelle (0, 2 ou 4)
        self.verdict = NON_VERIFIEE
        self.nb_appels = 1               # la réponse initiale compte pour un appel
        return self._etat(), self._info()

    def step(self, action):
        action = int(action)
        etat = self._etat()
        if action not in actions_possibles(etat):
            raise ValueError(f"Action « {NOMS_ACTIONS.get(action, action)} » impossible "
                             f"dans l'état {tuple(int(x) for x in etat)}")

        if action == ARRETER:
            juste = bool(self.ligne[f"juste_{self.etape}"])
            return etat, float(juste), True, False, self._info(juste)

        self.nb_appels += 1
        if action == VERIFIER:
            verdict = self.ligne[f"verdict_{self.etape + 1}"]
            self.verdict = ERREUR if verdict == "WRONG" else ACCEPTEE   # illisible = acceptée, comme à la collecte
        else:  # CORRIGER
            self.etape += 2
            self.verdict = NON_VERIFIEE
        return self._etat(), -COUT_APPEL, False, False, self._info()

    def _etat(self):
        return np.array([int(self.ligne["long"]), self.etape // 2, self.verdict], dtype=np.int64)

    def _info(self, juste=None):
        return {"id": int(self.ligne["id"]), "nb_appels": self.nb_appels, "juste": juste}


# ---------------------------------------------------------------------------
# Stratégies de référence (elles serviront aussi dans comparaison.py)
# ---------------------------------------------------------------------------

def politique_sans_verification(etat):
    """Garde toujours la réponse initiale (1 appel)."""
    return ARRETER


def politique_fixe(etat):
    """Résoudre -> vérifier -> corriger seulement si une erreur est signalée -> arrêter."""
    _, tours, verdict = (int(x) for x in etat)
    if tours == 0 and verdict == NON_VERIFIEE:
        return VERIFIER
    if tours == 0 and verdict == ERREUR:
        return CORRIGER
    return ARRETER


def politique_heuristique(etat):
    """Applique la stratégie fixe seulement aux énoncés longs."""
    longueur = int(etat[0])
    return politique_fixe(etat) if longueur == 1 else ARRETER


def politique_chaine_complete(etat):
    """Va jusqu'au bout de la chaîne enregistrée (2 cycles vérifier -> corriger au maximum)."""
    possibles = actions_possibles(etat)
    for action in (CORRIGER, VERIFIER):
        if action in possibles:
            return action
    return ARRETER


def rejouer(env, politique):
    """Applique une stratégie à chaque exercice de l'environnement et renvoie ses mesures."""
    justes, appels, recompenses = [], [], []
    for index in range(len(env.chaines)):
        etat, info = env.reset(options={"index": index})
        total, fini = 0.0, False
        while not fini:
            etat, recompense, fini, _, info = env.step(politique(etat))
            total += recompense
        justes.append(info["juste"])
        appels.append(info["nb_appels"])
        recompenses.append(total)
    return {
        "exactitude (%)": 100 * np.mean(justes),
        "appels moyens": np.mean(appels),
        "récompense moyenne": np.mean(recompenses),
    }


# ---------------------------------------------------------------------------
# Contrôle des données
# ---------------------------------------------------------------------------

def analyse_verificateur(df):
    """Compte les erreurs détectées, les fausses alarmes et l'effet de la première correction."""
    fausse = ~df["juste_0"]
    signalee = df["verdict_1"] == "WRONG"
    correction = df["juste_2"]

    print("\n=== Le vérificateur, sur la réponse initiale ===")
    print(f"Réponses initiales fausses          : {fausse.sum()}")
    print(f"  signalées (erreurs détectées)     : {(fausse & signalee).sum()}")
    print(f"  non signalées (erreurs ratées)    : {(fausse & ~signalee).sum()}")
    print(f"Réponses initiales justes           : {(~fausse).sum()}")
    print(f"  signalées à tort (fausses alarmes): {(~fausse & signalee).sum()}")

    print("\n=== La première correction (exercices signalés) ===")
    print(f"Fausse -> juste (réparée)           : {(fausse & signalee & correction).sum()}")
    print(f"Fausse -> fausse                    : {(fausse & signalee & ~correction).sum()}")
    print(f"Juste  -> fausse (cassée)           : {(~fausse & signalee & ~correction).sum()}")
    print(f"Juste  -> juste                     : {(~fausse & signalee & correction).sum()}")


if __name__ == "__main__":
    chaines = charger_chaines()
    train, test = separer_train_test(chaines)
    print(f"{len(chaines)} exercices : {len(train)} pour l'entraînement, {len(test)} pour le test.")

    analyse_verificateur(chaines)

    env = EnvControleur(chaines)
    strategies = {
        "Sans vérification": politique_sans_verification,
        "Fixe": politique_fixe,
        "Heuristique": politique_heuristique,
        "Chaîne complète": politique_chaine_complete,
    }
    resultats = pd.DataFrame({nom: rejouer(env, p) for nom, p in strategies.items()}).T
    print("\n=== Stratégies rejouées sur tous les exercices ===")
    print(resultats.round(3).to_string())