"""Version 2 — collecte des chaînes avec une vérification par self-consistency.

Différence avec la version 1 : on ne demande plus au modèle de JUGER une solution.
On le fait seulement RÉSOUDRE plusieurs fois, et c'est le programme qui compare les nombres.

    étape 0 : résoudre   -> réponse initiale, REPRISE de la version 1 (aucun nouvel appel)
    étape 1 : vérifier   -> nouvelle résolution indépendante (agent_v2.py, température 0,7) ;
                            même nombre que la réponse actuelle -> CORRECT, sinon -> WRONG
    étape 2 : corriger   -> nouvelle résolution indépendante, puis vote à la majorité
                            entre toutes les réponses obtenues pour cet exercice
    étape 3 : vérifier   -> comme l'étape 1, sur la réponse retenue
    étape 4 : corriger   -> comme l'étape 2

Chaque vérification ou correction coûte 1 appel, comme en version 1 : la comparaison
v1 / v2 se fait donc à coût égal. Les colonnes sont les mêmes qu'en version 1, ce qui
permet de réutiliser env_rl.py et controleur_appris.py sans les modifier.

Utilisation :
    python collecte_rl_v2.py 0 5          # petit test
    python collecte_rl_v2.py 0 500        # -> resultats/v2/chaines_0_500.csv
    python collecte_rl_v2.py 500 1000     # -> resultats/v2/chaines_500_1000.csv

Les chaînes v1 (resultats/chaines_*.csv) doivent être présentes : on y reprend la réponse initiale.
Si le quota du jour est épuisé, relancer la même commande reprend là où le script s'était arrêté.
"""

import glob
import os
import sys
from collections import Counter

import pandas as pd

from agent_v2 import resoudre_a_nouveau
from config import RESULTATS_DIR
from donnees import charger_exercices
from extraction import est_juste, extraire_nombre

DOSSIER_V2 = os.path.join(RESULTATS_DIR, "v2")
NB_CYCLES = 2                   # au maximum 2 cycles « vérifier -> corriger », comme en version 1

COLONNES = [
    "id", "longueur", "corrige",
    "texte_0", "reponse_0", "juste_0",        # résoudre (repris de la v1)
    "texte_1", "verdict_1",                   # vérifier  = 2e résolution + comparaison
    "texte_2", "reponse_2", "juste_2",        # corriger  = 3e résolution + vote
    "texte_3", "verdict_3",                   # vérifier  = 4e résolution + comparaison
    "texte_4", "reponse_4", "juste_4",        # corriger  = 5e résolution + vote
    "reponses_obtenues",                      # toutes les réponses de l'exercice, ex. « 40 | 22 | 22 »
    "nb_appels",                              # appels de la chaîne, réponse initiale comprise
]


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------

def memes_nombres(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def vote(reponses, actuelle):
    """Renvoie la réponse majoritaire parmi les réponses lisibles.

    En cas d'égalité, on garde la réponse actuelle si elle fait partie des premières ;
    sinon, la plus récente. Une réponse ne change donc que s'il existe une vraie majorité.
    """
    lisibles = [str(float(r)) for r in reponses if r is not None]
    if not lisibles:
        return actuelle
    comptes = Counter(lisibles)
    maximum = max(comptes.values())
    gagnantes = [r for r in lisibles if comptes[r] == maximum]
    if actuelle is not None and str(float(actuelle)) in gagnantes:
        return actuelle
    gagnante = gagnantes[-1]                         # la plus récente parmi les ex aequo
    for r in reversed(reponses):                     # on renvoie le nombre sous sa forme d'origine
        if r is not None and str(float(r)) == gagnante:
            return r
    return actuelle


def verdict_par_comparaison(actuelle, nouvelle):
    """CORRECT si les deux résolutions donnent le même nombre, WRONG sinon.

    - réponse actuelle illisible           -> WRONG (il faut une réponse lisible)
    - nouvelle résolution illisible        -> CORRECT (aucune preuve d'erreur)
    """
    if actuelle is None:
        return "WRONG"
    if nouvelle is None:
        return "CORRECT"
    return "CORRECT" if memes_nombres(actuelle, nouvelle) else "WRONG"


# ---------------------------------------------------------------------------
# Une chaîne
# ---------------------------------------------------------------------------

def enregistrer_chaine(question, corrige, texte_0, reponse_0):
    """Construit la chaîne v2 d'un exercice à partir de sa réponse initiale (v1)."""
    ligne = {"texte_0": texte_0, "reponse_0": reponse_0, "juste_0": est_juste(reponse_0, corrige)}
    actuelle = reponse_0
    reponses = [reponse_0]
    numero = 0                     # nombre de nouvelles résolutions

    for cycle in range(NB_CYCLES):
        e_verif, e_corr = 1 + 2 * cycle, 2 + 2 * cycle

        numero += 1                                           # vérifier
        texte = resoudre_a_nouveau(question, numero)
        nouvelle = extraire_nombre(texte)
        reponses.append(nouvelle)
        verdict = verdict_par_comparaison(actuelle, nouvelle)
        ligne[f"texte_{e_verif}"] = texte
        ligne[f"verdict_{e_verif}"] = verdict
        if verdict != "WRONG":
            break

        numero += 1                                           # corriger
        texte = resoudre_a_nouveau(question, numero)
        reponses.append(extraire_nombre(texte))
        actuelle = vote(reponses, actuelle)
        ligne[f"texte_{e_corr}"] = texte
        ligne[f"reponse_{e_corr}"] = actuelle
        ligne[f"juste_{e_corr}"] = est_juste(actuelle, corrige)

    ligne["reponses_obtenues"] = " | ".join("?" if r is None else str(r) for r in reponses)
    ligne["nb_appels"] = 1 + numero
    return ligne


# ---------------------------------------------------------------------------
# Lecture des réponses initiales (v1) et boucle principale
# ---------------------------------------------------------------------------

def charger_reponses_initiales():
    """Lit les chaînes de la version 1 pour reprendre la réponse initiale de chaque exercice."""
    fichiers = sorted(glob.glob(os.path.join(RESULTATS_DIR, "chaines_*.csv")))
    if not fichiers:
        raise FileNotFoundError("Aucun fichier resultats/chaines_*.csv (version 1) : fais d'abord « git pull ».")
    df = pd.concat([pd.read_csv(f, dtype={"corrige": str, "reponse_0": str}) for f in fichiers], ignore_index=True)
    return df.drop_duplicates(subset="id").set_index("id")


def chemin_fichier(debut, fin):
    return os.path.join(DOSSIER_V2, f"chaines_{debut}_{fin}.csv")


def ids_deja_faits(chemin):
    if not os.path.exists(chemin):
        return set()
    return set(pd.read_csv(chemin, usecols=["id"])["id"])


def enregistrer_ligne(ligne, chemin):
    os.makedirs(DOSSIER_V2, exist_ok=True)
    nouveau = not os.path.exists(chemin)
    pd.DataFrame([ligne], columns=COLONNES).to_csv(chemin, mode="a", header=nouveau, index=False)


def resume(chemin):
    """Bilan du fichier v2, pour vérifier qu'il est cohérent."""
    if not os.path.exists(chemin):
        return
    df = pd.read_csv(chemin)
    vrai = lambda col: df[col].astype(str).str.lower() == "true"
    juste_0, signale = vrai("juste_0"), df["verdict_1"] == "WRONG"
    corrige_present = df["juste_2"].notna()
    juste_2 = vrai("juste_2")
    print(f"\n=== Bilan de {chemin} ===")
    print(f"Exercices enregistrés                   : {len(df)}")
    print(f"Réponses initiales justes               : {100 * juste_0.mean():.1f} %")
    print(f"Erreurs signalées / réponses fausses    : {(signale & ~juste_0).sum()} / {(~juste_0).sum()}")
    print(f"Fausses alertes / réponses justes       : {(signale & juste_0).sum()} / {juste_0.sum()}")
    print(f"1re correction : réparées               : {(corrige_present & ~juste_0 & juste_2).sum()}")
    print(f"1re correction : cassées                : {(corrige_present & juste_0 & ~juste_2).sum()}")
    print(f"Appels par chaîne (moyenne)             : {df['nb_appels'].mean():.2f}")


def lancer(debut, fin):
    initiales = charger_reponses_initiales()
    chemin = chemin_fichier(debut, fin)
    ids = [i for i in range(debut, fin) if i in initiales.index]
    if len(ids) < fin - debut:
        print(f"Attention : {fin - debut - len(ids)} exercices n'ont pas de chaîne v1 et seront ignorés.")
    faits = ids_deja_faits(chemin)
    a_faire = [i for i in ids if i not in faits]
    print(f"Exercices {debut} à {fin - 1} : {len(ids)} disponibles, "
          f"{len(ids) - len(a_faire)} déjà faits, {len(a_faire)} à faire.\n")

    questions = charger_exercices().set_index("id")["question"]

    for numero, i in enumerate(a_faire, start=1):
        v1 = initiales.loc[i]
        reponse_0 = None if pd.isna(v1["reponse_0"]) else extraire_nombre(f"Final answer: {v1['reponse_0']}")
        try:
            etapes = enregistrer_chaine(questions[i], v1["corrige"], v1["texte_0"], reponse_0)
        except RuntimeError as erreur:
            print(f"\nArrêt : {erreur}")
            print("Relance la même commande plus tard : les exercices déjà faits sont gardés.")
            break
        enregistrer_ligne({"id": i, "longueur": v1["longueur"], "corrige": v1["corrige"], **etapes}, chemin)
        print(f"[{numero}/{len(a_faire)}] id={i:<4} {v1['longueur']:<5} "
              f"initiale={'juste' if etapes['juste_0'] else 'faux '} "
              f"verdict={etapes.get('verdict_1', '?'):<7} réponses={etapes['reponses_obtenues']}")

    resume(chemin)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Utilisation : python collecte_rl_v2.py <début> <fin>   (exemple : python collecte_rl_v2.py 0 500)")
        sys.exit(1)
    lancer(int(sys.argv[1]), int(sys.argv[2]))