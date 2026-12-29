"""Contrôleur appris avec une politique de départ : l'heuristique (remarque de l'encadrant).

Au lieu de partir de zéro, l'agent part de la politique heuristique (« vérifier seulement les
énoncés longs »), puis l'améliore avec les expériences, c'est-à-dire les chaînes enregistrées
des 800 exercices d'entraînement :

    1. Évaluation de l'heuristique : pour chaque état et chaque action autorisée, on calcule les
       points obtenus en moyenne si l'on fait cette action puis si l'on suit l'heuristique
       jusqu'à la fin. Cela donne la table Q de départ.
    2. Amélioration : le Q-learning continue à partir de cette table (même mise à jour, même
       récompense que controleur_appris.py), avec peu d'exploration, puisque l'agent ne part
       pas de rien.

Pendant l'entraînement, on note régulièrement la récompense moyenne de la politique actuelle
sur les 800 exercices d'entraînement : c'est la courbe d'amélioration.

Ce fichier ne modifie aucun fichier existant : il réutilise env_rl.py et controleur_appris.py.

Utilisation :
    python controleur_appris_depart.py v1
    python controleur_appris_depart.py v2
Résultats : resultats/depart_v1/ ou resultats/v2/depart_v2/ (courbe, règles, tableau de test)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTATS_DIR
from controleur_appris import ALPHA_MIN, EPSILON_FIN, GAMMA, GRAINE, meilleure_action, nouvelle_table
from env_rl import (ARRETER, ERREUR, NOMS_ACTIONS, NON_VERIFIEE, EnvControleur, actions_possibles,
                    charger_chaines, politique_fixe, politique_heuristique, politique_sans_verification,
                    rejouer, separer_train_test)

REGLAGES = {               # mêmes nombres d'épisodes que controleur_appris.py et controleur_appris_v2.py
    "v1": {"dossier": RESULTATS_DIR, "episodes": 30_000, "alpha_min": ALPHA_MIN},
    "v2": {"dossier": os.path.join(RESULTATS_DIR, "v2"), "episodes": 100_000, "alpha_min": 0.0},
}
EPSILON_DEPART = 0.2       # avec une politique de départ, l'agent explore peu dès le début
NB_POINTS = 60             # nombre de points de la courbe d'amélioration

# Les situations où l'agent a un vrai choix (pour afficher la règle)
SITUATIONS = [
    (0, NON_VERIFIEE, "réponse initiale"),
    (0, ERREUR, "après un 1er WRONG"),
    (1, NON_VERIFIEE, "réponse corrigée"),
    (1, ERREUR, "après un 2e WRONG"),
]


# ---------------------------------------------------------------------------
# 1. Évaluation de l'heuristique
# ---------------------------------------------------------------------------

def suivre(env, politique):
    """Suit la politique depuis l'état actuel de env jusqu'à la fin ; renvoie les points obtenus."""
    etat, total, fini = env._etat(), 0.0, False
    while not fini:
        etat, recompense, fini, _, _ = env.step(politique(etat))
        total += recompense
    return total


def evaluer_politique(chaines, politique):
    """Table Q de la politique : points moyens obtenus en faisant l'action a dans l'état s,
    puis en suivant la politique. Calculée sur tous les exercices où l'état s est atteignable.
    Renvoie aussi le nombre d'essais utilisés pour chaque case."""
    env = EnvControleur(chaines)
    somme, compte = nouvelle_table(), nouvelle_table()

    def explorer(index, actions_faites):
        env.reset(options={"index": index})
        for a in actions_faites:                       # revenir dans l'état à évaluer
            env.step(a)
        etat = env._etat()
        for a in actions_possibles(etat):
            env.reset(options={"index": index})
            for b in actions_faites:
                env.step(b)
            _, recompense, fini, _, _ = env.step(a)
            total = recompense + (0.0 if fini else suivre(env, politique))
            case = tuple(int(x) for x in etat) + (a,)
            somme[case] += total
            compte[case] += 1
            if a != ARRETER:                           # continuer vers les états suivants
                explorer(index, actions_faites + [a])

    for index in range(len(env.chaines)):
        explorer(index, [])
    Q = np.divide(somme, compte, out=np.zeros_like(somme), where=compte > 0)
    return Q, compte


# ---------------------------------------------------------------------------
# 2. Amélioration par Q-learning, en notant la courbe
# ---------------------------------------------------------------------------

def politique_de(Q):
    return lambda etat: meilleure_action(Q, etat)


def regle(politique):
    """La règle sous forme de texte : l'action choisie dans chaque situation."""
    return {(longueur, tours, verdict): NOMS_ACTIONS[politique(np.array([longueur, tours, verdict]))]
            for longueur in (0, 1) for tours, verdict, _ in SITUATIONS}


def ameliorer(env, env_eval, Q_depart, visites_depart, nb_episodes, alpha_min, rng):
    """Q-learning à partir de la table de l'heuristique.
    Renvoie la table finale, la courbe (épisode, récompense) et les changements de règle."""
    Q = Q_depart.copy()
    visites = visites_depart.copy()
    # points de la courbe répartis sur une échelle logarithmique : beaucoup au début, où tout change
    points = set(np.unique(np.geomspace(1, nb_episodes, NB_POINTS).round().astype(int)).tolist())
    courbe = [(0, rejouer(env_eval, politique_heuristique)["récompense moyenne"])]   # épisode 0 = l'heuristique
    regle_actuelle, changements = regle(politique_heuristique), []

    for episode in range(1, nb_episodes + 1):
        epsilon = max(EPSILON_FIN, EPSILON_DEPART - (EPSILON_DEPART - EPSILON_FIN) * episode / (0.8 * nb_episodes))
        etat, _ = env.reset(seed=int(rng.integers(1_000_000_000)))
        fini = False
        while not fini:
            possibles = actions_possibles(etat)
            action = int(rng.choice(possibles)) if rng.random() < epsilon else meilleure_action(Q, etat)
            nouvel_etat, recompense, fini, _, _ = env.step(action)
            futur = 0.0 if fini else max(Q[tuple(nouvel_etat)][a] for a in actions_possibles(nouvel_etat))
            case = tuple(etat) + (action,)
            visites[case] += 1
            alpha = max(alpha_min, 1.0 / visites[case])
            Q[case] += alpha * (recompense + GAMMA * futur - Q[case])
            etat = nouvel_etat

        if episode in points:
            courbe.append((episode, rejouer(env_eval, politique_de(Q))["récompense moyenne"]))
            nouvelle = regle(politique_de(Q))
            for situation, action in nouvelle.items():
                if regle_actuelle[situation] != action:
                    changements.append((episode, situation, regle_actuelle[situation], action))
            regle_actuelle = nouvelle
    return Q, courbe, changements


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def nom_situation(situation):
    longueur, tours, verdict = situation
    texte = next(t for to, v, t in SITUATIONS if to == tours and v == verdict)
    return f"{'court' if longueur == 0 else 'long'}, {texte}"


def dessiner_courbe(courbe, version, chemin):
    """Courbe d'amélioration : récompense moyenne de la politique actuelle au fil des épisodes."""
    x, y = zip(*courbe)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, "-", color="#1C2E5A", lw=2)
    ax.plot(x[0], y[0], "s", color="#1C2E5A", ms=7)
    ax.annotate("heuristique (départ)", (x[0], y[0]), textcoords="offset points", xytext=(8, -4), fontsize=9)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Épisodes d'entraînement (échelle logarithmique)")
    ax.set_ylabel("Récompense moyenne\n(800 exercices d'entraînement)")
    ax.set_title(f"Amélioration de l'heuristique, version {version[1]}")
    ax.margins(x=0.02, y=0.15)
    fig.savefig(chemin, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    if version not in REGLAGES:
        sys.exit("Utilisation : python controleur_appris_depart.py v1   (ou v2)")
    reglage = REGLAGES[version]
    dossier = os.path.join(reglage["dossier"], f"depart_{version}")
    os.makedirs(dossier, exist_ok=True)

    train, test = separer_train_test(charger_chaines(reglage["dossier"]))
    env_train, env_eval, env_test = EnvControleur(train), EnvControleur(train), EnvControleur(test)
    print(f"Version {version} : {len(train)} exercices d'entraînement, {len(test)} de test, "
          f"{reglage['episodes']} épisodes")

    # 1. Évaluation de l'heuristique -> table Q de départ.
    #    Les essais de l'évaluation comptent comme déjà faits : les nouvelles expériences corrigent
    #    la table petit à petit, sans l'effacer dès le premier essai (avec alpha = 1/n).
    Q0, compte = evaluer_politique(train, politique_heuristique)

    # 2. Amélioration par Q-learning
    rng = np.random.default_rng(GRAINE)
    Q, courbe, changements = ameliorer(env_train, env_eval, Q0, compte, reglage["episodes"],
                                       reglage["alpha_min"], rng)
    np.save(os.path.join(dossier, "q_table_depart_heuristique.npy"), Q)

    # premier épisode où la récompense atteint sa valeur finale (et ne redescend plus)
    fin = courbe[-1][1]
    atteint = next(e for i, (e, _) in enumerate(courbe) if all(r >= fin - 1e-9 for _, r in courbe[i:]))
    print(f"\nRécompense au départ (heuristique) : {courbe[0][1]:.3f}   à la fin : {fin:.3f}   "
          f"(entraînement)   valeur finale atteinte à l'épisode {atteint}")
    print("Changements de la règle :")
    for e, situation, avant, apres in changements:
        print(f"  épisode {e:>6} : {nom_situation(situation)} : {avant} -> {apres}")

    depart, finale = regle(politique_heuristique), regle(politique_de(Q))
    regles = pd.DataFrame([{"situation": nom_situation(s), "heuristique (départ)": depart[s],
                            "règle finale": finale[s]} for s in depart])
    print("\n=== Règle : au départ et à la fin ===")
    print(regles.to_string(index=False))

    # 3. Test sur les 200 exercices jamais vus
    strategies = {"Sans vérification": politique_sans_verification, "Fixe": politique_fixe,
                  "Heuristique": politique_heuristique, "Appris (départ heuristique)": politique_de(Q)}
    resultats = pd.DataFrame({nom: rejouer(env_test, p) for nom, p in strategies.items()}).T
    print(f"\n=== Test sur les {len(test)} exercices jamais vus ===")
    print(resultats.round(3).to_string())

    regles.to_csv(os.path.join(dossier, "regles_depart_heuristique.csv"), index=False)
    resultats.round(3).to_csv(os.path.join(dossier, "test_depart_heuristique.csv"))
    pd.DataFrame(courbe, columns=["épisode", "récompense moyenne"]).to_csv(
        os.path.join(dossier, "courbe_depart_heuristique.csv"), index=False)
    dessiner_courbe(courbe, version, os.path.join(dossier, f"courbe_amelioration_{version}.png"))
    print(f"\nRésultats enregistrés dans {dossier}")
