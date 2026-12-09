"""Version 2 : résolution indépendante, pour la vérification par self-consistency.

Ce fichier ne modifie pas agent.py (version 1). Il réutilise sa consigne « résoudre »
et sa connexion à Cloudflare, mais appelle le modèle avec :
    - une température de 0,7 (un peu de hasard), pour que chaque résolution soit indépendante ;
    - une graine différente à chaque résolution.
À température 0, une nouvelle résolution redonnerait exactement la même réponse,
et le vote ne servirait à rien.

Test rapide (identifiants dans .env) : python agent_v2.py
"""

import time

import requests

from agent import CONSIGNE_RESOUDRE, _texte_de_la_reponse, _url_et_entetes
from config import MAX_TENTATIVES, MAX_TOKENS, PAUSE_ENTRE_APPELS, SEED

TEMPERATURE_V2 = 0.7


def resoudre_a_nouveau(question, numero):
    """Nouvelle résolution de l'exercice : le modèle ne voit aucune réponse précédente.

    numero (1, 2, 3, 4) : rang de la résolution ; il change la graine à chaque fois.
    Mêmes règles d'erreur qu'en version 1 : nouvel essai si l'erreur est passagère,
    arrêt avec un message clair si le token est refusé ou si le quota du jour est épuisé.
    """
    url, entetes = _url_et_entetes()
    corps = {
        "messages": [{"role": "user", "content": CONSIGNE_RESOUDRE.format(question=question)}],
        "temperature": TEMPERATURE_V2,
        "max_tokens": MAX_TOKENS,
        "seed": SEED + numero,
    }
    for tentative in range(1, MAX_TENTATIVES + 1):
        try:
            reponse = requests.post(url, headers=entetes, json=corps, timeout=120)
        except requests.RequestException as erreur:
            statut, detail = None, str(erreur)
        else:
            if reponse.status_code == 200:
                if PAUSE_ENTRE_APPELS:
                    time.sleep(PAUSE_ENTRE_APPELS)
                return _texte_de_la_reponse(reponse.json())
            statut, detail = reponse.status_code, reponse.text[:300]
            if statut in (401, 403):
                raise RuntimeError(f"Accès refusé ({statut}) : vérifie l'Account ID et le token dans .env.\n{detail}")
            if "neuron" in detail.lower() or "daily" in detail.lower():
                raise RuntimeError(f"Quota gratuit du jour épuisé : reprendre demain (00:00 UTC).\n{detail}")
            if statut not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Erreur de l'API ({statut}) : {detail}")
        attente = 2 ** tentative
        print(f"  [tentative {tentative}/{MAX_TENTATIVES}] erreur {statut or 'réseau'}, nouvel essai dans {attente} s")
        time.sleep(attente)
    raise RuntimeError(f"Échec de l'appel au modèle après {MAX_TENTATIVES} tentatives.")


if __name__ == "__main__":
    from extraction import extraire_nombre

    question = "Tom has 3 boxes of 12 pencils and gives away 5. How many pencils does he have left?"
    for numero in (1, 2, 3):
        texte = resoudre_a_nouveau(question, numero)
        print(f"=== Résolution {numero} ===\n{texte}")
        print("-> nombre extrait :", extraire_nombre(texte), "\n")