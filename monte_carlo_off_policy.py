# Contrôle Monte Carlo off-policy avec échantillonnage d'importance pondéré
# Petite grille : S1 S2 / S5 S6 / S8 S9  (S9 = case d'arrivée)

etats = ["S1", "S2", "S5", "S6", "S8", "S9"]
terminal = "S9"
actions = ["U", "D", "L", "R"]   # haut, bas, gauche, droite

gamma = 0.9     # facteur d'actualisation


# Déplacements possibles dans la grille.
# Si un mouvement n'est pas dans le tableau, on reste sur place (mur).
deplacements = {
    "U": {"S5": "S2", "S8": "S5"},
    "D": {"S2": "S5", "S5": "S8", "S6": "S9"},
    "L": {"S2": "S1", "S6": "S5"},
    "R": {"S1": "S2", "S5": "S6", "S8": "S9"},
}

def bouger(etat, action):
    return deplacements[action].get(etat, etat)


# Les épisodes observés : ((action, état), récompense)
# -1 pour chaque pas, +10 quand on arrive en S9
episodes = [
    [(("R", "S1"), -1), (("D", "S2"), -1), (("U", "S5"), -1),
     (("D", "S2"), -1), (("D", "S5"), -1), (("R", "S8"), 10)],

    [(("R", "S1"), -1), (("D", "S2"), -1), (("R", "S5"), -1),
     (("U", "S6"), -1), (("D", "S6"), 10)],

    [(("R", "S1"), -1), (("D", "S2"), -1),
     (("D", "S5"), -1), (("R", "S8"), 10)],

    [(("R", "S1"), -1), (("L", "S2"), -1), (("R", "S1"), -1),
     (("D", "S2"), -1), (("R", "S5"), -1), (("D", "S6"), 10)],

    [(("R", "S1"), -1), (("D", "S2"), -1), (("D", "S5"), -1),
     (("L", "S8"), -1), (("R", "S8"), 10)],
]


# Politique de comportement uniforme : chaque action a la même chance
proba_b = 0.25

Q = {}      # valeurs des couples (état, action)
C = {}      # cumul des poids
b = {}      # politique de comportement (aléatoire uniforme)
cible = {}  # politique cible (gloutonne)

for s in etats:
    if s == terminal:
        continue
    Q[s] = {a: 0.0 for a in actions}
    C[s] = {a: 0.0 for a in actions}
    b[s] = {a: proba_b for a in actions}
    cible[s] = "U"   # au départ rien n'est appris, on met U par défaut


def mise_a_jour(episode):
    G = 0.0   # retour
    W = 1.0   # poids d'importance

    # on parcourt l'épisode à l'envers
    for (a, s), r in reversed(episode):
        G = r + gamma * G

        C[s][a] += W
        Q[s][a] += W / C[s][a] * (G - Q[s][a])

        # on cherche l'action avec la plus grande valeur Q
        # en cas d'égalité on garde la première (ordre U, D, L, R)
        meilleure = actions[0]
        for act in actions:
            if Q[s][act] > Q[s][meilleure]:
                meilleure = act
        cible[s] = meilleure

        # si la politique cible n'aurait pas fait ce choix,
        # le reste de l'épisode ne compte plus
        if a != cible[s]:
            break

        # pi(a|s) = 1 et b(a|s) = 0.25, donc W est multiplié par 4
        W /= b[s][a]


def afficher(num):
    print(f"\nÉpisode {num}")
    print("État |    U    |    D    |    L    |    R    | Action cible")
    for s in Q:
        ligne = " | ".join(f"{Q[s][a]:7.3f}" for a in actions)
        print(f"{s:4} | {ligne} | {cible[s]}")


for i, ep in enumerate(episodes, 1):
    mise_a_jour(ep)
    afficher(i)

print("\nS9 est l'état terminal.")
