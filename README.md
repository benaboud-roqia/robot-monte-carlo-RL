# robot-monte-carlo-RL

Projet fait dans le cadre de mon cours d'apprentissage par renforcement.
Le but : appliquer le contrôle **Monte Carlo off-policy** (avec échantillonnage
d'importance pondéré) sur une petite grille, et pouvoir le voir en action
avec un petit jeu.

![apercu](assets/apercu.png)

## Le principe

Un robot part de S1 et doit arriver à S9. Certaines cases sont des murs.

```
S1  S2  ##
##  S5  S6
##  S8  S9
```

- chaque déplacement coûte -1
- arriver en S9 rapporte +10
- si le robot va dans un mur, il ne bouge pas

Le robot apprend à partir d'épisodes déjà joués (ceux du TD, ou ceux qu'on
joue soi-même dans le jeu), puis on regarde quelle politique il en déduit.

Paramètres utilisés : γ = 0.9 et une politique de comportement uniforme
b(a|s) = 0.25.

## Contenu

- `monte_carlo_off_policy.py` : l'algorithme en Python, affiche la table Q
  après chaque épisode
- `index.html` : le jeu. On déplace le robot avec les flèches, il apprend
  à chaque fois qu'il arrive en S9, et on peut ensuite le laisser jouer seul
- `assets/` : capture d'écran

## Lancer

Python (aucune librairie à installer) :

```
python monte_carlo_off_policy.py
```

Le jeu : ouvrir `index.html` dans un navigateur, ou en ligne ici :
https://benaboud-roqia.github.io/robot-monte-carlo-RL/

## Résultat

Après les 5 épisodes du TD :

| État | U | D | L | R | Politique |
|------|------|-------|------|-------|---|
| S1 | 0 | 0 | 0 | 4.58 | R |
| S2 | 0 | 6.20 | 0 | 0 | D |
| S5 | 4.58 | 8.00 | 0 | 8.00 | D |
| S6 | 8.00 | 10.00 | 0 | 0 | D |
| S8 | 0 | 0 | 8.00 | 10.00 | R |

Le robot finit par suivre S1 → S2 → S5 → S8 → S9, c'est le chemin le plus court.

Une chose que j'ai remarquée : changer b (0.25 au lieu d'une politique
ε-greedy) ne change pas les valeurs finales. C'est normal ici, l'environnement
est déterministe donc pour un même couple (s, a) on retrouve toujours le même
retour, et la moyenne pondérée reste la même.

## Référence

Sutton & Barto, *Reinforcement Learning: An Introduction*, chapitre 5.
