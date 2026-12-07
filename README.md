<div align="center">

# 🤖 Robot Monte Carlo RL

**Un robot apprend à rejoindre sa batterie grâce au contrôle Monte Carlo off-policy.**

[![Jouer en ligne](https://img.shields.io/badge/▶_Jouer-en_ligne-2ec4b6?style=for-the-badge)](https://benaboud-roqia.github.io/robot-monte-carlo-RL/)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

<img src="assets/apercu.png" alt="Aperçu du jeu Robot Monte Carlo" width="720">

</div>

---

## 📋 Sommaire

- [Le projet](#-le-projet)
- [Fonctionnalités](#-fonctionnalités)
- [Comment jouer](#-comment-jouer)
- [L'environnement](#-lenvironnement)
- [L'algorithme](#-lalgorithme)
- [Exemple de calcul](#-exemple-de-calcul)
- [Résultats](#-résultats)
- [Lancer le projet](#-lancer-le-projet)
- [Structure du dépôt](#-structure-du-dépôt)
- [Pistes d'amélioration](#-pistes-damélioration)

---

## 🎯 Le projet

Ce projet illustre une méthode d'**apprentissage par renforcement** : le **contrôle Monte Carlo off-policy avec échantillonnage d'importance pondéré** (*weighted importance sampling*).

L'idée : un agent apprend une **politique cible** (la meilleure façon d'agir) en observant des épisodes générés par une **autre politique**, appelée **politique de comportement**. Ici, c'est toi qui joues le rôle de cette politique de comportement en déplaçant le robot.

Le projet existe en deux versions :

| Version | Fichier | Usage |
|---|---|---|
| 🎮 Jeu interactif | `index.html` | Voir l'apprentissage en direct, dans le navigateur |
| 🐍 Script Python | `monte_carlo_off_policy.py` | Calculer la table Q épisode par épisode dans le terminal |

Les deux versions utilisent exactement le même algorithme et donnent les mêmes valeurs.

---

## ✨ Fonctionnalités

- 🕹️ **Contrôle du robot** avec les flèches, les touches Z Q S D ou les boutons à l'écran
- 🧠 **Apprentissage automatique** à la fin de chaque trajet
- 📊 **Table Q en direct**, avec la meilleure action mise en évidence
- 🧭 **Flèches de politique** dessinées dans chaque case de la grille
- 📚 **Épisodes du cours** chargeables en un clic
- ▶️ **Mode autonome** : le robot suit la politique qu'il a apprise
- 📜 **Historique** de tous les épisodes appris
- 📱 Compatible ordinateur et mobile, sans aucune installation

---

## 🕹️ Comment jouer

1. Le robot part toujours de la case **S1**.
2. Déplace-le jusqu'à la batterie 🔋 en **S9**.
3. À l'arrivée, ton trajet devient un **épisode** : le robot met à jour sa table Q.
4. Clique sur **« ▶ Le robot joue seul »** pour voir s'il a compris le chemin.
5. S'il tourne en rond, montre-lui d'autres trajets !

| Touche | Action |
|---|---|
| `↑` ou `Z` | Haut (U) |
| `↓` ou `S` | Bas (D) |
| `←` ou `Q` | Gauche (L) |
| `→` ou `D` | Droite (R) |

---

## 🗺️ L'environnement

Une grille 3 × 3 avec des murs :

```
┌──────┬──────┬──────┐
│  S1  │  S2  │ ████ │
├──────┼──────┼──────┤
│ ████ │  S5  │  S6  │
├──────┼──────┼──────┤
│ ████ │  S8  │ S9 🔋│
└──────┴──────┴──────┘
```

| Élément | Valeur |
|---|---|
| État de départ | S1 |
| État terminal | S9 |
| Actions | U (haut), D (bas), L (gauche), R (droite) |
| Récompense par pas | −1 |
| Récompense à l'arrivée en S9 | +10 |
| Mouvement vers un mur | le robot reste sur place (−1) |

**Transitions possibles :**

| État | U | D | L | R |
|---|---|---|---|---|
| S1 | S1 | S1 | S1 | **S2** |
| S2 | S2 | **S5** | **S1** | S2 |
| S5 | **S2** | **S8** | S5 | **S6** |
| S6 | S6 | **S9** | **S5** | S6 |
| S8 | **S5** | S8 | S8 | **S9** |

---

## 🧠 L'algorithme

### Paramètres

| Paramètre | Symbole | Valeur |
|---|---|---|
| Facteur d'actualisation | γ | 0,9 |
| Politique de comportement | b(a\|s) | 0,25 pour chaque action (uniforme) |
| Politique cible | π(s) | gloutonne : argmax<sub>a</sub> Q(s, a) |

### Pseudo-code

```
Pour chaque état s et action a :
    Q(s,a) ← 0
    C(s,a) ← 0
    π(s)   ← U

Pour chaque épisode :
    G ← 0
    W ← 1
    Pour chaque étape (s, a, r), de la dernière à la première :
        G ← r + γ·G
        C(s,a) ← C(s,a) + W
        Q(s,a) ← Q(s,a) + (W / C(s,a)) · (G − Q(s,a))
        π(s)   ← argmax_a Q(s,a)
        Si a ≠ π(s) : arrêter l'épisode
        W ← W / b(a|s)
```

### Les idées clés

- **On remonte l'épisode à l'envers** pour calculer le retour G de chaque étape en une seule passe : G<sub>t</sub> = R<sub>t+1</sub> + γ · G<sub>t+1</sub>.
- **Le poids W** corrige la différence entre la politique de comportement b et la politique cible π. Comme π choisit son action avec une probabilité de 1, le ratio vaut 1 / b(a|s), soit **× 4** ici.
- **C(s, a)** cumule les poids : Q(s, a) devient la **moyenne pondérée** des retours observés.
- **On s'arrête** dès que l'action jouée n'est pas celle que π aurait choisie : à partir de là, π(a|s) = 0, donc tous les poids suivants seraient nuls.
- **En cas d'égalité**, on garde la première action dans l'ordre U, D, L, R.

---

## 🔢 Exemple de calcul

Épisode 3 : `S1 →R S2 →D S5 →D S8 →R S9`

| Étape (à l'envers) | Calcul de G | G | Q mis à jour |
|---|---|---|---|
| (S8, R), r = +10 | 10 + 0,9 × 0 | **10** | Q(S8, R) = 10 |
| (S5, D), r = −1 | −1 + 0,9 × 10 | **8** | Q(S5, D) = 8 |
| (S2, D), r = −1 | −1 + 0,9 × 8 | **6,2** | Q(S2, D) = 6,2 |
| (S1, R), r = −1 | −1 + 0,9 × 6,2 | **4,58** | Q(S1, R) = 4,58 |

---

## 📊 Résultats

Après les 5 épisodes du cours :

| État | U | D | L | R | Action cible |
|---|---|---|---|---|---|
| S1 | 0 | 0 | 0 | **4,58** | R → |
| S2 | 0 | **6,20** | 0 | 0 | D ↓ |
| S5 | 4,58 | **8,00** | 0 | 8,00 | D ↓ |
| S6 | 8,00 | **10,00** | 0 | 0 | D ↓ |
| S8 | 0 | 0 | 8,00 | **10,00** | R → |

**Politique apprise :** `S1 → S2 ↓ S5 ↓ S8 → S9`. Le robot atteint la batterie en **4 pas**, avec un retour total de **+7**, le plus court chemin possible.

> 💡 **Remarque :** avec l'échantillonnage d'importance **pondéré** et un environnement déterministe, la valeur de b ne change pas les valeurs Q finales. Pour un même couple (s, a), les retours G gardés sont toujours identiques, et une moyenne pondérée de valeurs identiques ne dépend pas des poids.

---

## 🚀 Lancer le projet

### Jouer en ligne

👉 **[benaboud-roqia.github.io/robot-monte-carlo-RL](https://benaboud-roqia.github.io/robot-monte-carlo-RL/)**

### Jouer en local

```bash
git clone https://github.com/benaboud-roqia/robot-monte-carlo-RL.git
cd robot-monte-carlo-RL
```

Puis ouvre simplement `index.html` dans ton navigateur.

### Lancer la version Python

```bash
python monte_carlo_off_policy.py
```

Aucune bibliothèque externe n'est nécessaire : Python 3 suffit.

---

## 📁 Structure du dépôt

```
robot-monte-carlo-RL/
├── index.html                   # Le jeu (HTML + CSS + JavaScript)
├── monte_carlo_off_policy.py    # La version Python de l'algorithme
├── assets/
│   └── apercu.png               # Capture d'écran du jeu
└── README.md
```

---

## 🔭 Pistes d'amélioration

- [ ] Ajouter l'échantillonnage d'importance **ordinaire** pour comparer avec la version pondérée
- [ ] Rendre la politique de comportement **ε-gloutonne** et régler ε depuis l'interface
- [ ] Générer des épisodes **aléatoires** automatiquement
- [ ] Ajouter des cases pièges ou des récompenses intermédiaires
- [ ] Permettre de modifier la taille de la grille et la position des murs
- [ ] Tracer l'évolution des valeurs Q au fil des épisodes

---

## 📚 Référence

Sutton, R. S. & Barto, A. G. *Reinforcement Learning: An Introduction* (2ᵉ éd.), chapitre 5 : *Monte Carlo Methods*, section 5.7 : *Off-policy Monte Carlo Control*.

---

<div align="center">

Réalisé par **[benaboud-roqia](https://github.com/benaboud-roqia)** ⭐ N'hésite pas à laisser une étoile si le projet t'a aidé !

</div>
