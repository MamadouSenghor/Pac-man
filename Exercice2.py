
""" 
Mamadou Senghor
senm1912

"""
# Exercice 2

import numpy as np
import random

# ====================================================== #
# 1. Définition des paramètres du modél de transition    #
# ====================================================== #

#DIRECTIONS = {'↑': (-1, 0), '↓': (1, 0), '←': (0, -1), '→': (0, 1)}

TRANSITION_PROBS = {
    (0,0): {
        '→': {0.8: 1, 0.1: 0, 0.1: 4},
        '↓': {0.8: 4, 0.1: 0, 0.1: 1},
        '←': {0.9: 0, 0.1: 4},  
        '↑': {0.9: 0, 0.1: 1}   
    },
    (0,1): {
        '←': {0.8: 0, 0.2: 1},
        '→': {0.8: 2, 0.2: 1},
        '↓': {0.8: 1, 0.1: 0, 0.1: 2 },
        '↑': {0.8: 1, 0.1: 0, 0.1: 2 }
    },
    (0,2): {
        '←': {0.8: 1, 0.1: 2, 0.1: 6},
        '→': {0.8: 3, 0.1: 2, 0.1:6},
        '↓': {0.8: 6, 0.1: 3, 0.1: 1 },
        '↑': {0.8: 2, 0.1: 3, 0.1: 1 }
    },
    
    (1,0): {
        '←': {0.8: 4, 0.1: 0, 0.1:8},  
        '→': {0.8: 4, 0.1: 0, 0.1:8},
        '↓': {0.8: 8, 0.2: 4},
        '↑': {0.8: 0, 0.2: 4}
    },
    
    (1,2): {
        '←': {0.8: 6, 0.1: 2, 0.1: 10},
        '→': {0.8: 7, 0.1: 2, 0.1: 10},
        '↓': {0.8: 10, 0.1: 6, 0.1: 7},
        '↑': {0.8: 2, 0.1: 6, 0.1: 7}
    },
    
    (2,0): {
        '←': {0.9: 8, 0.1: 4},  
        '→': {0.8: 9, 0.1: 8, 0.1: 4},
        '↓': {0.9: 8, 0.1: 9},  
        '↑': {0.8: 4, 0.1: 8, 0.1: 9}
    },
    (2,1): {
        '←': {0.8: 8, 0.2: 9},
        '→': {0.8: 10, 0.2: 9},
        '↓': {0.8: 9, 0.1: 8, 0.1: 10},  
        '↑': {0.8: 9, 0.1: 8, 0.1: 10}
    },
    (2,2): {
        '←': {0.8: 9, 0.1: 10, 0.1: 6},
        '→': {0.8: 11, 0.1: 10, 0.1: 6},
        '↓': {0.8: 10, 0.1: 9, 0.1: 11},  
        '↑': {0.8: 6, 0.1: 9, 0.1: 11}
    },
    (2,3): {
        '←': {0.8: 10, 0.1: 11, 0.1: 7},
        '→': {0.9: 11, 0.1: 7},  
        '↓': {0.9: 11, 0.1: 10},  
        '↑': {0.8: 7, 0.1: 11, 0.1: 10}
    }
}

# ============================== #
# 1️ Lecture du fichier d'entrée  #
# ============================== #
def lire_parametres(fichier):
    with open(fichier, "r", encoding="utf-8") as f:
        lignes = [ligne.strip() for ligne in f.readlines()]
    grille = np.array([list(map(int, ligne.split())) for ligne in lignes[:-3]])
    gamma = float(lignes[-3])  
    alpha = float(lignes[-2])  
    essaie = int(lignes[-1])
    return grille, gamma, alpha, essaie

# ============================ #
# 2️ Définition des récompenses #
# ============================ #
def get_recompense(etat, grille):
    y, x = etat
    if grille[y][x] == 1: return 1  
    elif grille[y][x] == 2: return -1  
    return -0.04  

# ==================================== #
# 3️ Définition des Transitions         #
# ==================================== #
def transition(etat, action):
    """Retourne un nouvel état basé sur les probabilités de transition"""

    if etat not in TRANSITION_PROBS or action not in TRANSITION_PROBS[etat]:
        return etat  # Si l'état ou l'action ne sont pas définis, rester sur place

    transitions = TRANSITION_PROBS[etat][action]
    etat_suivant = random.choices(list(transitions.values()), weights=transitions.keys())[0]

    # Convertir en coordonnées valides
    y, x = index_to_coords(etat_suivant)
    y, x = int(round(y)), int(round(x))  # Éviter les décimaux

    # Vérifier les limites de la grille
    y = max(0, min(y, 2))  
    x = max(0, min(x, 3))  

    return (y, x)

def index_to_coords(index):
    """Convertit un index d'état en coordonnées (y, x)."""
    taille_grille = 4 
    return (index // taille_grille, index % taille_grille)



# ============================ #
# 5. Génération du plan optimal
# ============================ #
def generer_plan_optimal(Q, grille):
    hauteur, largeur = grille.shape
    plan = np.full((hauteur, largeur), ' ', dtype=str)
    for y in range(hauteur):
        for x in range(largeur):
            if grille[y, x] == 1:
                plan[y, x] = 'G'  # But
            elif grille[y, x] == 2:
                plan[y, x] = 'X'  # Fantôme
            elif grille[y, x] == 3:
                plan[y, x] = '#'  # Mur
            else:
                meilleure_action = max(Q[(y, x)], key=Q[(y, x)].get)
                plan[y, x] = meilleure_action
    return plan

# ========================== #
# 6️ Algorithme de Q-Learning #
#=========================== #
def q_learning(fichier_entree, fichier_sortie):
    grille, gamma, alpha, essaie = lire_parametres(fichier_entree)
    etats = [(y, x) for y in range(len(grille)) for x in range(len(grille[0]))]
    actions = ['←', '→', '↑', '↓']  
    Q = {etat: {a: 0.0 for a in actions} for etat in etats}
    N_sa = {etat: {a: 0 for a in actions} for etat in etats}
   
    epsilon = 0.1  # Probabilité d'exploration
    
    with open(fichier_sortie, 'w', encoding="utf-8") as log_file:
        log_file.write(f"\n==== Valeurs initiale ===\n")
        log_file.write(f"\nValeur de gamma : {gamma} \n")
        log_file.write(f"\nValeur de alpha : {alpha} \n")
        affiche_q_table(log_file, Q)
        for episode in range(essaie):
            s = (2,0)
            r = get_recompense(s, grille)
            
            log_file.write("===============================================================\n")  
            log_file.write(f"Essai {episode + 1}: état initial {s} avec récompense {r}\n\n")

            while grille[s[0]][s[1]] not in [1, 2]:  
                # choisir une action 
                # if random.uniform(0, 1) < epsilon:
                #     a = random.choice(actions)  
                # else:
                a = max(Q[s], key=Q[s].get)  
                
                # Déterminer le nouveau état
                s_prime = transition(s, a)  
                r = get_recompense(s_prime, grille)
                
                # Mise à jour de la table Q
                a_prime = max(Q[s_prime], key=Q[s_prime].get)
                Q[s][a] += alpha * (r + gamma * Q[s_prime][a_prime] - Q[s][a])
                N_sa[s][a] += 1

                log_file.write(f"État: {s} | Action: {a} | Récompense: {r} | Q({s}, {a}) = {Q[s][a]:<.3f} | fréquence {N_sa[s][a]}\n")
                log_file.write(f"Q({s},{a}) += {alpha} * ({r} + {gamma} * ({Q[s_prime][a_prime]:<.3f}) - ({Q[s][a]:<.3f}))\n\n")
                
                # Passage à l'état suivant
                s = s_prime
            affiche_q_table(log_file, Q)

            log_file.write(f"\nFin de l'essai {episode + 1}\n\n")

        # Génération et écriture du plan optimal
        plan_optimal = generer_plan_optimal(Q, grille)
        log_file.write("\n=== Plan Optimal ===\n")
        for ligne in plan_optimal:
            log_file.write(" ".join(ligne) + "\n")


# ================================= #            
# 7. Enregitrement de table q_value #
# ================================= #
def affiche_q_table(f,dictionnaire):
    
    f.write(f"{'État':<10} {'←':<10} {'→':<10} {'↑':<10} {'↓':<10}\n")
    f.write("=" * 50 + "\n")
        
    for etat, actions in dictionnaire.items():
        f.write(f"{str(etat):<10} {actions['←']:<10.2f} {actions['→']:<10.2f} {actions['↑']:<10.2f} {actions['↓']:<10.2f}\n")

q_learning("Q-learning.txt", "log-file_QL.txt")

