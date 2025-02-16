                                                                                                                                                                                                                                                                                                                                                                       
""" 
Mamadou Senghor
senm1912

"""

import numpy as np

# =============================== #
# 1. Lecture du fichier d'entrée  #
# =============================== #
def lire_fichier_entree(nom_fichier):
    with open(nom_fichier, "r", encoding="utf-8") as f:
        lignes = [ligne.strip() for ligne in f.readlines()]

    grille = np.array([list(map(int, ligne.split())) for ligne in lignes[:-2]])
    gamma = float(lignes[-2])  
    seuil = float(lignes[-1]) 
    return grille, gamma, seuil

# ====================================================== #
# 2. Définition des paramètres du modél de transition    #
# ====================================================== #

# Probabilités de transition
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



# =============================== #
# 3. Initialisation des variables #
# =============================== #
def initialiser_utilite(grille):
    ligne, colonne = grille.shape
    utilite = np.zeros((ligne, colonne))
    
    # Définition des récompenses
    recompenses = np.full((ligne, colonne), -0.04)  
    recompenses[grille == 1] = 1    
    recompenses[grille == 2] = -1  
    recompenses[grille == 3] = 0  
    
    return utilite, recompenses


# =============================== #
# 4. Calcul de la valeur Q(s, a)  #
# =============================== #
def calculer_q_fonction(position, action, utilite, recompenses, grille, gamma, fichier_sortie=None):
    y, x = position
    actions = ['←', '→', '↑', '↓']
    if action not in actions:
        return -np.inf
    
    Q_fonction = 0
    if (y, x) in TRANSITION_PROBS and action in TRANSITION_PROBS[(y, x)]:
        transition_probs = TRANSITION_PROBS[(y, x)][action]        
        calcul_details = []
        for prob, new_pos in transition_probs.items():
            ny, nx = divmod(new_pos, len(grille[0]))  # divmod permet de convertir un index en coordonnées 2D
            q_value = prob * (recompenses[ny, nx] + gamma * utilite[ny, nx])
            Q_fonction += q_value
            calcul_details.append(f"{prob} * ({recompenses[ny, nx]} + {gamma} * {utilite[ny, nx]:<.3f}) = {q_value:<.3f}")
        
        if fichier_sortie:
            fichier_sortie.write(f"Calcul U pour {position} avec action {action} :\n")
            fichier_sortie.write("\n".join(calcul_details) + "\n\n")
    
    return Q_fonction  


# =============================== #
# 6. Algorithme de Value Iteration #
# =============================== #
def value_iteration(grille, gamma, seuil, log_file="log-file_VI.txt"):
    ligne, colonne = grille.shape
    utilite, recompenses = initialiser_utilite(grille)
    utilite_prime = np.copy(utilite)
    delta = float("inf")
    iteration = 0
    actions = ['←', '→', '↑', '↓']

    with open(log_file, "w", encoding="utf-8") as fichier_sortie:
        fichier_sortie.write(f"\n==== Valeurs initiale ===\n")
        fichier_sortie.write(f"\nValeur de gamma : {gamma} \n")
        fichier_sortie.write(f"\nValeur de seuil : {seuil} \n")
        fichier_sortie.write(f"\n {utilite} \n")
        while delta > seuil:
            delta = 0
            fichier_sortie.write(f"\n================== Iteration {iteration} ==================\n")
            plan = {}

            for y in range(ligne):
                for x in range(colonne):
                    if grille[y, x] in [1, 2, 3]:  # But, Fantôme ou Mur
                        continue

                    # Mise à jour de l'utilité avec la meilleure action possible
                    meilleures_q_values = [calculer_q_fonction((y, x), a, utilite, recompenses, grille, gamma, fichier_sortie) 
                                           for a in actions]
                    if meilleures_q_values:
                        utilite_prime[y, x] = max(meilleures_q_values)
                        delta = max(delta, abs(utilite_prime[y, x] - utilite[y, x]))

                    # Mise à jour de la plan optimale
                    meilleure_action = max(actions, 
                                           key=lambda a: calculer_q_fonction((y, x), a, utilite, recompenses, grille, gamma), 
                                           default=None)
                    if meilleure_action is not None:
                        plan[(y, x)] = meilleure_action
                        fichier_sortie.write(f"Meilleur action pour l'état ({y}, {x}) : {meilleure_action}\n")
                        fichier_sortie.write(f"--------------------------------------\n\n")

            utilite = np.copy(utilite_prime)
            
            # Sauvegarde des résultats dans le fichier log-file-VI
            fichier_sortie.write(f"\nValeurs d'utilité après {iteration} itérations:\n{utilite}\n")
            fichier_sortie.write(f"\nPlan π{iteration}:\n{{\n")
            iteration += 1

            for (y, x), action in plan.items():
                fichier_sortie.write(f"({y},{x}) :: {action},\n")
            fichier_sortie.write("}\n")

        # Écriture du plan optimal final dans le fichier log-file-VI
        plan_optimal = generer_plan(grille, plan)
        fichier_sortie.write("\n=== Plan Optimal ===\n")
        for ligne in plan_optimal:
            fichier_sortie.write(" ".join(ligne) + "\n")

# =============================== #
# 7. Génération du plan optimal   #
# =============================== #
def generer_plan(grille, plan):
    """Génère une représentation visuelle du plan optimale."""
    ligne, colonne = grille.shape
    plan_generer = np.full((ligne, colonne), ' ', dtype=str)

    for y in range(ligne):
        for x in range(colonne):
            if grille[y, x] == 1:
                # But
                plan_generer[y, x] = 'G'  
            elif grille[y, x] == 2:
                # Danger
                plan_generer[y, x] = 'X'  
            elif grille[y, x] == 3:
                # Mur
                plan_generer[y, x] = '#'  
            elif (y, x) in plan:
                plan_generer[y, x] = plan[(y, x)]
    
    return plan_generer

# =============================== #
# 8. Exécution principale         #
# =============================== #
if __name__ == "__main__":
    fichier_entree = "value-iteration.txt"
    fichier_sortie = "log-file_VI.txt"
    grille, gamma, seuil = lire_fichier_entree(fichier_entree)
    value_iteration(grille, gamma, seuil, fichier_sortie)                                                                                                                                                                                                                                                                                                                                                                        
