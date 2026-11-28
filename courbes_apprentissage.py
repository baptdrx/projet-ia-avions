# courbes_apprentissage.py : trace les courbes d'apprentissage à partir des historiques enregistrés pendant l'entraînement.

import argparse, os                              # argparse : options en ligne de commande ; os : chemins
import matplotlib                                # matplotlib : graphiques
matplotlib.use("Agg")                            # dessine dans des fichiers image, sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import pandas as pd                              # pandas : lecture des fichiers CSV

def courbe_classification(chemin, sortie):
    # Deux graphiques côte à côte : perte et précision, en entraînement et en évaluation, avec la séparation entre les deux phases.
    d = pd.read_csv(chemin)                                    # une ligne par epoch
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))              # deux graphiques : perte (gauche) et précision (droite)
    for a, (col, titre) in zip(ax, [("loss", "Perte (erreur)"), ("acc", "Précision (accuracy)")]):
        a.plot(d["epoch"], d[col + "_train"], marker="o", label="Entraînement")   # courbe sur les images d'entraînement
        a.plot(d["epoch"], d[col + "_eval"], marker="o", label="Évaluation")      # courbe sur les images d'évaluation
        n1 = int((d["phase"] == 1).sum())                      # nombre d'epochs de la phase 1 (dernière couche seule)
        if 0 < n1 < len(d):
            a.axvline(n1 + 0.5, color="gray", linestyle="--")  # trait vertical : début de la phase 2 (réseau entier)
            a.text(n1 + 0.6, a.get_ylim()[0], " phase 2 : tout le réseau", va="bottom", fontsize=8, color="gray")
        a.set_title(titre); a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend()
    fig.suptitle("Classifieur ResNet50 : courbes d'apprentissage")
    fig.tight_layout(); fig.savefig(sortie, dpi=150); plt.close(fig)   # enregistre l'image
    print("Courbe enregistrée :", sortie)

def courbe_detection(chemin, sortie):
    # Un graphique : perte du détecteur en entraînement et en évaluation.
    d = pd.read_csv(chemin)                                    # une ligne par epoch
    fig, a = plt.subplots(figsize=(6, 4))
    a.plot(d["epoch"], d["loss_train"], marker="o", label="Entraînement")   # perte sur les images d'entraînement
    a.plot(d["epoch"], d["loss_eval"], marker="o", label="Évaluation")      # perte sur les images d'évaluation
    a.set_title("Détecteur Faster R-CNN : courbes d'apprentissage"); a.set_xlabel("epoch"); a.set_ylabel("Perte (erreur)")
    a.grid(alpha=0.3); a.legend()
    fig.tight_layout(); fig.savefig(sortie, dpi=150); plt.close(fig)   # enregistre l'image
    print("Courbe enregistrée :", sortie)

def main():
    ap = argparse.ArgumentParser(description="Trace les courbes d'apprentissage (classifieur et détecteur).")   # prépare la lecture des options
    ap.add_argument("--cls", default="resultats/historique_classification.csv")   # historique du classifieur
    ap.add_argument("--det", default="resultats/historique_detection.csv")        # historique du détecteur
    ap.add_argument("--out-dir", default="resultats")                             # dossier où enregistrer les images
    a = ap.parse_args()                                        # lit les options
    os.makedirs(a.out_dir, exist_ok=True)                      # crée le dossier de sortie s'il n'existe pas
    if os.path.exists(a.cls):
        courbe_classification(a.cls, os.path.join(a.out_dir, "courbe_classification.png"))
    else:
        print("Fichier introuvable :", a.cls)
    if os.path.exists(a.det):
        courbe_detection(a.det, os.path.join(a.out_dir, "courbe_detection.png"))
    else:
        print("Fichier introuvable :", a.det)

if __name__ == "__main__":                                     # exécuté seulement quand on lance ce fichier directement
    main()                                                     # trace les courbes