# ============================================================
#  MINI-PROJET ENCADRÉ — Visualisation Intelligente de Données
#  Dataset : Digits (scikit-learn)
#  Algorithme : PCA (Principal Component Analysis)
#  Auteur : [Votre Nom]
# ============================================================

# ─────────────────────────────────────────
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ─────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# ─────────────────────────────────────────
# 2. CHARGEMENT DU DATASET
# ─────────────────────────────────────────
print("=" * 60)
print("  ÉTAPE 1 — CHARGEMENT DU DATASET")
print("=" * 60)

digits = load_digits()
X = digits.data        # (1797, 64)  — 64 pixels par image
y = digits.target      # (1797,)     — chiffre 0-9
images = digits.images # (1797, 8, 8)

print(f"  Nombre d'échantillons  : {X.shape[0]}")
print(f"  Nombre de features     : {X.shape[1]}  (8×8 pixels)")
print(f"  Classes                : {digits.target_names}")
print(f"  Distribution des classes :")
unique, counts = np.unique(y, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"    Chiffre {cls} → {cnt} images")

# ─────────────────────────────────────────
# 3. NETTOYAGE / PRÉPARATION DES DONNÉES
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ÉTAPE 2 — NETTOYAGE ET PRÉPARATION")
print("=" * 60)

# Vérification des valeurs manquantes
df = pd.DataFrame(X)
print(f"  Valeurs manquantes     : {df.isnull().sum().sum()}")
print(f"  Valeurs min/max        : {X.min():.1f} / {X.max():.1f}")

# Normalisation : moyenne=0, écart-type=1 (requis pour PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"  Après normalisation    : μ={X_scaled.mean():.4f}, σ={X_scaled.std():.4f}")

# Visualisation de quelques exemples du dataset
fig, axes = plt.subplots(2, 10, figsize=(16, 4))
fig.suptitle("Aperçu du Dataset Digits — 2 exemples par chiffre",
             fontsize=14, fontweight='bold', y=1.02)
for digit in range(10):
    idxs = np.where(y == digit)[0][:2]
    for row, idx in enumerate(idxs):
        axes[row, digit].imshow(images[idx], cmap='Blues')
        axes[row, digit].set_title(f"'{digit}'", fontsize=10)
        axes[row, digit].axis('off')
plt.tight_layout()
plt.savefig("apercu_dataset.png", dpi=150, bbox_inches='tight')
plt.show()
print("  → Graphique sauvegardé : apercu_dataset.png")

# ─────────────────────────────────────────
# 4. ANALYSE PCA — VARIANCE EXPLIQUÉE
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ÉTAPE 3 — ANALYSE PCA : VARIANCE EXPLIQUÉE")
print("=" * 60)

# PCA complète sur toutes les composantes
pca_full = PCA()
pca_full.fit(X_scaled)

# Variance cumulée
variance_cumulative = np.cumsum(pca_full.explained_variance_ratio_)

# Trouver le nombre de composantes pour 90% de variance
n_components_90 = np.argmax(variance_cumulative >= 0.90) + 1
n_components_95 = np.argmax(variance_cumulative >= 0.95) + 1

print(f"\n  ✅ RÉPONSE À LA QUESTION D'ÉVALUATION :")
print(f"     → {n_components_90} composantes PCA conservent 90% de la variance")
print(f"     → {n_components_95} composantes PCA conservent 95% de la variance")
print(f"     → Réduction : 64 dimensions → {n_components_90} dimensions")
print(f"       (soit {(1 - n_components_90/64)*100:.1f}% de réduction !)")

# Graphique : variance expliquée
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Analyse de la Variance Expliquée par PCA", fontsize=14, fontweight='bold')

# Variance individuelle
axes[0].bar(range(1, 21), pca_full.explained_variance_ratio_[:20] * 100,
            color='steelblue', alpha=0.8, edgecolor='white')
axes[0].set_xlabel("Composante Principale")
axes[0].set_ylabel("Variance expliquée (%)")
axes[0].set_title("Variance par composante (20 premières)")
axes[0].set_xticks(range(1, 21))

# Variance cumulée
axes[1].plot(range(1, 65), variance_cumulative * 100,
             color='steelblue', linewidth=2.5)
axes[1].axhline(y=90, color='red', linestyle='--', linewidth=1.5, label='Seuil 90%')
axes[1].axhline(y=95, color='orange', linestyle='--', linewidth=1.5, label='Seuil 95%')
axes[1].axvline(x=n_components_90, color='red', linestyle=':', linewidth=1.5)
axes[1].axvline(x=n_components_95, color='orange', linestyle=':', linewidth=1.5)
axes[1].scatter([n_components_90], [90], color='red', zorder=5, s=80)
axes[1].scatter([n_components_95], [95], color='orange', zorder=5, s=80)
axes[1].annotate(f'{n_components_90} composantes\n→ 90%',
                 xy=(n_components_90, 90), xytext=(n_components_90+5, 75),
                 arrowprops=dict(arrowstyle='->', color='red'), color='red', fontsize=9)
axes[1].set_xlabel("Nombre de composantes")
axes[1].set_ylabel("Variance cumulée (%)")
axes[1].set_title("Variance cumulée")
axes[1].legend()
axes[1].set_xlim(0, 64)
axes[1].set_ylim(0, 105)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("variance_pca.png", dpi=150, bbox_inches='tight')
plt.show()
print("  → Graphique sauvegardé : variance_pca.png")

# ─────────────────────────────────────────
# 5. RÉDUCTION EN 2D POUR VISUALISATION
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ÉTAPE 4 — VISUALISATION 2D PAR PCA")
print("=" * 60)

pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

print(f"  Variance expliquée par PC1 : {pca_2d.explained_variance_ratio_[0]*100:.1f}%")
print(f"  Variance expliquée par PC2 : {pca_2d.explained_variance_ratio_[1]*100:.1f}%")
print(f"  Variance totale (2D)       : {sum(pca_2d.explained_variance_ratio_)*100:.1f}%")

# Graphique de visualisation 2D
colors = plt.cm.tab10(np.linspace(0, 1, 10))
fig, ax = plt.subplots(figsize=(12, 9))

for digit in range(10):
    mask = y == digit
    ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
               c=[colors[digit]], label=f'Chiffre {digit}',
               alpha=0.6, s=30, edgecolors='white', linewidths=0.3)

ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% variance)", fontsize=12)
ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% variance)", fontsize=12)
ax.set_title("Visualisation 2D du Dataset Digits par PCA\n"
             "(chaque point = une image de chiffre manuscrit)", fontsize=13, fontweight='bold')
ax.legend(loc='upper right', ncol=2, fontsize=10,
          title="Classes", title_fontsize=11)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig("visualisation_2d_pca.png", dpi=150, bbox_inches='tight')
plt.show()
print("  → Graphique sauvegardé : visualisation_2d_pca.png")

# ─────────────────────────────────────────
# 6. ENTRAÎNEMENT DU MODÈLE
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ÉTAPE 5 — ENTRAÎNEMENT DU MODÈLE")
print("=" * 60)

# Réduction à n_components_90 dimensions
pca_opt = PCA(n_components=n_components_90)
X_reduced = pca_opt.fit_transform(X_scaled)

# Split train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Données d'entraînement : {X_train.shape[0]} échantillons")
print(f"  Données de test        : {X_test.shape[0]} échantillons")
print(f"  Dimensions             : {X_train.shape[1]} composantes PCA")

# Modèle : Régression Logistique
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print("\n  ✅ Modèle entraîné avec succès !")

# ─────────────────────────────────────────
# 7. ÉVALUATION DU MODÈLE
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ÉTAPE 6 — ÉVALUATION DU MODÈLE")
print("=" * 60)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n  🎯 Accuracy globale : {accuracy*100:.2f}%")
print("\n  Rapport de classification :")
print(classification_report(y_test, y_pred,
                            target_names=[str(i) for i in range(10)]))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10),
            linewidths=0.5, ax=ax)
ax.set_xlabel("Classe Prédite", fontsize=12)
ax.set_ylabel("Classe Réelle", fontsize=12)
ax.set_title(f"Matrice de Confusion — Accuracy : {accuracy*100:.2f}%",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("matrice_confusion.png", dpi=150, bbox_inches='tight')
plt.show()
print("  → Graphique sauvegardé : matrice_confusion.png")

# ─────────────────────────────────────────
# 8. RÉSUMÉ FINAL
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  RÉSUMÉ DU PROJET")
print("=" * 60)
print(f"""
  Dataset          : Digits (scikit-learn)
  Dimensions init. : 64 (pixels 8×8)
  Après PCA        : {n_components_90} composantes (90% variance conservée)
  Réduction        : {(1 - n_components_90/64)*100:.1f}% des dimensions supprimées

  Modèle           : Régression Logistique
  Accuracy         : {accuracy*100:.2f}%

  ✅ RÉPONSE Q. ÉVALUATION :
     Il faut {n_components_90} composantes PCA pour conserver 90% de la variance
     du Dataset Digits (sur 64 dimensions au total).
""")
print("=" * 60)
