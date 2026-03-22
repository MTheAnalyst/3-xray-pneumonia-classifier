import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, roc_curve, auc, 
                             classification_report)

# --- CONFIGURATION DES CHEMINS ---
CURRENT_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_SCRIPT_DIR)
FEATURES_DIR = os.path.join(PROJECT_ROOT, "data", "features")

# Nouveaux dossiers de résultats
METRICS_DIR = os.path.join(PROJECT_ROOT, "results", "metrics")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")

# Création automatique des dossiers
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

def load_data(split_name):
    """Charge X et y depuis les fichiers .pkl"""
    x_path = os.path.join(FEATURES_DIR, f'X_{split_name}.pkl')
    y_path = os.path.join(FEATURES_DIR, f'y_{split_name}.pkl')
    
    if not os.path.exists(x_path):
        print(f"ERREUR: Fichier introuvable {x_path}")
        return None, None
        
    return joblib.load(x_path), joblib.load(y_path)

def plot_confusion_matrix(y_true, y_pred, accuracy):
    """Génère et sauvegarde la matrice de confusion"""
    cm = confusion_matrix(y_true, y_pred)
    target_names = ['NORMAL', 'PNEUMONIA']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.ylabel('Vrai Label')
    plt.xlabel('Label Prédit')
    plt.title(f'Matrice de Confusion (Acc={accuracy:.2%})')
    
    save_path = os.path.join(FIGURES_DIR, 'confusion_matrix.png')
    plt.savefig(save_path)
    plt.close()
    print(f"📄 Matrice de confusion sauvegardée : {save_path}")

def plot_roc_curve(y_true, y_proba):
    """Génère et sauvegarde la courbe ROC"""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de Faux Positifs (1 - Specificity)')
    plt.ylabel('Taux de Vrais Positifs (Sensitivity/Recall)')
    plt.title('Courbe ROC - Détection Pneumonie')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    save_path = os.path.join(FIGURES_DIR, 'roc_curve.png')
    plt.savefig(save_path)
    plt.close()
    print(f"📈 Courbe ROC sauvegardée : {save_path}")

def run_classification_pipeline():
    print("--- 1. CHARGEMENT DES DONNÉES ---")
    X_train, y_train = load_data('train')
    X_test, y_test = load_data('test')

    if X_train is None or X_test is None:
        return

    # --- 2. ENTRAÎNEMENT (Avec mesure du temps) ---
    print("\n--- 2. ENTRAÎNEMENT DU MODÈLE ---")
    # probability=True est OBLIGATOIRE pour la courbe ROC
    model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
    
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    print(f"⏱️ Temps d'entraînement : {train_time:.4f} s")

    # --- 3. PRÉDICTION (Avec mesure du temps) ---
    print("\n--- 3. ÉVALUATION ---")
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    
    # Récupération des probabilités pour ROC (Colonne 1 = Pneumonia)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # --- 4. CALCUL DES MÉTRIQUES ---
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Accuracy : {acc:.2%}")
    print(f"Recall   : {rec:.2%}")

    # --- 5. SAUVEGARDE CSV ---
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Training Time (s)', 'Prediction Time (s)'],
        'Value': [acc, prec, rec, f1, train_time, pred_time]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    csv_path = os.path.join(METRICS_DIR, 'evaluation_metrics.csv')
    df_metrics.to_csv(csv_path, index=False)
    print(f"📊 Métriques sauvegardées dans : {csv_path}")

    # --- 6. GÉNÉRATION DES GRAPHIQUES ---
    plot_confusion_matrix(y_test, y_pred, acc)
    plot_roc_curve(y_test, y_proba)
    
    # Sauvegarde du modèle final pour l'app
    model_path = os.path.join(PROJECT_ROOT, "models", "svm_model.pkl")
    joblib.dump(model, model_path)
    print(f"💾 Modèle mis à jour sauvegardé dans : {model_path}")

if __name__ == "__main__":
    run_classification_pipeline()