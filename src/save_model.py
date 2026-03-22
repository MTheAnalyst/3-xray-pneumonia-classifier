import os
import joblib
from sklearn.svm import SVC
import feature_extraction # Pour s'assurer que les chemins sont bons

# --- CONFIGURATION ---
CURRENT_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_SCRIPT_DIR)
FEATURES_DIR = os.path.join(PROJECT_ROOT, "data", "features")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

def save_final_model():
    print("Chargement des données d'entraînement...")
    X_train = joblib.load(os.path.join(FEATURES_DIR, 'X_train.pkl'))
    y_train = joblib.load(os.path.join(FEATURES_DIR, 'y_train.pkl'))

    print("Entraînement du modèle SVM final...")
    # On reprend les mêmes paramètres que ceux qui ont donné 95%
    model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
    model.fit(X_train, y_train)

    save_path = os.path.join(MODELS_DIR, 'svm_model.pkl')
    joblib.dump(model, save_path)
    print(f"✅ Modèle sauvegardé avec succès dans : {save_path}")

if __name__ == "__main__":
    save_final_model()