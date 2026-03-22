import cv2
import numpy as np
import os
import glob
from skimage.feature import local_binary_pattern, hog
from tqdm import tqdm
import joblib

# --- CONFIGURATION ---
CURRENT_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_SCRIPT_DIR)
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed")
FEATURES_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "features")

# --- PARAMÈTRES EXPERTS ---
IMG_SIZE = (224, 224)  # <--- INDISPENSABLE POUR LE SVM
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)

# LBP
LBP_RADIUS = 1
LBP_POINTS = 8 * LBP_RADIUS
LBP_METHOD = 'uniform'

# HOG
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)

def read_image_safe(path):
    """Lecture sécurisée (Windows fix)"""
    try:
        stream = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(stream, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception as e:
        print(f"Erreur lecture: {e}")
        return None

def preprocess_image(img):
    """
    Applique le même traitement que lors de l'entraînement :
    CLAHE + Resize 224x224
    """
    if img is None: return None
    
    # 1. CLAHE (Amélioration contraste)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    img_clahe = clahe.apply(img)
    
    # 2. RESIZE (Standardisation taille) - CRUCIAL POUR EVITER L'ERREUR DE DIMENSION
    img_resized = cv2.resize(img_clahe, IMG_SIZE, interpolation=cv2.INTER_AREA)
    
    return img_resized

def extract_lbp_histogram(image):
    lbp = local_binary_pattern(image, LBP_POINTS, LBP_RADIUS, method=LBP_METHOD)
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist

def extract_hog_features(image):
    features = hog(image, 
                   orientations=HOG_ORIENTATIONS, 
                   pixels_per_cell=HOG_PIXELS_PER_CELL,
                   cells_per_block=HOG_CELLS_PER_BLOCK, 
                   visualize=False, 
                   feature_vector=True)
    return features

def extract_hybrid_features(image_path):
    """
    PIPELINE COMPLET : Lecture -> Preprocessing -> Feature Extraction
    """
    # 1. Lecture
    img_raw = read_image_safe(image_path)
    if img_raw is None: return None
    
    # 2. PRÉTRAITEMENT OBLIGATOIRE (Le correctif est ICI)
    img_processed = preprocess_image(img_raw)
    
    # 3. Extraction sur l'image 224x224
    lbp_vec = extract_lbp_histogram(img_processed)
    hog_vec = extract_hog_features(img_processed)
    
    # 4. Fusion
    hybrid_vector = np.hstack([lbp_vec, hog_vec])
    
    return hybrid_vector

# ... (Le reste de la fonction main pour l'entraînement reste identique) ...
# Je remets le bloc main pour que vous puissiez régénérer les features si besoin

def process_and_save_features():
    print(f"Source des images : {PROCESSED_DATA_PATH}")
    print(f"Destination des features : {FEATURES_OUTPUT_PATH}")
    
    if not os.path.exists(PROCESSED_DATA_PATH):
        print("ERREUR: Lancez d'abord preprocessing.py !")
        return

    os.makedirs(FEATURES_OUTPUT_PATH, exist_ok=True)
    categories = {'NORMAL': 0, 'PNEUMONIA': 1} 
    
    for split in ['train', 'val', 'test']:
        print(f"\n--- Extraction pour : {split.upper()} ---")
        X_list = []
        y_list = []
        
        image_paths_with_labels = []
        for cat_name, label_id in categories.items():
            folder_path = os.path.join(PROCESSED_DATA_PATH, split, cat_name)
            files = []
            for ext in ['*.jpeg', '*.jpg', '*.png']:
                files.extend(glob.glob(os.path.join(folder_path, ext)))
            for f in files:
                image_paths_with_labels.append((f, label_id))
        
        if not image_paths_with_labels: continue

        for img_path, label in tqdm(image_paths_with_labels):
            # NOTE: Ici les images sur disque sont déjà processées, 
            # mais la fonction extract_hybrid_features va les re-vérifier/re-sizer
            # ce qui est sans danger (resize 224->224 ne change rien).
            features = extract_hybrid_features(img_path)
            if features is not None:
                X_list.append(features)
                y_list.append(label)
        
        X_array = np.array(X_list)
        y_array = np.array(y_list)
        print(f"Dimensions : {X_array.shape}")
        joblib.dump(X_array, os.path.join(FEATURES_OUTPUT_PATH, f'X_{split}.pkl'))
        joblib.dump(y_array, os.path.join(FEATURES_OUTPUT_PATH, f'y_{split}.pkl'))

if __name__ == "__main__":
    process_and_save_features()