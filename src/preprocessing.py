import cv2
import os
import glob
import numpy as np  # Nécessaire pour corriger le bug des accents
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION AUTOMATIQUE ---
CURRENT_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_SCRIPT_DIR)
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed")

IMG_SIZE = (224, 224)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)

# --- FONCTIONS UTILITAIRES POUR LES ACCENTS (CRUCIAL) ---
def read_image_safe(path, flags=cv2.IMREAD_COLOR):
    """
    Lit une image même si le chemin contient des accents (bug OpenCV Windows).
    """
    try:
        # On lit le fichier en binaire avec numpy (gère bien les accents)
        stream = np.fromfile(path, dtype=np.uint8)
        # On décode le flux binaire en image OpenCV
        img = cv2.imdecode(stream, flags)
        return img
    except Exception as e:
        print(f"Erreur lecture: {e}")
        return None

def save_image_safe(path, img):
    """
    Sauvegarde une image même si le chemin contient des accents.
    """
    try:
        # On récupère l'extension (.jpg, .png) pour l'encodage
        ext = os.path.splitext(path)[1]
        # On encode l'image en mémoire
        success, buffer = cv2.imencode(ext, img)
        if success:
            # On écrit le buffer sur le disque avec numpy
            buffer.tofile(path)
            return True
    except Exception as e:
        print(f"Erreur écriture: {e}")
    return False

# --- PIPELINE ---
def apply_preprocessing(image_path):
    # 1. Lecture avec la fonction sécurisée (Mode 0 = Niveaux de gris)
    img = read_image_safe(image_path, 0)
    
    if img is None:
        # Si échec silencieux, on retourne None
        return None

    # 2. CLAHE
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    img_clahe = clahe.apply(img)

    # 3. Redimensionnement
    img_resized = cv2.resize(img_clahe, IMG_SIZE, interpolation=cv2.INTER_AREA)

    return img_resized

def process_dataset():
    print(f"Racine du projet détectée : {PROJECT_ROOT}")
    print(f"Dossier source (RAW)      : {RAW_DATA_PATH}")

    if not os.path.exists(RAW_DATA_PATH):
        print(f"\nERREUR: Le dossier source est introuvable !")
        return

    # On parcourt les 3 splits : train, val, test
    for split in ['train', 'val', 'test']:
        for category in ['NORMAL', 'PNEUMONIA']:
            
            source_dir = os.path.join(RAW_DATA_PATH, split, category)
            dest_dir = os.path.join(PROCESSED_DATA_PATH, split, category)
            
            os.makedirs(dest_dir, exist_ok=True)
            
            # Recherche des images
            files = []
            for ext in ['*.jpeg', '*.jpg', '*.png']:
                files.extend(glob.glob(os.path.join(source_dir, ext)))
            
            if len(files) == 0:
                print(f"ATTENTION: Aucune image trouvée dans {split}/{category}")
                continue

            print(f"Traitement de {split}/{category} ({len(files)} images)...")
            
            # Barre de progression
            for file_path in tqdm(files):
                processed_img = apply_preprocessing(file_path)
                
                if processed_img is not None:
                    filename = os.path.basename(file_path)
                    save_path = os.path.join(dest_dir, filename)
                    
                    # Sauvegarde avec la fonction sécurisée
                    save_image_safe(save_path, processed_img)

if __name__ == "__main__":
    print("--- DÉBUT DU PRÉTRAITEMENT (VERSION FIX ACCENTS) ---")
    process_dataset()
    print("\n--- TERMINÉ ---")