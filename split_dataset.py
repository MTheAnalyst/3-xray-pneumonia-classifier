import os
import shutil
import random
import glob
from pathlib import Path

# --- CONFIGURATION ---
# Chemin où vous avez téléchargé/dézippé le dataset original
# (Assurez-vous que ce dossier contient 'chest_xray' avec 'train', 'test', 'val' dedans)
SOURCE_DATASET_PATH = "./dataset_original/chest_xray" 

# Chemin de destination (votre nouvelle arborescence propre)
DEST_DATA_PATH = "./data/raw"

# Ratios de distribution (doit faire 1.0 au total)
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

def setup_directories():
    """Crée les dossiers de destination vides."""
    for split in ['train', 'val', 'test']:
        for category in ['NORMAL', 'PNEUMONIA']:
            path = os.path.join(DEST_DATA_PATH, split, category)
            os.makedirs(path, exist_ok=True)
            print(f"Dossier créé : {path}")

def get_all_files(source_path):
    """Récupère TOUTES les images (peu importe si elles étaient dans train/test/val avant)."""
    normal_files = []
    pneumonia_files = []
    
    # On cherche récursivement dans tous les sous-dossiers originaux
    # On suppose que la structure est dataset/split/classe/image.jpeg
    for file in glob.glob(os.path.join(source_path, "**", "NORMAL", "*.jpeg"), recursive=True):
        normal_files.append(file)
        
    for file in glob.glob(os.path.join(source_path, "**", "PNEUMONIA", "*.jpeg"), recursive=True):
        pneumonia_files.append(file)
        
    print(f"Total trouvé - Normal: {len(normal_files)}, Pneumonie: {len(pneumonia_files)}")
    return normal_files, pneumonia_files

def split_and_copy(files, category):
    """Mélange et distribue les fichiers d'une catégorie."""
    random.shuffle(files) # Mélange aléatoire (Crucial !)
    
    n_total = len(files)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    
    # Découpage des listes
    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]
    
    # Copie vers la destination
    splits = [('train', train_files), ('val', val_files), ('test', test_files)]
    
    for split_name, split_files in splits:
        dest_dir = os.path.join(DEST_DATA_PATH, split_name, category)
        print(f"Copie de {len(split_files)} images vers {split_name}/{category}...")
        for f in split_files:
            shutil.copy(f, dest_dir)

# --- EXECUTION ---
if __name__ == "__main__":
    # 1. Vérification
    if not os.path.exists(SOURCE_DATASET_PATH):
        print(f"ERREUR: Le dossier source '{SOURCE_DATASET_PATH}' n'existe pas.")
        exit()

    # 2. Préparation des dossiers
    setup_directories()
    
    # 3. Récupération de toutes les images
    print("Récupération et fusion de toutes les images...")
    normals, pneumonias = get_all_files(SOURCE_DATASET_PATH)
    
    # 4. Répartition et Copie
    # On fixe la graine aléatoire pour que le split soit toujours le même (reproductible)
    random.seed(42) 
    
    print("\n--- Traitement des cas NORMAUX ---")
    split_and_copy(normals, 'NORMAL')
    
    print("\n--- Traitement des cas PNEUMONIE ---")
    split_and_copy(pneumonias, 'PNEUMONIA')
    
    print("\nTERMINÉ ! Votre dataset est propre et prêt dans 'data/raw/'.")