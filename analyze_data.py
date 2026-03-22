import os
import glob

# --- CONFIGURATION ---
# Mettez ici le chemin vers votre DOSSIER ORIGINAL (celui téléchargé de Kaggle)
# Si vous l'avez mis dans "dataset_original/chest_xray", laissez tel quel.
SOURCE_DATASET_PATH = "./dataset_original/chest_xray"

def analyze_dataset_structure():
    print(f"--- ANALYSE DU DATASET ORIGINAL : {SOURCE_DATASET_PATH} ---")
    
    if not os.path.exists(SOURCE_DATASET_PATH):
        print(f"ERREUR CRITIQUE : Le dossier '{SOURCE_DATASET_PATH}' est introuvable !")
        print("Vérifiez que vous avez bien dézippé le dataset Kaggle ici.")
        return

    splits = ['train', 'test', 'val']
    
    total_normal = 0
    total_pneumonia = 0
    stats = {}

    print(f"{'SPLIT':<10} | {'NORMAL':<10} | {'PNEUMONIA':<10} | {'TOTAL':<10}")
    print("-" * 50)

    for split in splits:
        split_path = os.path.join(SOURCE_DATASET_PATH, split)
        
        # On compte les images (jpg, jpeg, png)
        n_normal = len(glob.glob(os.path.join(split_path, "NORMAL", "*")))
        n_pneumonia = len(glob.glob(os.path.join(split_path, "PNEUMONIA", "*")))

        total_in_split = n_normal + n_pneumonia
        stats[split] = {'normal': n_normal, 'pneumonia': n_pneumonia}
        
        total_normal += n_normal
        total_pneumonia += n_pneumonia

        print(f"{split.upper():<10} | {n_normal:<10} | {n_pneumonia:<10} | {total_in_split:<10}")

    print("-" * 50)
    grand_total = total_normal + total_pneumonia
    
    if grand_total == 0:
        print("Aucune image trouvée. Vérifiez l'arborescence de vos dossiers.")
        return

    print(f"\n--- STATISTIQUES GLOBALES ---")
    print(f"Total Images      : {grand_total}")
    print(f"Total Normal      : {total_normal} ({total_normal/grand_total*100:.2f}%)")
    print(f"Total Pneumonia   : {total_pneumonia} ({total_pneumonia/grand_total*100:.2f}%)")
    
    # Vérification du problème de split
    val_percent = (stats['val']['normal'] + stats['val']['pneumonia']) / grand_total * 100
    print(f"\n--- DIAGNOSTIC ---")
    print(f"Pourcentage VAL   : {val_percent:.2f}%")

    if val_percent < 5:
        print("\n⚠️  CONCLUSION : Le set de validation est minuscule (< 5%).")
        print("Cela prouve qu'il faut utiliser votre script de mélange (split) pour rééquilibrer.")

if __name__ == "__main__":
    analyze_dataset_structure()