import streamlit as st
import cv2
import numpy as np
import os
import joblib
from PIL import Image
# Nouveaux imports pour la visualisation
from skimage.feature import hog, local_binary_pattern
import sys

# --- CONFIGURATION PATH ---
# Pour que python trouve le dossier 'src'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# Import de votre fonction experte
from src.feature_extraction import extract_hybrid_features

# --- CONFIGURATION PAGE STREAMLIT ---
st.set_page_config(
    page_title="Pneumonia DETECTION",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FONCTIONS UTILITAIRES ---
@st.cache_resource
def load_model():
    """Charge le modèle SVM entraîné."""
    model_path = os.path.join("models", "svm_model.pkl")
    if not os.path.exists(model_path):
        st.error("⚠️ Modèle introuvable ! Lancez 'src/save_model.py' d'abord.")
        return None
    return joblib.load(model_path)

def visualize_features_expert(image_path):
    """
    Génère les images visuelles de ce que voient HOG et LBP.
    IMPORTANT : Doit utiliser les MÊMES paramètres que l'entraînement.
    """
    # 1. Lecture et Redimensionnement (Comme pour l'entraînement : 224x224)
    img = cv2.imread(image_path, 0)
    img_resized = cv2.resize(img, (224, 224))
    
    # 2. HOG Visualisation (visualize=True retourne l'image)
    # Paramètres identiques à src/feature_extraction.py : 9, (16,16), (2,2)
    _, hog_image = hog(img_resized, 
                       orientations=9, 
                       pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), 
                       visualize=True)
    
    # 3. LBP Visualisation
    # Paramètres identiques : P=8, R=1, uniform
    lbp_image = local_binary_pattern(img_resized, 8, 1, method='uniform')
    
    return hog_image, lbp_image

# --- CHARGEMENT ---
model = load_model()

# --- INTERFACE PRINCIPALE ---
st.title("🫁 Système Expert : Détection de Pneumonie")
st.markdown("### Approche Hybride Interpretable (LBP + HOG + SVM)")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("ℹ️ Détails du Système")
    st.success("**Performance : 95.57% Précision**")
    st.info("**Rappel Pneumonie : 98%** (Très fiable)")
    st.markdown("---")
    st.write("**Descripteurs utilisés :**")
    st.caption("1. **HOG (Histogram of Oriented Gradients)** : Analyse la forme globale, les contours des côtes et les grandes opacités.")
    st.caption("2. **uLBP (Uniform Local Binary Patterns)** : Analyse la micro-texture pulmonaire en capturant les motifs locaux réguliers du tissu, permettant d’identifier des anomalies de texture associées à une infection.")
    st.markdown("---")
    st.write("Projet Master TDM Avancé")

# Layout 2 colonnes
col_img, col_result = st.columns([1, 1.2])

with col_img:
    st.subheader("1. Radiographie Patient")
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file)
        st.image(image_pil, caption="Image originale chargée", use_container_width=True)

with col_result:
    st.subheader("2. Analyse & Vision de l'IA")
    
    if uploaded_file is not None and model is not None:
        # Sauvegarde temporaire pour traitement OpenCV
        temp_path = "temp_upload_visu.jpg"
        image_pil.save(temp_path)
        
        # --- CALCULS EN ARRIÈRE-PLAN ---
        with st.spinner("Traitement mathématique en cours..."):
            # 1. Extraction du vecteur numérique pour la prédiction
            numerical_features = extract_hybrid_features(temp_path)
            
            # 2. Génération des images visuelles pour l'humain
            hog_visu, lbp_visu = visualize_features_expert(temp_path)
            
        # --- AFFICHAGE AVEC ONGLETS ---
        # C'est ici la nouveauté "Impressionnante"
        tab1, tab2, tab3 = st.tabs(["📊 DIAGNOSTIC FINAL", "👁️ VISION HOG (Forme)", "🧬 VISION LBP (Texture)"])
        
        # === ONGLET 1 : RÉSULTAT ===
        with tab1:
            if numerical_features is not None:
                # Prédiction SVM
                feats_reshaped = numerical_features.reshape(1, -1)
                prediction = model.predict(feats_reshaped)[0]
                proba = model.predict_proba(feats_reshaped)[0]
                confidence = proba[prediction]
                
                st.write("") # Spacer
                if prediction == 1:
                    st.error("🚨 **RÉSULTAT : PNEUMONIE DÉTECTÉE**")
                    st.metric("Indice de Confiance IA", f"{confidence*100:.2f} %", delta="- Risque Élevé", delta_color="inverse")
                    st.warning("Le modèle a détecté des motifs de texture et de forme caractéristiques d'une infection.")
                else:
                    st.success("✅ **RÉSULTAT : POUMONS SAINS (NORMAL)**")
                    st.metric("Indice de Confiance IA", f"{confidence*100:.2f} %", delta="+ Sain")
                    st.info("Aucune anomalie significative détectée par les descripteurs.")
            else:
                st.error("Erreur lors de l'extraction des caractéristiques.")

        # === ONGLET 2 : VISION HOG ===
        with tab2:
            st.write("**Ce que l'algorithme 'voit' pour analyser la structure :**")
            # clamp=True permet d'afficher correctement des images dont les valeurs sortent de 0-255
            st.image(hog_visu, caption="Visualisation des Gradients (HOG)", use_container_width=True, clamp=True)
            st.info("Le HOG simplifie l'image en ne gardant que les lignes de force. Observez comment les côtes et la colonne vertébrale ressortent. Les zones floues de pneumonie perturbent ces lignes.")

        # === ONGLET 3 : VISION LBP ===
        with tab3:
            st.write("**Ce que l'algorithme utilise pour analyser le 'grain' :**")
            st.image(lbp_visu, caption="Visualisation des Textures (LBP Uniforme)", use_container_width=True, clamp=True)
            st.info("L'image LBP semble bruitée, mais c'est normal. Chaque pixel représente un 'code' de texture locale. Les zones saines ont une répartition de codes différente des zones infectées.")

        # Nettoyage du fichier temporaire
        if os.path.exists(temp_path):
            os.remove(temp_path)

    else:
        st.info("👈 Veuillez charger une radiographie pour commencer l'analyse.")
        # Image d'attente
        st.markdown("![Placeholder](https://cdn.pixabay.com/photo/2017/08/10/01/43/medical-2617179_1280.jpg)")