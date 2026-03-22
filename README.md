# 🫁 Reconnaissance et Classification d'Objets Médicaux pour l’Aide au Diagnostic

## 📌 Description

Ce projet vise à développer un **système expert de détection et classification de pathologies pulmonaires** à partir d’images médicales (radiographies thoraciques).

L’approche adoptée est une **méthode traditionnelle interprétable** basée sur :
- Extraction de caractéristiques (texture + forme)
- Classification via **SVM (Support Vector Machine)**

📊 Dataset utilisé :  
👉 **Chest X-Ray Images (Pneumonia)**

---

## 🧠 Architecture du système

Voici une vue globale du pipeline :

![Architecture du système](./architecture_pipeline.png)


---

## 🖥️ Aperçu de l’interface

Interface interactive développée avec Streamlit :

![Interface](./interface_app.png)


---

## 🎯 Objectifs

1. Détection des anomalies dans les images
2. Classification (NORMAL / PNEUMONIA)
3. Évaluation des performances (Accuracy, Recall, F1-score)
4. Interface graphique pour le diagnostic

---

## 🧠 Approche Méthodologique

### 🔹 Pipeline

1. **Prétraitement**
   - CLAHE (amélioration contraste)
   - Resize (224x224)

2. **Extraction de caractéristiques**
   - HOG → analyse de la forme
   - LBP → analyse de la texture

3. **Fusion des features**
   - vecteur hybride

4. **Classification**
   - SVM (kernel RBF)

5. **Visualisation**
   - HOG (structure)
   - LBP (texture)

---

## 📁 Structure du projet

```
/data
    /raw
    /processed
    /features

/models
/results
    /metrics
    /figures

/src
    preprocessing.py
    feature_extraction.py
    classification.py
    save_model.py

app.py
split_dataset.py
analyze_data.py
```

---

## ⚙️ Technologies utilisées

- 🐍 Python
- 📊 Scikit-learn (SVM)
- 🧠 OpenCV
- 📈 Seaborn & Matplotlib
- 🌐 Streamlit
- 🔬 Skimage (HOG, LBP)

---

## 🚀 Installation

```bash
git clone https://github.com/ton-username/pneumonia-detection.git
cd pneumonia-detection
```

```bash
pip install -r requirements.txt
```

---

## ▶️ Exécution

### 1. Prétraitement
```bash
python src/preprocessing.py
```

### 2. Extraction des features
```bash
python src/feature_extraction.py
```

### 3. Entraînement + évaluation
```bash
python src/classification.py
```

### 4. Sauvegarde modèle
```bash
python src/save_model.py
```

### 5. Lancer l’interface
```bash
streamlit run app.py
```

---

## 📊 Résultats

- ✔️ Accuracy : ~95%
- ✔️ Recall Pneumonie : ~98%
- ✔️ Modèle interprétable

---

## 📈 Visualisations

- Matrice de confusion
- Courbe ROC
- Visualisation HOG & LBP

---

## ⚠️ Limites

- Dataset limité
- Approche classique (pas Deep Learning)
- Sensible à la qualité des images

---

## 🔮 Perspectives

- Deep Learning (CNN)
- Détection multi-pathologies
- Déploiement cloud
- Amélioration UI/UX

---

## 👨‍🎓 Auteur

**Elmahdi MAHROUK**  
Master Science des Données et Analytique

---

## 📜 Licence

Projet académique
