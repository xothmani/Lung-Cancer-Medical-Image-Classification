# app.py - Backend Flask pour le modèle de détection de cancer du poumon
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)
CORS(app)  # Permet les requêtes cross-origin depuis le frontend React

# Charger le modèle préentraîné
MODEL_PATH = 'lung_model_ultrafast.h5'  # Chemin vers votre modèle entraîné
model = None

# Must match the order used during training (alphabetical, as inferred by image_dataset_from_directory)
CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]

# "normal" classes get green UI treatment; all others are malignant → red
NORMAL_CLASSES = {"colon_n", "lung_n"}

CLASS_DISPLAY = {
    "colon_aca": "Colon Adenocarcinoma (Malin)",
    "colon_n":   "Côlon Normal",
    "lung_aca":  "Adénocarcinome Pulmonaire (Malin)",
    "lung_n":    "Poumon Normal",
    "lung_scc":  "Carcinome Épidermoïde Pulmonaire (Malin)",
}

def load_model():
    global model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Modèle chargé avec succès!")
        return True
    except Exception as e:
        print(f"Erreur lors du chargement du modèle: {e}")
        return False

# Prétraitement de l'image
def preprocess_image(image_bytes):
    try:
        # Convert to RGB so RGBA/grayscale images don't crash
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # Redimensionner à la taille attendue par le modèle (299x299 pour EfficientNetB3)
        image = image.resize((299, 299))

        # EfficientNetB3 has its own internal preprocessing — pass raw [0, 255] values
        image_array = np.array(image, dtype=np.float32)

        # Ajouter une dimension pour le batch
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    except Exception as e:
        print(f"Erreur lors du prétraitement de l'image: {e}")
        return None

@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        if not load_model():
            return jsonify({'error': 'Modèle non disponible'}), 500
    
    if 'image' not in request.files:
        # Vérifier si l'image est envoyée en base64
        if 'image' in request.json:
            try:
                # Décoder le base64
                image_data = base64.b64decode(request.json['image'].split(',')[1])
            except:
                return jsonify({'error': 'Format d\'image invalide'}), 400
        else:
            return jsonify({'error': 'Aucune image fournie'}), 400
    else:
        # Obtenir l'image depuis les fichiers
        image_file = request.files['image']
        image_data = image_file.read()
    
    # Prétraiter l'image
    processed_image = preprocess_image(image_data)
    if processed_image is None:
        return jsonify({'error': 'Erreur lors du traitement de l\'image'}), 500
    
    # Faire la prédiction
    try:
        predictions = model.predict(processed_image)
        predicted_class_index = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_index]
        confidence = float(predictions[0][predicted_class_index]) * 100

        # Préparer toutes les probabilités pour affichage
        all_probabilities = {
            CLASS_DISPLAY[CLASS_NAMES[i]]: float(predictions[0][i]) * 100
            for i in range(len(CLASS_NAMES))
        }

        return jsonify({
            'prediction': CLASS_DISPLAY[predicted_class],
            'category': 'normal' if predicted_class in NORMAL_CLASSES else 'malignant',
            'confidence': confidence,
            'all_probabilities': all_probabilities
        })
    except Exception as e:
        print(f"Erreur lors de la prédiction: {e}")
        return jsonify({'error': f'Erreur lors de la prédiction: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'API opérationnelle', 'model_loaded': model is not None})

if __name__ == '__main__':
    # Charger le modèle au démarrage
    load_model()
    # Démarrer le serveur Flask
    app.run(host='0.0.0.0', port=5001, debug=True)