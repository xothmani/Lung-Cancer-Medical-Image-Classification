import './LungCancerDetector.css';
import { useState, useEffect } from 'react';
import { Upload, Camera, Loader, AlertCircle, CheckCircle, X } from 'lucide-react';

export default function LungCancerDetector() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [showResults, setShowResults] = useState(false);

  // API URL - à modifier selon votre configuration
  const API_URL = 'http://localhost:5001/api';

  // Fonction pour vérifier l'état de l'API
  useEffect(() => {
    const checkApiStatus = async () => {
      try {
        const response = await fetch(`${API_URL}/health`);
        if (!response.ok) {
          setError("L'API n'est pas disponible. Veuillez démarrer le serveur backend.");
        }
      } catch (err) {
        setError("Impossible de se connecter à l'API. Assurez-vous que le serveur backend est en cours d'exécution.");
      }
    };
    
    checkApiStatus();
  }, []);

  // Gérer la sélection de fichier
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    handleFile(file);
  };
  
  // Gérer le glisser-déposer
  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };
  
  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  // Traiter le fichier sélectionné
  const handleFile = (file) => {
    if (file && file.type.startsWith('image/')) {
      setSelectedImage(file);
      setPreview(URL.createObjectURL(file));
      setPrediction(null);
      setShowResults(false);
      setError(null);
    } else {
      setError("Veuillez sélectionner une image valide");
    }
  };

  // Fonction pour prendre une photo avec la caméra
  const handleCameraCapture = () => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'image/*';
    input.capture = 'environment';
    input.click();
    
    input.onchange = (e) => {
      handleFileChange(e);
    };
  };

  // Envoyer l'image pour prédiction
  const handleSubmit = async () => {
    if (!selectedImage) {
      setError("Veuillez sélectionner une image");
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const base64Image = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.readAsDataURL(selectedImage);
        reader.onloadend = () => resolve(reader.result);
        reader.onerror = reject;
      });

      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Image }),
      });

      if (!response.ok) {
        throw new Error(`Erreur: ${response.status}`);
      }

      const result = await response.json();
      setPrediction(result);
      setShowResults(true);
    } catch (err) {
      console.error("Erreur lors de la prédiction:", err);
      setError(`Erreur lors de la prédiction: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  // Réinitialiser tout
  const handleReset = () => {
    setSelectedImage(null);
    setPreview(null);
    setPrediction(null);
    setError(null);
    setShowResults(false);
  };

  // Obtenir la classe CSS en fonction du résultat
  const getResultClass = () => {
    if (!prediction) return "result-gray";
    return prediction.category === "normal" ? "result-green" : "result-red";
  };

  // Obtenir l'icône en fonction du résultat
  const getResultIcon = () => {
    if (!prediction) return null;
    return prediction.category === "normal"
      ? <CheckCircle className="icon-green" />
      : <AlertCircle className="icon-red" />;
  };

  // Obtenir la classe pour la barre de progression
  const getProgressBarClass = (displayName) => {
    const normalNames = ["Côlon Normal", "Poumon Normal"];
    return normalNames.includes(displayName) ? "progress-bar-green" : "progress-bar-red";
  };

  return (
    <div className="app-container">
      <div className="app-card">
        {/* En-tête */}
        <div className="header">
          <h1 className="header-title">Détecteur de Cancer du Poumon</h1>
          <p className="header-subtitle">
            Téléchargez une image pulmonaire pour analyser la présence potentielle de cancer
          </p>
        </div>

        <div className="main-content">
          {error && (
            <div className="error-alert">
              <AlertCircle className="error-icon" />
              <span>{error}</span>
              <button 
                className="close-button" 
                onClick={() => setError(null)}
              >
                <X className="close-icon" />
              </button>
            </div>
          )}

          <div className="two-column-grid">
            {/* Section de téléchargement d'image */}
            <div className="column-content">
              <h2 className="section-title">Télécharger une Image</h2>
              
              {/* Zone de glisser-déposer */}
              <div 
                className={`dropzone ${dragActive ? 'dropzone-active' : ''}`}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
                onClick={() => document.getElementById('file-upload').click()}
              >
                <input
                  id="file-upload"
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden-input"
                />
                <Upload className="upload-icon" />
                <p className="dropzone-text">Glissez une image ou cliquez pour télécharger</p>
                <p className="dropzone-subtext">JPG, PNG, etc.</p>
              </div>
              
              {/* Boutons d'action */}
              <div className="button-group">
                <button 
                  onClick={handleCameraCapture}
                  className="button-secondary"
                >
                  <Camera className="button-icon" />
                  Prendre une photo
                </button>
                
                <button 
                  onClick={handleReset}
                  className="button-secondary"
                >
                  Réinitialiser
                </button>
              </div>
              
              {/* Bouton d'analyse */}
              <button
                onClick={handleSubmit}
                disabled={!selectedImage || isLoading}
                className={`button-primary ${!selectedImage || isLoading ? 'button-disabled' : ''}`}
              >
                {isLoading ? (
                  <span className="button-content">
                    <Loader className="spinner" />
                    Analyse en cours...
                  </span>
                ) : (
                  'Analyser l\'image'
                )}
              </button>
            </div>
            
            {/* Section d'aperçu et résultats */}
            <div className="column-content">
              {/* Aperçu de l'image */}
              <h2 className="section-title">Aperçu</h2>
              <div className="preview-container">
                {preview ? (
                  <img 
                    src={preview} 
                    alt="Aperçu" 
                    className="preview-image"
                  />
                ) : (
                  <p className="no-preview-text">Aucune image sélectionnée</p>
                )}
              </div>
              
              {/* Résultats */}
              {showResults && prediction && (
                <div className={`result-container ${getResultClass()}`}>
                  <div className="result-header">
                    {getResultIcon()}
                    <div className="result-title-container">
                      <h3 className="result-title">
                        {prediction.category === "normal" ? "Tissu normal détecté" : "Tissu cancéreux détecté"}
                      </h3>
                      <p className="result-subtitle">{prediction.prediction}</p>
                      <p className="result-confidence">
                        Confiance: {prediction.confidence.toFixed(1)}%
                      </p>
                    </div>
                  </div>
                  
                  {/* Probabilités pour chaque classe */}
                  <div className="probabilities-container">
                    <h4 className="probabilities-title">Probabilités détaillées:</h4>
                    {Object.entries(prediction.all_probabilities).map(([displayName, prob]) => (
                      <div key={displayName} className="probability-item">
                        <div className="probability-label">{displayName}:</div>
                        <div className="progress-container">
                          <div className="progress-bg">
                            <div
                              className={getProgressBarClass(displayName)}
                              style={{ width: `${prob}%` }}
                            ></div>
                          </div>
                        </div>
                        <div className="probability-value">{prob.toFixed(1)}%</div>
                      </div>
                    ))}
                  </div>
                  
                  {/* Recommandation */}
                  <div className="recommendation-container">
                    <p className="recommendation-title">Recommandation:</p>
                    {prediction.category === "malignant" ? (
                      <p className="recommendation-text recommendation-red">Consultez immédiatement un médecin. Cette analyse suggère la présence d'un tissu cancéreux ({prediction.prediction}).</p>
                    ) : (
                      <p className="recommendation-text recommendation-green">Aucune anomalie significative détectée. Continuez les examens réguliers de dépistage.</p>
                    )}
                  </div>
                  <div className="disclaimer">
                    Note: Cet outil ne remplace pas l'avis d'un professionnel de santé. Consultez toujours un médecin pour un diagnostic précis.
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
        
        {/* Pied de page */}
        <div className="footer">
          Système de détection de cancer du poumon basé sur l'intelligence artificielle. Ne remplace pas un diagnostic médical professionnel.
        </div>
      </div>
    </div>
  );
}