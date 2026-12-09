# Lung Cancer Medical Image Classification

A web app that classifies lung and colon histopathology images into five classes using an EfficientNetB3 deep learning model, served by a Flask API and a React frontend.

> **Disclaimer:** This is an educational prototype. It is **not a medical device** and must not be used for diagnosis or any clinical decision. Predictions are for demonstration only and are not a medical diagnosis.

## Features

- Upload an image by drag and drop or file picker, or capture one with the device camera
- Live preview of the selected image
- Classification into 5 classes (3 malignant, 2 normal), with a normal / malignant verdict
- Confidence score and per-class probability bars for every prediction
- Health check of the API when the page loads
- REST API (`/api/predict`, `/api/health`) usable independently of the frontend
- Dockerfiles for both services and Kubernetes manifests

The user interface is in French.

## Screenshots

Screenshots were taken from the running app, using images from the dataset's Test Set. The results shown are exactly what the model returned.

| | |
|---|---|
| ![Home screen](docs/images/app-home.png) | ![Image selected](docs/images/app-image-selected.png) |
| **Upload screen.** Drop or select an image to start. | **Image selected.** Preview before running the analysis. |
| ![Malignant prediction](docs/images/app-prediction.png) | ![Normal prediction](docs/images/app-prediction-normal.png) |
| **Malignant result.** Predicted class, confidence, per-class probabilities and recommendation. | **Normal result.** Same view with the green "normal tissue" treatment. |

*Predictions are for demonstration and are not a medical diagnosis.*

## Dataset samples

One example per class, taken from the Test Set folder (`backend/data/lung_colon_image_set/Test Set`) and resized to 600 px. The dataset itself is not included in this repository.

| Lung adenocarcinoma | Lung squamous cell carcinoma | Lung normal | Colon adenocarcinoma | Colon normal |
|:---:|:---:|:---:|:---:|:---:|
| <img src="docs/images/samples/lung-adenocarcinoma.jpg" width="170"> | <img src="docs/images/samples/lung-squamous-cell-carcinoma.jpg" width="170"> | <img src="docs/images/samples/lung-normal.jpg" width="170"> | <img src="docs/images/samples/colon-adenocarcinoma.jpg" width="170"> | <img src="docs/images/samples/colon-normal.jpg" width="170"> |
| `lung_aca` | `lung_scc` | `lung_n` | `colon_aca` | `colon_n` |

## Evaluation

![Confusion matrix](docs/images/results.png)

Confusion matrix of `backend/lung_model_ultrafast.h5` on the 2,499 images of the `Test Set` folder, computed with the data loading used in `train.py` (raw 0–255 pixels, resized to 299×299). Overall accuracy on that folder is 92.8%. The most frequent error is lung adenocarcinoma predicted as lung squamous cell carcinoma (101 of 500 images).

## Architecture

```
 Browser ──► React frontend (:3000) ──► Flask API (:5001) ──► EfficientNetB3 model (.h5)
              upload + results UI        POST /api/predict      5-class softmax output
                                         GET  /api/health
```

**Model** (`backend/train.py`, confirmed against the saved `.h5`):

- Input: 299 × 299 × 3 RGB image, raw pixel values in [0, 255] (EfficientNet includes its own preprocessing)
- Backbone: EfficientNetB3 pre-trained on ImageNet
- Head: GlobalAveragePooling2D → BatchNormalization → Dropout(0.4) → Dense(256, ReLU) → Dropout(0.3) → Dense(5, softmax)
- Training: phase 1 trains the head with the backbone frozen (up to 10 epochs, Adam 1e-3); phase 2 fine-tunes the top 60 backbone layers (up to 20 epochs, Adam 1e-5); early stopping and learning-rate reduction on plateau; augmentation with flips, rotation, zoom and brightness

**Classes** (in output order):

| Index | Class | Meaning | Category |
|---|---|---|---|
| 0 | `colon_aca` | Colon adenocarcinoma | malignant |
| 1 | `colon_n` | Colon normal | normal |
| 2 | `lung_aca` | Lung adenocarcinoma | malignant |
| 3 | `lung_n` | Lung normal | normal |
| 4 | `lung_scc` | Lung squamous cell carcinoma | malignant |

**API** (`backend/app.py`, port 5001, CORS enabled):

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/predict` | Send an image as multipart field `image`, or as JSON `{"image": "data:...;base64,..."}`. Returns `prediction`, `category` (`normal` or `malignant`), `confidence` (percent) and `all_probabilities`. |
| `GET` | `/api/health` | Returns `status` and whether the model is loaded. |

```bash
curl -F "image=@docs/images/samples/lung-normal.jpg" http://localhost:5001/api/predict
```

## Tech stack

- **Model:** TensorFlow / Keras (EfficientNetB3), NumPy, Pillow
- **Backend:** Python, Flask, Flask-CORS
- **Frontend:** React 19, Create React App (`react-scripts` 5), lucide-react
- **Packaging and deployment:** Docker, Kubernetes

## Run locally

Requirements: Python 3.9+ (the backend Dockerfile uses 3.9; the app was run here on 3.11 with TensorFlow 2.16.2) and Node.js 18+.

```bash
# Backend, serves http://localhost:5001
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py
```

```bash
# Frontend, serves http://localhost:3000
cd frontend
npm install
npm start
```

The frontend calls the API at `http://localhost:5001/api` (set as `API_URL` in `frontend/src/components/LungCancerDetector.js`). The trained model `backend/lung_model_ultrafast.h5` is included in the repository.

## Run with Docker

Each service has its own Dockerfile (there is no `docker-compose.yml`).

```bash
docker build -t lung-backend ./backend
docker build -t lung-frontend ./frontend

docker run -p 5001:5001 lung-backend    # the Flask app listens on 5001
docker run -p 3000:3000 lung-frontend   # static build served with `serve`
```

Then open http://localhost:3000.

## Deploy on Kubernetes

The `k8s/` folder contains one Deployment and one Service per component:

| File | Resource |
|---|---|
| `backend-deployment.yaml` | 1 replica of `gcr.io/YOUR_PROJECT_ID/lung-backend:latest`, container port 5000 |
| `backend-service.yaml` | `ClusterIP` service `backend-service`, port 5000 |
| `frontend-deployment.yaml` | 1 replica of `gcr.io/YOUR_PROJECT_ID/lung-frontend:latest`, container port 3000 |
| `frontend-service.yaml` | `LoadBalancer` service `frontend-service`, port 80 → 3000 |

```bash
# 1. Build and push the images to your registry
docker build -t gcr.io/<your-project-id>/lung-backend:latest ./backend
docker build -t gcr.io/<your-project-id>/lung-frontend:latest ./frontend
docker push gcr.io/<your-project-id>/lung-backend:latest
docker push gcr.io/<your-project-id>/lung-frontend:latest

# 2. Replace YOUR_PROJECT_ID in k8s/backend-deployment.yaml and k8s/frontend-deployment.yaml

# 3. Deploy
kubectl apply -f k8s/
kubectl get service frontend-service    # wait for an external IP
```

**Known limitations of the current manifests:**

- The backend Deployment and Service use port 5000, but `app.py` listens on port 5001.
- The frontend has the API URL hard-coded to `http://localhost:5001/api`, which only works when the backend runs on the same machine as the browser. Reaching the backend from a cluster needs an API URL or reverse proxy that is reachable from the user's browser.

## Project structure

```
.
├── backend/
│   ├── app.py                    # Flask API (/api/predict, /api/health)
│   ├── train.py                  # EfficientNetB3 training script
│   ├── test_model.py             # Test-set evaluation script
│   ├── lung_model_ultrafast.h5   # Trained model
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.js
│   │   └── components/LungCancerDetector.js   # Upload + results UI
│   ├── public/
│   ├── package.json
│   └── Dockerfile
├── k8s/                          # Kubernetes Deployments and Services
├── docs/
│   └── images/                   # Screenshots, confusion matrix, dataset samples
└── README.md
```

The training data (`backend/data/lung_colon_image_set/`, with `Train and Validation Set` and `Test Set` folders) is not stored in the repository.
