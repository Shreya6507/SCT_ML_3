from flask import Flask, render_template, request, jsonify
from pathlib import Path
from PIL import Image
import io
import numpy as np
import joblib

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / 'models' / 'svm_cat_dog.joblib'
IMAGE_SIZE = (64, 64)

app = Flask(__name__)


def load_model(path=MODEL_PATH):
    if not path.exists():
        return None
    return joblib.load(path)


model = load_model()


def prepare_image(file_storage):
    # Read image file storage and convert to flattened array matching training
    img = Image.open(io.BytesIO(file_storage.read()))
    img = img.convert('RGB')
    img = img.resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    flat = arr.ravel().reshape(1, -1)
    return flat


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not found. Train the model and ensure models/svm_cat_dog.joblib exists.'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    f = request.files['image']
    try:
        x = prepare_image(f)
        proba = model.predict_proba(x)[0]
        pred = int(model.predict(x)[0])
        labels = {0: 'cat', 1: 'dog'}
        return jsonify({
            'prediction': labels.get(pred, str(pred)),
            'probability': float(proba[pred])
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # For local development only. Use a proper WSGI server in production.
    app.run(host='0.0.0.0', port=5000, debug=True)
