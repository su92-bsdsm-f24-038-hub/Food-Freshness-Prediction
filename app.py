from flask import Flask, request, render_template, jsonify
import numpy as np
import cv2
import os
from tensorflow import keras
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Model configuration
MODEL_PATH = 'food_freshness_model.h5'
IMG_SIZE = 128  # Changed from 224 to match the new lighter model
CLASS_NAMES = ['Fresh', 'Rotten']

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained model
try:
    model = keras.models.load_model(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    """Preprocess image for prediction"""
    try:
        # Read and preprocess image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        return img
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None


def predict_freshness(image_path):
    """Predict if food is fresh or rotten"""
    if model is None:
        return None, None, "Model not loaded"
    
    # Preprocess image
    img = preprocess_image(image_path)
    if img is None:
        return None, None, "Error preprocessing image"
    
    try:
        # Make prediction
        prediction = model.predict(img, verbose=0)[0][0]
        
        # Determine result
        if prediction > 0.5:
            result = 'Rotten'
            confidence = float(prediction)
        else:
            result = 'Fresh'
            confidence = float(1 - prediction)
        
        return result, confidence, None
    except Exception as e:
        return None, None, f"Prediction error: {str(e)}"


@app.route('/')
def index():
    """Render the home page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    # Check if file is in request
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    # Check if file is selected
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Check if file is allowed
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload JPG, JPEG, or PNG'}), 400
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        result, confidence, error = predict_freshness(filepath)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        if error:
            return jsonify({'error': error}), 500
        
        # Return result
        return jsonify({
            'prediction': result,
            'confidence': f"{confidence:.2%}",
            'confidence_value': confidence
        })
    
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })


if __name__ == '__main__':
    if model is None:
        print("\n" + "="*60)
        print("WARNING: Model not found!")
        print(f"Please train the model first and save it as '{MODEL_PATH}'")
        print("Run the Jupyter notebook 'food_freshness_training.ipynb'")
        print("="*60 + "\n")
    else:
        print("\n" + "="*60)
        print("Food Freshness Detection API is running!")
        print("Open http://127.0.0.1:5000 in your browser")
        print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
