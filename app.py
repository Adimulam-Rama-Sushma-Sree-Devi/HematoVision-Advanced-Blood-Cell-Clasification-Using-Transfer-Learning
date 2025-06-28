# =============================================================================
# 4. APPLICATION BUILDING
# =============================================================================

# BUILD PYTHON CODE
print("Building Flask Web Application...")

from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
import cv2
import os
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained model
print("Loading trained model...")
try:
    model = tf.keras.models.load_model('Blood Cell.h5')
    print("✅ Model loaded successfully!")
except:
    print("❌ Error: Model file 'Blood Cell.h5' not found!")
    print("Please run the model training notebook first.")

# Define class names (same order as training)
class_names = ['EOSINOPHIL', 'LYMPHOCYTE', 'MONOCYTE', 'NEUTROPHIL']

def allowed_file(filename):
    """Check if uploaded file has allowed extension"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def prepare_image(image_path):
    """Prepare image for model prediction"""
    try:
        # Read and preprocess image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        img = cv2.resize(img, (150,150))  # Resize to model input size
        img = img.astype('float32') / 255.0  # Normalize to [0,1]
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        return img
    except Exception as e:
        print(f"Error preparing image: {e}")
        return None

@app.route('/')
def home():
    """Home page - Image upload interface"""
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    
    # Check if file was uploaded
    if 'file' not in request.files:
        return redirect(url_for('home'))
    
    file = request.files['file']
    
    # Check if file was selected and has valid extension
    if file.filename == '' or not allowed_file(file.filename):
        return redirect(url_for('home'))
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        # Add timestamp to avoid filename conflicts
        import time
        timestamp = str(int(time.time()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Prepare image for prediction
        processed_img = prepare_image(filepath)
        
        if processed_img is None:
            return redirect(url_for('home'))
        
        # Make prediction
        predictions = model.predict(processed_img)
        
        # Get results
        predicted_class_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_index]
        confidence = predictions[0][predicted_class_index] * 100
        
        # Prepare result data
        result = {
            'predicted_class': predicted_class,
            'confidence': f"{confidence:.2f}%",
            'image_path': f"uploads/{filename}",
            'all_predictions': {}
        }
        
        # Add all class probabilities
        for i, class_name in enumerate(class_names):
            result['all_predictions'][class_name] = predictions[0][i] * 100
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return redirect(url_for('home'))

# RUN THE WEB APPLICATION
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("RUNNING THE WEB APPLICATION")
    print("=" * 50)
    print("🚀 Starting Flask server...")
    print("📱 Access the app at: http://localhost:5000")
    print("🔬 Upload blood cell images for classification")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)