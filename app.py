from flask import Flask, render_template, request, redirect, url_for, session
from flask import Flask, flash, request, redirect, url_for, render_template
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2 
import tensorflow as tf
from csv import writer
import pandas as pd
from flask_material import Material
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense,Activation,Flatten,Dropout
from keras.layers import Conv2D,MaxPooling2D
from keras.callbacks import ModelCheckpoint
from tensorflow.keras import layers
from sklearn.svm import SVC
from tensorflow import keras
from tensorflow.keras.models import Sequential

import pickle
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder, StandardScaler
UPLOAD_FOLDER = 'static/uploads/'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)



app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Change this to your secret key (can be anything, it's for extra protection)
app.secret_key = '1a2b3c4d5e'


ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'gif','tif'])
class_names = ['Forged', 'Original']
img_height = 224
img_width = 224
def allowed_file(filename):
	return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/',methods=['GET', 'POST'])
def login():
    msg = ''
    # Check if "username" and "password" POST requests exist (user submitted form)
    if request.method == 'POST' and 'username' in request.form and 'password' in request.form:
        # Create variables for easy access
        username = request.form['username']
        password = request.form['password']
        
                # If account exists in accounts table in out database
        if username=="raksha" and password=="password":
            # Create session data, we can access this data in other routes
            # Redirect to home page
            return render_template('index.html')
        else:
            # Account doesnt exist or username/password incorrect
            msg = 'Incorrect username/password!'
    return render_template('login.html', msg=msg)

@app.route('/home')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/home1')
def home1():
    return render_template('service.html')

@app.route('/prediction', methods=['POST'])
def prediction():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        flash('No image selected')
        return redirect(request.url)
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Generate ELA Image
        ela_path = generate_ela_image(filepath)

        # --- Model Prediction ---
        model = Sequential([
            tf.keras.layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
            tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(2)
        ])
        model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
        model.load_weights("Image_forgery.h5")

        img = keras.preprocessing.image.load_img(filepath, target_size=(img_height, img_width))
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])

        class_label = "Original" if np.argmax(score) == 1 else "Forged"
        confidence = 100 * np.max(score)

        # --- Probability Bar Plot ---
        plt.figure(figsize=(4,3))
        plt.bar(class_names, score.numpy())
        plt.title("Classification Confidence")
        plt.ylabel("Probability")
        plt.tight_layout()
        plot_filename = 'static/uploads/prob_' + filename + '.png'
        plt.savefig(plot_filename)
        plt.close()

        return render_template('service.html',
                               aclass=class_label,
                               ascore=round(confidence,2),
                               filename=filename,
                               ela_filename=os.path.basename(ela_path),
                               prob_plot=os.path.basename(plot_filename))
def compute_ela_cv(path, quality):
    temp_filename = 'temp_file_name.jpg'
    SCALE = 15
    orig_img = cv2.imread(path)
    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    
    cv2.imwrite(temp_filename, orig_img, [cv2.IMWRITE_JPEG_QUALITY, quality])

    # read compressed image
    compressed_img = cv2.imread(temp_filename)

    # get absolute difference between img1 and img2 and multiply by scale
    diff = SCALE * cv2.absdiff(orig_img, compressed_img)
    return diff


def convert_to_ela_image(path, quality):
    temp_filename = 'temp_file_name.jpg'
    ela_filename = 'temp_ela.png'
    image = Image.open(path).convert('RGB')
    image.save(temp_filename, 'JPEG', quality = quality)
    temp_image = Image.open(temp_filename)

    ela_image = ImageChops.difference(image, temp_image)

    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1

    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    
    return ela_image

from PIL import Image, ImageChops, ImageEnhance

def generate_ela_image(path, quality=90):
    """Generate and save the ELA image."""
    ela_filename = os.path.join('static/uploads/', 'ela_' + os.path.basename(path))
    
    original = Image.open(path).convert('RGB')
    temp_filename = 'temp_ela.jpg'
    original.save(temp_filename, 'JPEG', quality=quality)
    compressed = Image.open(temp_filename)
    
    ela_image = ImageChops.difference(original, compressed)
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1
    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    ela_image.save(ela_filename)
    
    return ela_filename

def get_plot(path):
    # orig = cv2.imread(path)
    # orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB) / 255.0
    # init_val = 100
    # columns = 3
    # rows = 3

    # fig=plt.figure(figsize=(15, 10))
    # for i in range(1, columns*rows +1):
    #     quality=init_val - (i-1) * 3
    #     img = compute_ela_cv(path=path, quality=quality)
    #     if i == 1:
    #         img = orig.copy()
    #     ax = fig.add_subplot(rows, columns, i) 
    #     ax.title.set_text(f'q: {quality}')
    #     plt.imshow(img)
    return 0
        

@app.route('/segmentation')
def segmentation():
    print("calling")
    return render_template('preview.html')




# @app.route('/upload_image', methods=['GET', 'POST'])
# def upload_image():
#     # Upload File Form: Create an instance for the Upload File Form
#     # if request.method == 'POST':
    #     input_data = request.form.to_dict()
        
    #     # Convert input data to appropriate types
    #     for key in input_data:
    #         input_data[key] = [input_data[key]]
        
    #     # Preprocess the input data
    #     processed_data = preprocess_input(input_data)
        
    #     # Make prediction
    #     prediction = model.predict(processed_data)
        
        # return render_template('index-flat.html')

    # return render_template('index-flat.html')  # Ensure to always pass the form object





@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)
