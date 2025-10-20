from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
import speech_recognition as sr
from pydub import AudioSegment
import os
import re
from collections import deque
from pymongo import MongoClient
from datetime import datetime
from urllib.parse import quote_plus
from flask_mail import Mail, Message
import requests
import json
from oauthlib.oauth2 import WebApplicationClient
import secrets
from dotenv import load_dotenv
from better_profanity import profanity
import boto3
from botocore.exceptions import ClientError
import tempfile

# ---------------- Load environment variables ----------------
load_dotenv()

MONGO_USERNAME = os.getenv("MONGO_USERNAME")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
MAIL_USERNAME = os.getenv("MAIL_USERNAME")
MAIL_PASSWORD = os.getenv("MAIL_PASSWORD")
MAIL_DEFAULT_SENDER = os.getenv("MAIL_DEFAULT_SENDER")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")  # Add to your .env file
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "verbal-abuse-models-bucket")

# Initialize profanity filter
profanity.load_censor_words()

# ---------------- Fix: Allow OAuth over HTTP during local development ----------------
os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

app = Flask(__name__)
# Generate a secure secret key automatically
SECRET_FILE = "secret_key.txt"
if os.path.exists(SECRET_FILE):
    with open(SECRET_FILE, "r") as f:
        app.secret_key = f.read().strip()
else:
    # Fallback in case file is missing (very rare)
    import secrets
    key = secrets.token_hex(32)
    with open(SECRET_FILE, "w") as f:
        f.write(key)
    app.secret_key = key

# ---------------- Google OAuth Configuration ----------------
GOOGLE_DISCOVERY_URL = "https://accounts.google.com/.well-known/openid-configuration"
client = WebApplicationClient(GOOGLE_CLIENT_ID)

# ---------------- S3 Model Loading Functions ----------------
def download_from_s3(bucket_name, s3_key, local_path):
    """Download a file from S3 to local path"""
    try:
        s3_client = boto3.client('s3', region_name=AWS_REGION)
        s3_client.download_file(bucket_name, s3_key, local_path)
        print(f"✓ Downloaded {s3_key} from S3")
        return True
    except ClientError as e:
        print(f"✗ Error downloading {s3_key} from S3: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error downloading {s3_key}: {e}")
        return False

def load_model_from_s3():
    """Load TensorFlow model and pickle files from S3"""
    print("Loading model and tokenizer from S3...")
    
    # Create temporary directory for model files
    temp_dir = tempfile.mkdtemp()
    
    model_local_path = os.path.join(temp_dir, 'hate_speech_model.h5')
    tokenizer_local_path = os.path.join(temp_dir, 'tokenizer.pickle')
    max_length_local_path = os.path.join(temp_dir, 'max_length.pickle')
    
    try:
        # Download model file
        if not download_from_s3(S3_BUCKET_NAME, 'hate_speech_model.h5', model_local_path):
            raise Exception("Failed to download model from S3")
        
        # Download tokenizer
        if not download_from_s3(S3_BUCKET_NAME, 'tokenizer.pickle', tokenizer_local_path):
            raise Exception("Failed to download tokenizer from S3")
        
        # Download max_length
        if not download_from_s3(S3_BUCKET_NAME, 'max_length.pickle', max_length_local_path):
            raise Exception("Failed to download max_length from S3")
        
        # Load the model
        loaded_model = tf.keras.models.load_model(model_local_path)
        print("✓ Model loaded successfully from S3")
        
        # Load tokenizer
        with open(tokenizer_local_path, 'rb') as handle:
            loaded_tokenizer = pickle.load(handle)
        print("✓ Tokenizer loaded successfully from S3")
        
        # Load max_length
        with open(max_length_local_path, 'rb') as handle:
            loaded_max_length = pickle.load(handle)
        print("✓ Max length loaded successfully from S3")
        
        return loaded_model, loaded_tokenizer, loaded_max_length
        
    except Exception as e:
        print(f"✗ Error loading model from S3: {e}")
        raise
    finally:
        # Clean up temporary files
        try:
            if os.path.exists(model_local_path):
                os.remove(model_local_path)
            if os.path.exists(tokenizer_local_path):
                os.remove(tokenizer_local_path)
            if os.path.exists(max_length_local_path):
                os.remove(max_length_local_path)
            os.rmdir(temp_dir)
        except Exception as e:
            print(f"Warning: Could not clean up temporary files: {e}")

# ---------------- Model and Tokenizer ----------------
try:
    model, tokenizer, max_length = load_model_from_s3()
except Exception as e:
    print(f"CRITICAL ERROR: Could not load model from S3: {e}")
    print("Application will not function properly without the model!")
    # Set to None to handle gracefully in routes
    model = None
    tokenizer = None
    max_length = None

# ---------------- Preprocessing ----------------
def preprocess_text(text):
    """
    Improved preprocessing matching the training preprocessing.
    Preserves context for better hate speech detection.
    """
    text = str(text).lower()
    
    # Mark URLs
    text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text, flags=re.MULTILINE)
    
    # Keep mentions and hashtags content (remove @ and # symbols only)
    text = re.sub(r'@(\w+)', r'\1', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Keep meaningful punctuation
    text = re.sub(r'[^\w\s!?]', ' ', text)
    text = re.sub(r'!+', ' ! ', text)
    text = re.sub(r'\?+', ' ? ', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# ---------------- Profanity Detection Function ----------------
def check_profanity(text):
    """
    Check if text contains profanity and return details
    Returns: dict with 'contains_profanity', 'censored_text', and 'profanity_words'
    """
    contains_profanity = profanity.contains_profanity(text)
    censored_text = profanity.censor(text)
    
    # Get list of profane words found
    profanity_words = []
    if contains_profanity:
        words = text.split()
        for word in words:
            if profanity.contains_profanity(word):
                profanity_words.append(word)
    
    return {
        'contains_profanity': contains_profanity,
        'censored_text': censored_text,
        'profanity_words': list(set(profanity_words))  # Remove duplicates
    }

# ---------------- MongoDB Connection ----------------
client_mongo = None
username = quote_plus(MONGO_USERNAME)
password = quote_plus(MONGO_PASSWORD)

print("Attempting MongoDB connection...")
mongo_uri = f"mongodb+srv://{username}:{password}@hatespeechcluster.zsjnv27.mongodb.net/?retryWrites=true&w=majority&tls=true&tlsAllowInvalidCertificates=true"
try:
    client_mongo = MongoClient(
        mongo_uri,
        serverSelectionTimeoutMS=30000,
        connectTimeoutMS=30000,
        socketTimeoutMS=30000
    )
    client_mongo.admin.command('ping')
    print("✓ MongoDB connection successful!")
except Exception as e:
    print(f"✗ MongoDB connection failed: {type(e).__name__}")
    print(f"   Error details: {str(e)}")
    client_mongo = None

if client_mongo is not None:
    db = client_mongo['hate_speech_db']
    collection = db['predictions']
    contact_collection = db['contacts']
    users_collection = db['users']
    print("✓ All collections initialized successfully")
else:
    db = None
    collection = None
    contact_collection = None
    users_collection = None
    print("✗ Collections not initialized - MongoDB connection failed")

# ---------------- In-Memory History ----------------
prediction_history = deque(maxlen=5)

# ---------------- Serialization ----------------
def serialize_prediction(pred):
    return {
        'text': pred['text'],
        'result': pred['result'],
        'confidence': pred.get('confidence', 0),
        'type': pred.get('type', 'text'),
        'contains_profanity': pred.get('contains_profanity', False),
        'censored_text': pred.get('censored_text', ''),
        'profanity_words': pred.get('profanity_words', []),
        'timestamp': pred['timestamp'].strftime("%Y-%m-%d %H:%M:%S") if isinstance(pred.get('timestamp'), datetime) else str(pred.get('timestamp')),
        '_id': str(pred.get('_id', ''))
    }

# ---------------- Flask-Mail ----------------
app.config.update(
    MAIL_SERVER='smtp.gmail.com',
    MAIL_PORT=587,
    MAIL_USE_TLS=True,
    MAIL_USERNAME=MAIL_USERNAME,
    MAIL_PASSWORD=MAIL_PASSWORD,
    MAIL_DEFAULT_SENDER=('Verbal Abuse Analysis', MAIL_DEFAULT_SENDER)
)
mail = Mail(app)

# ---------------- Global user context for Navbar ----------------
@app.context_processor
def inject_user():
    return dict(
        user=session.get('user'),
        skip_login=session.get('skip_login', False)
    )

# ---------------- Login Restriction ----------------
@app.before_request
def require_login():
    public_routes = ['home', 'google_login', 'callback', 'static', 'logout', 'skip_login']
    is_authenticated = 'user' in session or session.get('skip_login') == True
    if request.endpoint in public_routes or is_authenticated:
        return None
    session['show_login_modal'] = True
    return redirect(url_for('home'))

# ---------------- Google OAuth Routes ----------------
@app.route('/login')
def google_login():
    google_provider_cfg = requests.get(GOOGLE_DISCOVERY_URL).json()
    authorization_endpoint = google_provider_cfg["authorization_endpoint"]
    redirect_uri = url_for('callback', _external=True)
    request_uri = client.prepare_request_uri(
        authorization_endpoint,
        redirect_uri=redirect_uri,
        scope=["openid", "email", "profile"],
    )
    return redirect(request_uri)

@app.route('/login/callback')
def callback():
    if client_mongo is None:
        return jsonify({"error": "Database connection unavailable"}), 500
    if users_collection is None:
        return jsonify({"error": "Users collection not initialized"}), 500
    try:
        code = request.args.get("code")
        if not code:
            error = request.args.get("error")
            return f"OAuth Error: {error}", 400
        google_provider_cfg = requests.get(GOOGLE_DISCOVERY_URL).json()
        token_endpoint = google_provider_cfg["token_endpoint"]
        redirect_url = url_for('callback', _external=True)
        token_url, headers, body = client.prepare_token_request(
            token_endpoint,
            authorization_response=request.url,
            redirect_url=redirect_url,
            code=code
        )
        token_response = requests.post(
            token_url,
            headers=headers,
            data=body,
            auth=(GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET),
        )
        client.parse_request_body_response(json.dumps(token_response.json()))
        userinfo_endpoint = google_provider_cfg["userinfo_endpoint"]
        uri, headers, body = client.add_token(userinfo_endpoint)
        userinfo_response = requests.get(uri, headers=headers, data=body)
        userinfo = userinfo_response.json()
        user_data = {
            "name": userinfo["name"],
            "email": userinfo["email"],
            "picture": userinfo.get("picture"),
            "last_login": datetime.now()
        }
        session['user'] = user_data
        session.pop('skip_login', None)
        session.pop('show_login_modal', None)

        existing_user = users_collection.find_one({"email": user_data["email"]})
        if not existing_user:
            users_collection.insert_one(user_data.copy())
        else:
            users_collection.update_one(
                {"email": user_data["email"]},
                {"$set": {"last_login": datetime.now()}}
            )
        return redirect(url_for('home'))
    except Exception as e:
        print(f"OAuth callback error: {e}")
        return jsonify({"error": f"Authentication failed: {str(e)}"}), 500

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

# ---------------- Routes ----------------
@app.route('/')
def home():
    user = session.get('user', None)
    skip_login = session.get('skip_login', False)
    show_modal = session.pop('show_login_modal', False)
    return render_template('home.html', user=user, skip_login=skip_login, show_modal=show_modal)

@app.route('/skip-login')
def skip_login():
    session['skip_login'] = True
    session.pop('show_login_modal', None)
    return redirect(url_for('home'))

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

# ---------------- Contact Form ----------------
@app.route('/submit_contact', methods=['POST'])
def submit_contact():
    if contact_collection is None:
        return jsonify({"status": "error", "message": "Database unavailable"}), 500
    data = request.get_json()
    name = data.get('name')
    email = data.get('email')
    message = data.get('message')
    contact_entry = {
        "name": name,
        "email": email,
        "message": message,
        "timestamp": datetime.now()
    }
    contact_collection.insert_one(contact_entry)
    msg = Message(
        subject=f"New Contact from {name}",
        recipients=[MAIL_USERNAME],
        body=f"Name: {name}\nEmail: {email}\nMessage:\n{message}",
        reply_to=email
    )
    try:
        mail.send(msg)
        return jsonify({"status": "success", "message": "Message stored and email sent!"})
    except Exception as e:
        print("Email sending failed:", e)
        return jsonify({"status": "error", "message": "Message stored but email failed to send."})

# ---------------- Prediction (Text) with Profanity Check ----------------
@app.route('/predict_text', methods=['POST'])
def predict_text():
    # Check if model is loaded
    if model is None or tokenizer is None or max_length is None:
        return jsonify({'error': 'Model not loaded. Please contact administrator.'}), 500
    
    data = request.json
    text = data.get('text', '')
    
    # Check for profanity first
    profanity_check = check_profanity(text)
    
    # Preprocess
    processed_text = preprocess_text(text)
    
    # Tokenize and pad
    sequences = tokenizer.texts_to_sequences([processed_text])
    padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post')
    
    # Predict
    prediction = model.predict(padded_sequences, verbose=0)[0][0]
    
    # Classify
    result = 'Hate Speech' if prediction < 0.5 else 'Not Hate Speech'
    confidence = float(1 - prediction) if prediction < 0.5 else float(prediction)
    
    prediction_entry = {
        'text': text,
        'result': result,
        'confidence': round(confidence * 100, 2),
        'type': 'text',
        'contains_profanity': profanity_check['contains_profanity'],
        'censored_text': profanity_check['censored_text'],
        'profanity_words': profanity_check['profanity_words'],
        'timestamp': datetime.now()
    }
    
    prediction_history.appendleft(prediction_entry)
    if collection is not None:
        collection.insert_one(prediction_entry)
    
    return jsonify({
        'prediction': result,
        'confidence': round(confidence * 100, 2),
        'contains_profanity': profanity_check['contains_profanity'],
        'censored_text': profanity_check['censored_text'],
        'profanity_words': profanity_check['profanity_words'],
        'history': [serialize_prediction(p) for p in prediction_history]
    })

# ---------------- Prediction (Speech) with Profanity Check ----------------
@app.route('/predict_speech', methods=['POST'])
def predict_speech():
    # Check if model is loaded
    if model is None or tokenizer is None or max_length is None:
        return jsonify({'error': 'Model not loaded. Please contact administrator.'}), 500
    
    recognizer = sr.Recognizer()
    audio_file = request.files.get('audio')
    if not audio_file:
        return jsonify({'prediction': 'No audio file provided'})
    temp_wav_path = "temp_audio.wav"
    try:
        audio_file.save("temp_audio_file")
        audio = AudioSegment.from_file("temp_audio_file")
        audio.export(temp_wav_path, format="wav")
        with sr.AudioFile(temp_wav_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            
            # Check for profanity
            profanity_check = check_profanity(text)
            
            # Preprocess
            processed_text = preprocess_text(text)
            
            # Tokenize and pad
            sequences = tokenizer.texts_to_sequences([processed_text])
            padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post')
            
            # Predict
            prediction = model.predict(padded_sequences, verbose=0)[0][0]
            
            # Classify
            result = 'Hate Speech' if prediction < 0.5 else 'Not Hate Speech'
            confidence = float(1 - prediction) if prediction < 0.5 else float(prediction)
            
            prediction_entry = {
                'text': text,
                'result': result,
                'confidence': round(confidence * 100, 2),
                'type': 'speech',
                'contains_profanity': profanity_check['contains_profanity'],
                'censored_text': profanity_check['censored_text'],
                'profanity_words': profanity_check['profanity_words'],
                'timestamp': datetime.now()
            }
            
            prediction_history.appendleft(prediction_entry)
            if collection is not None:
                collection.insert_one(prediction_entry)
            
            return jsonify({
                'prediction': result,
                'confidence': round(confidence * 100, 2),
                'recognized_text': text,
                'contains_profanity': profanity_check['contains_profanity'],
                'censored_text': profanity_check['censored_text'],
                'profanity_words': profanity_check['profanity_words'],
                'history': [serialize_prediction(p) for p in prediction_history]
            })
    except sr.UnknownValueError:
        return jsonify({'prediction': 'Speech could not be understood'})
    except sr.RequestError:
        return jsonify({'prediction': 'Could not request results from Google Speech Recognition'})
    finally:
        if os.path.exists("temp_audio_file"):
            os.remove("temp_audio_file")
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)

# ---------------- Dashboard API ----------------
@app.route('/api/dashboard_data', methods=['GET'])
def dashboard_data():
    if collection is None:
        return jsonify({"error": "Database unavailable"}), 500
    history = list(collection.find().sort('timestamp', -1).limit(10))
    for pred in history:
        pred['_id'] = str(pred['_id'])
        pred['timestamp'] = pred['timestamp'].strftime("%Y-%m-%d %H:%M:%S")
        # Ensure profanity fields exist
        pred['contains_profanity'] = pred.get('contains_profanity', False)
        pred['censored_text'] = pred.get('censored_text', '')
        pred['profanity_words'] = pred.get('profanity_words', [])
    
    total = collection.count_documents({})
    hate_speech = collection.count_documents({'result': 'Hate Speech'})
    not_hate_speech = collection.count_documents({'result': 'Not Hate Speech'})
    profanity_count = collection.count_documents({'contains_profanity': True})
    
    hate_percentage = round((hate_speech / total) * 100, 1) if total else 0
    not_hate_percentage = round((not_hate_speech / total) * 100, 1) if total else 0
    profanity_percentage = round((profanity_count / total) * 100, 1) if total else 0
    
    statistics = {
        'total': total,
        'hate_speech': hate_speech,
        'not_hate_speech': not_hate_speech,
        'profanity_count': profanity_count,
        'hate_percentage': hate_percentage,
        'not_hate_percentage': not_hate_percentage,
        'profanity_percentage': profanity_percentage
    }
    return jsonify({'history': history, 'statistics': statistics})

# ---------------- Run App ----------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)