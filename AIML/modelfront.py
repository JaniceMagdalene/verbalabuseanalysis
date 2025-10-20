import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, SpatialDropout1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Load and clean the dataset
def load_and_clean_data(csv_file_path):
    df = pd.read_csv(csv_file_path)
    
    # Keep only relevant columns
    df = df[['tweet', 'class']].copy()
    
    # Handle missing values
    df.dropna(subset=['tweet', 'class'], inplace=True)
    
    # CRITICAL: Map class labels correctly
    # Original dataset: 0=hate speech, 1=offensive language, 2=neither
    # Binary classification: 0=hate speech, 1=not hate speech
    df['class'] = df['class'].apply(lambda x: 0 if x == 0 else 1)
    
    # Improved text cleaning - preserve context
    def clean_text(text):
        text = str(text).lower()
        # Keep URLs marked
        text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text, flags=re.MULTILINE)
        # Keep mentions and hashtags but remove symbols
        text = re.sub(r'@(\w+)', r'\1', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        # Keep meaningful punctuation
        text = re.sub(r'[^\w\s!?]', ' ', text)
        text = re.sub(r'!+', ' ! ', text)
        text = re.sub(r'\?+', ' ? ', text)
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    df['tweet'] = df['tweet'].apply(clean_text)
    
    # DO NOT remove stop words - they provide crucial context
    # DO NOT lemmatize - word forms matter for hate speech detection
    
    return df

# Load and clean your data
csv_file_path = 'labeled_data.csv'  # File is in the same folder as the script
print("Loading and cleaning data...")
cleaned_df = load_and_clean_data(csv_file_path)

# Check class distribution
print("\n" + "="*50)
print("Class Distribution:")
print("="*50)
print(cleaned_df['class'].value_counts())
print(f"\nHate Speech (0): {(cleaned_df['class'] == 0).sum()}")
print(f"Not Hate Speech (1): {(cleaned_df['class'] == 1).sum()}")
print(f"Total samples: {len(cleaned_df)}")

# Prepare the data for training
texts = cleaned_df['tweet'].tolist()
labels = cleaned_df['class'].tolist()

# Improved tokenization
max_words = 10000  # Increased vocabulary
max_length = 100   # Fixed length for consistency

print(f"\nTokenizing with vocabulary size: {max_words}")
tokenizer = Tokenizer(num_words=max_words, lower=True, oov_token='<OOV>')
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')

# Save the tokenizer and max_length
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
with open('max_length.pickle', 'wb') as handle:
    pickle.dump(max_length, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("✓ Tokenizer and max_length saved")

# Split data with stratification
X_train, X_val, Y_train, Y_val = train_test_split(
    padded_sequences, labels, 
    test_size=0.2, 
    random_state=42,
    stratify=labels
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")

# Compute class weights for imbalanced dataset
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(Y_train),
    y=Y_train
)
class_weight_dict = dict(enumerate(class_weights))
print(f"\nClass Weights: {class_weight_dict}")

# Create improved RNN model
def create_rnn_model(vocab_size, embedding_dim, max_length):
    model = Sequential([
        # Embedding layer
        Embedding(vocab_size, embedding_dim, input_length=max_length),
        SpatialDropout1D(0.2),
        
        # Bidirectional LSTM layers
        Bidirectional(LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2)),
        
        # Dense layers
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.3),
        
        # Binary classification output
        Dense(1, activation='sigmoid')
    ])
    
    # Binary crossentropy for binary classification
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model

# Create the model
print("\n" + "="*50)
print("Building Model")
print("="*50)
model = create_rnn_model(
    vocab_size=max_words, 
    embedding_dim=128,
    max_length=max_length
)

model.summary()

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

# Train the model
print("\n" + "="*50)
print("Training Model")
print("="*50)
history = model.fit(
    X_train, np.array(Y_train),
    validation_data=(X_val, np.array(Y_val)),
    epochs=20,
    batch_size=64,
    class_weight=class_weight_dict,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Evaluate on validation set
print("\n" + "="*50)
print("Validation Results")
print("="*50)
val_loss, val_accuracy, val_precision, val_recall = model.evaluate(X_val, np.array(Y_val))
val_f1 = 2 * (val_precision * val_recall) / (val_precision + val_recall) if (val_precision + val_recall) > 0 else 0

print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Validation Precision: {val_precision:.4f}")
print(f"Validation Recall: {val_recall:.4f}")
print(f"Validation F1-Score: {val_f1:.4f}")

# Save the trained model
model.save('hate_speech_model.h5')
print("\n✓ Model saved as 'hate_speech_model.h5'")

# Save training history
with open('training_history.pickle', 'wb') as f:
    pickle.dump(history.history, f)
print("✓ Training history saved as 'training_history.pickle'")

print("\n" + "="*50)
print("Training Complete!")
print("="*50)
print("\nYou can now test the model using your frontend application.")