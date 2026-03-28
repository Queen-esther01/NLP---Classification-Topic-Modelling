import spacy
import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from keras.models import Sequential
from keras.layers import Input, Conv1D, Dropout, Flatten, Dense, Reshape
from sentence_transformers import SentenceTransformer

nlp = spacy.load("en_core_web_sm")


# =============================================================================
# 1. Data Loading
# =============================================================================

def get_dataset():
    """Load CSV, drop nulls, return dataset with labels and headlines."""
    dataset = pd.read_csv('data/social-media-release.csv')
    dataset = dataset.dropna()
    labels = dataset['class_label'].values
    titles = dataset["news_headline"].values
    return dataset, labels, titles


# =============================================================================
# 2. Preprocessing (run once to generate cleaned text files)
# =============================================================================

def preprocess_data():
    """Tokenise, lemmatise, and remove stop words / punctuation / URLs.
    Saves cleaned posts to text file (one post per line).
    """
    dataset, _, _ = get_dataset()
    posts = dataset["post"].to_list()

    print("Posts before cleaning:", len(posts))
    docs = list(nlp.pipe(posts, n_process=2, batch_size=2000))
    print("Posts after tokenization:", len(docs))

    cleaned_docs = []
    for doc in docs:
        tokens = [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop
            and not token.is_punct
            and not token.like_url
            and not token.like_email
            and token.is_alpha
        ]
        cleaned_docs.append(" ".join(tokens))

    with open("data/cleaned_posts_wo_stop_words.txt", "w") as f:
        f.write("\n".join(cleaned_docs))

    print("Posts after cleaning:", len(cleaned_docs))


# =============================================================================
# 3. Feature Extraction — TF-IDF
# =============================================================================

def feature_extraction():
    """Build TF-IDF vectors from cleaned posts + raw headlines."""
    with open("data/cleaned_posts_wo_stop_words.txt") as f:
        posts = [line.strip() for line in f]

    _, _, titles = get_dataset()
    combined = [title + " " + post for title, post in zip(titles, posts)]

    vectorizer = TfidfVectorizer()
    tf_idf_vectors = vectorizer.fit_transform(combined)
    print("TF-IDF shape:", tf_idf_vectors.shape)
    return tf_idf_vectors


# =============================================================================
# 4. Feature Extraction — Sentence Embeddings (MiniLM)
# =============================================================================

def save_embeddings(batch_size=200):
    """Encode posts + headlines with MiniLM and save to disk (run once)."""
    _, _, titles = get_dataset()
    with open("data/cleaned_posts_wo_stop_words.txt") as f:
        posts = [line.strip() for line in f]
    # combined = [title + " " + post for title, post in zip(titles, posts)]
    combined = posts

    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = model.encode(combined)
    print("Embeddings shape:", embeddings.shape)
    np.save("data/all-MiniLM-L6-v2_embeddings_new_labels.npy", embeddings)


def embedding_feature_extraction():
    """Load pre-computed MiniLM embeddings from disk."""
    # save_embeddings()
    embeddings = np.load("data/all-MiniLM-L6-v2_embeddings_new_labels.npy")
    print("Embeddings shape:", embeddings.shape)
    return embeddings


# =============================================================================
# 5. Train / Validation / Test Split
# =============================================================================

def split_data():
    """80/10/10 split. Toggle between TF-IDF and embeddings below."""
    _, labels, _ = get_dataset()

    # --- Choose one feature source ---
    # features = feature_extraction()          # TF-IDF (sparse)
    features = embedding_feature_extraction()  # Embeddings (dense)

    X_train, X_val, y_train, y_val = train_test_split(
        features, labels, test_size=0.2, shuffle=True, random_state=42
    )
    X_test, X_val, y_test, y_val = train_test_split(
        X_val, y_val, test_size=0.5, shuffle=True, random_state=42
    )

    # Uncomment when using TF-IDF (Keras needs dense arrays)
    # X_train = X_train.toarray().astype("float32")
    # X_val   = X_val.toarray().astype("float32")
    # X_test  = X_test.toarray().astype("float32")

    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# 6. Model Definitions
# =============================================================================

LEARNING_RATE = 0.001


def create_mlp_model(n_features, hidden_layers):
    """Configurable MLP: pass hidden_layers as list of unit counts, e.g. [128, 64]."""
    model = Sequential()
    model.add(Input(shape=(n_features,)))
    for units in hidden_layers:
        model.add(Dense(units, activation='relu'))
        model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    model.summary()
    return model


def create_cnn_model(input_shape, conv_layers, dense_layers, dropout=0.5):
    """Configurable 1D CNN for embedding input.
    conv_layers:  list of (filters, kernel_size), e.g. [(32, 3), (64, 3)]
    dense_layers: list of unit counts, e.g. [100]
    """
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(Reshape((input_shape[0], 1)))
    for filters, ks in conv_layers:
        model.add(Conv1D(filters, kernel_size=ks, activation='relu', padding='same'))
    model.add(Flatten())
    for units in dense_layers:
        model.add(Dense(units, activation='relu'))
        model.add(Dropout(dropout))
    model.add(Dense(1, activation='sigmoid'))
    model.summary()
    return model


# =============================================================================
# 7. Training
# =============================================================================

def train_model(model):
    """Compile and train with early stopping on validation loss."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data()

    model.compile(
        loss='binary_crossentropy',
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        metrics=['accuracy']
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True
    )
    model_log = model.fit(
        X_train, y_train,
        batch_size=200,
        epochs=50,
        validation_data=(X_val, y_val),
        callbacks=[early_stop]
    )
    model.save("models/cnn_classifier.keras")
    return model_log


# =============================================================================
# 8. Evaluation & Plotting
# =============================================================================

def evaluate_model(model, model_log, X_test, y_test):
    """Print metrics and plot accuracy, loss, and confusion matrix."""
    score = model.evaluate(X_test, y_test)
    print(f"Test loss:     {score[0]:.4f}")
    print(f"Test accuracy: {score[1]*100:.2f}%")

    y_pred = (model.predict(X_test) >= 0.5).astype(int).flatten()

    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(classification_report(y_test, y_pred, zero_division=0))

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(model_log.history["accuracy"])
    axes[0].plot(model_log.history["val_accuracy"])
    axes[0].set_title(f"Accuracy (LR={LEARNING_RATE}, test={score[1]*100:.2f}%)")
    axes[0].set_ylabel("accuracy")
    axes[0].set_xlabel("epoch")
    axes[0].legend(["training", "validation"], loc="lower right")

    axes[1].plot(model_log.history["loss"])
    axes[1].plot(model_log.history["val_loss"])
    axes[1].set_title(f"Loss (LR={LEARNING_RATE}, test={score[0]:.4f})")
    axes[1].set_ylabel("loss")
    axes[1].set_xlabel("epoch")
    axes[1].legend(["training", "validation"], loc="upper right")

    ConfusionMatrixDisplay(cm, display_labels=["Real", "Fake"]).plot(ax=axes[2], cmap="Blues")
    axes[2].set_title("Confusion Matrix")

    plt.tight_layout()
    plt.show()


# =============================================================================
# 9. Main — experiment runner
# =============================================================================

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = split_data()
    n_features = X_train.shape[1]

    # --- Logistic Regression baseline ---
    # clf = LogisticRegression(max_iter=1000)
    # clf.fit(X_train, y_train)
    # print(f"Logistic Regression: {clf.score(X_test, y_test)*100:.2f}%")

    # --- MLP architectures ---
    # mlp_architectures = [
    #     # [128],
    #     # [128, 64],
    #     [128, 64, 32],
    # ]
    # for hidden_layers in mlp_architectures:
    #     print(f"\n{'='*60}")
    #     print(f"MLP architecture: {hidden_layers}")
    #     print(f"{'='*60}")
    #     model = create_mlp_model(n_features, hidden_layers)
    #     model_log = train_model(model)
    #     evaluate_model(model, model_log, X_test, y_test)

    # --- CNN architectures ---
    cnn_architectures = [
        ([(32, 3), (64, 3), (128, 3)], [100]),   # kernel size 3
        ([(32, 5), (64, 5), (128, 5)], [100]),   # kernel size 5
        ([(32, 7), (64, 7), (128, 7)], [100]),   # kernel size 7
    ]
    for conv_layers, dense_layers in cnn_architectures:
        print(f"\n{'='*60}")
        print(f"CNN architecture: conv={conv_layers} dense={dense_layers}")
        print(f"{'='*60}")
        model = create_cnn_model((n_features,), conv_layers, dense_layers)
        model_log = train_model(model)
        evaluate_model(model, model_log, X_test, y_test)
