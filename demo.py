"""
Demo script for coursework presentation.
Load saved models and classify / discover topics on new text input.
"""


import joblib
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer


# =============================================================================
# 1. MLP Classification (uses sentence embeddings)
# =============================================================================

def classify_with_mlp(texts, model_path="models/best_classifier.keras"):
    """Classify a list of text strings using the saved MLP model.
    Encodes texts with MiniLM embeddings, then predicts with the MLP.
    """
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = encoder.encode(texts).astype("float32")

    model = keras.models.load_model(model_path)
    predictions = model.predict(embeddings)
    labels = (predictions >= 0.5).astype(int).flatten()

    print("\n--- MLP Classification Results ---")
    for i, text in enumerate(texts):
        label = "REAL" if labels[i] == 1 else "FAKE"
        confidence = predictions[i][0]
        print(f"  [{label}] (confidence: {confidence:.4f}) {text[:80]}...")
    return labels, predictions


# =============================================================================
# 2. CNN Classification (uses sentence embeddings)
# =============================================================================

def classify_with_cnn(texts, model_path="models/cnn_classifier.keras"):
    """Classify a list of text strings using the saved CNN model.
    Encodes texts with MiniLM embeddings, then predicts with the CNN.
    """
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = encoder.encode(texts).astype("float32")

    model = keras.models.load_model(model_path)
    predictions = model.predict(embeddings)
    labels = (predictions >= 0.5).astype(int).flatten()

    print("\n--- CNN Classification Results ---")
    for i, text in enumerate(texts):
        label = "REAL" if labels[i] == 1 else "FAKE"
        confidence = predictions[i][0]
        print(f"  [{label}] (confidence: {confidence:.4f}) {text[:80]}...")
    return labels, predictions


# =============================================================================
# 3. Topic Discovery with LDA (uses TF-IDF)
# =============================================================================

def discover_topics(texts,
                    lda_path="models/tfidf_5t_lda.pkl",
                    vectorizer_path="models/tfidf_5t_vectorizer.pkl",
                    n_top_words=10):
    """Predict topic distribution for new texts using saved LDA + vectorizer."""
    lda_model = joblib.load(lda_path)
    vectorizer = joblib.load(vectorizer_path)

    tfidf_matrix = vectorizer.transform(texts)
    doc_topic_dist = lda_model.transform(tfidf_matrix)
    feature_names = vectorizer.get_feature_names_out()

    print("\n--- Topic Discovery Results ---")

    # Show what each topic represents
    print("\nTopic definitions:")
    for topic_idx, topic in enumerate(lda_model.components_):
        top_indices = topic.argsort()[:-n_top_words - 1:-1]
        top_words = [feature_names[i] for i in top_indices]
        print(f"  Topic {topic_idx}: {', '.join(top_words)}")

    # Show topic distribution per document
    print("\nDocument topic assignments:")
    for i, text in enumerate(texts):
        dominant_topic = np.argmax(doc_topic_dist[i])
        topic_weight = doc_topic_dist[i][dominant_topic]
        print(f"  Doc {i}: Dominant topic = {dominant_topic} "
              f"(weight: {topic_weight:.4f}) | {text[:80]}...")

        # Show full distribution for each document
        for t in range(len(doc_topic_dist[i])):
            bar = "█" * int(doc_topic_dist[i][t] * 40)
            print(f"    Topic {t}: {doc_topic_dist[i][t]:.4f} {bar}")

    return doc_topic_dist


# =============================================================================
# 4. Run all three on the same input
# =============================================================================

def load_demo_dataset(csv_path):
    """Load a test CSV with the same columns as the training data."""
    dataset = pd.read_csv(csv_path)
    dataset = dataset.dropna()
    texts = dataset['post'].astype(str).tolist()
    true_labels = dataset['class_label'].values
    return dataset, texts, true_labels


def run_full_demo(texts, true_labels=None):
    """Run MLP classification, CNN classification, and topic discovery.
    If true_labels provided, also print accuracy and classification report.
    """
    print("=" * 60)
    print("FULL DEMO — Classifying and discovering topics")
    print("=" * 60)

    mlp_labels, _ = classify_with_mlp(texts)
    cnn_labels, _ = classify_with_cnn(texts)
    doc_topics = discover_topics(texts)

    # Summary table
    print("\n--- Summary ---")
    header = f"  {'Text':<75} | MLP    | CNN    | Topic"
    if true_labels is not None:
        header += " | Actual"
    print(header)
    print("-" * 130)
    for i, text in enumerate(texts):
        mlp_label = "REAL" if mlp_labels[i] == 1 else "FAKE"
        cnn_label = "REAL" if cnn_labels[i] == 1 else "FAKE"
        dominant_topic = np.argmax(doc_topics[i])
        row = f"  {text[:73]:<75} | {mlp_label:<6} | {cnn_label:<6} | {dominant_topic}"
        if true_labels is not None:
            actual = "REAL" if true_labels[i] else "FAKE"
            row += f"     | {actual}"
        print(row)

    # Accuracy against ground truth
    if true_labels is not None:
        true_binary = true_labels.astype(int)

        print("\n--- MLP vs Ground Truth ---")
        print(classification_report(true_binary, mlp_labels,
              target_names=["FAKE", "REAL"], zero_division=0))

        print("--- CNN vs Ground Truth ---")
        print(classification_report(true_binary, cnn_labels,
              target_names=["FAKE", "REAL"], zero_division=0))

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        ConfusionMatrixDisplay(
            confusion_matrix(true_binary, mlp_labels),
            display_labels=["FAKE", "REAL"]
        ).plot(ax=axes[0], cmap="Blues")
        axes[0].set_title("MLP Confusion Matrix")

        ConfusionMatrixDisplay(
            confusion_matrix(true_binary, cnn_labels),
            display_labels=["FAKE", "REAL"]
        ).plot(ax=axes[1], cmap="Blues")
        axes[1].set_title("CNN Confusion Matrix")

        plt.tight_layout()
        plt.show()


# =============================================================================
# 5. Demo
# =============================================================================

if __name__ == "__main__":
    # Load the test CSV (same format as training data)
    dataset, texts, true_labels = load_demo_dataset('data/test-dataset1.csv')
    run_full_demo(texts, true_labels)
