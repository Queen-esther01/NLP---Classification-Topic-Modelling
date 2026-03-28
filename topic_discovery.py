import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary

SEED = 42


def get_dataset():
    dataset = pd.read_csv('data/social-media-release.csv')
    dataset = dataset.dropna()
    labels = dataset['class_label'].values
    titles = dataset["news_headline"].astype(str).tolist()
    return dataset, labels, titles


def get_combined_texts():
    '''Load cleaned posts and combine with headlines.'''
    with open("data/cleaned_posts_wo_stop_words.txt") as f:
        posts = [line.strip() for line in f]
    _, _, titles = get_dataset()
    combined = [title + " " + post for title, post in zip(titles, posts)]
    return combined


def bow_feature_extraction(combined):
    '''Bag of Words representation.'''
    vectorizer = CountVectorizer(stop_words='english')
    bow_matrix = vectorizer.fit_transform(combined)
    print("BoW shape:", bow_matrix.shape)
    return bow_matrix, vectorizer


def tfidf_feature_extraction(combined):
    '''TF-IDF representation.'''
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(combined)
    print("TF-IDF shape:", tfidf_matrix.shape)
    return tfidf_matrix, vectorizer


def embedding_feature_extraction():
    '''Load pre-computed MiniLM embeddings.'''
    embeddings = np.load("data/all-MiniLM-L6-v2_embeddings_wos.npy")
    print("Embeddings shape:", embeddings.shape)
    return embeddings


# ---------------------------------------------------------------------------
# Topic display helpers
# ---------------------------------------------------------------------------

def get_top_words(lda_model, vectorizer, topic_index, n_top_words=10):
    '''Return list of (word, weight) tuples for a given topic.'''
    topic_weights = lda_model.components_[topic_index]
    feature_names = vectorizer.get_feature_names_out()
    top_indices = topic_weights.argsort()[:-n_top_words - 1:-1]
    return [(feature_names[i], topic_weights[i]) for i in top_indices]


def display_topics(lda_model, vectorizer, n_top_words=10):
    '''Print the top words for each topic.'''
    feature_names = vectorizer.get_feature_names_out()
    for topic_idx, topic in enumerate(lda_model.components_):
        top_word_indices = topic.argsort()[:-n_top_words - 1:-1]
        top_words = [feature_names[i] for i in top_word_indices]
        print(f"  Topic {topic_idx}: {', '.join(top_words)}")


def print_top_words(lda_model, vectorizer, topic_index, n_top_words=10):
    '''Print top words for a single topic with their weights.'''
    top_words = get_top_words(lda_model, vectorizer, topic_index, n_top_words)
    print(f"Topic {topic_index}:")
    for word, weight in top_words:
        print(f"  {word}: {weight:.4f}")
    print()


def draw_top_words_cloud(lda_model, vectorizer, topic_index, n_top_words=30):
    '''Generate and display a word cloud for a single topic.'''
    top_words = get_top_words(lda_model, vectorizer, topic_index, n_top_words)
    word_freq = {word: weight for word, weight in top_words}
    wordcloud = WordCloud(width=800, height=600, background_color='white').generate_from_frequencies(word_freq)
    plt.figure(figsize=(8, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title(f"Topic {topic_index} Word Cloud")
    plt.tight_layout()
    plt.show()


def draw_all_word_clouds(lda_model, vectorizer, n_top_words=30):
    '''Word clouds for all topics in a grid.'''
    n_topics = lda_model.n_components
    cols = min(n_topics, 5)
    rows = (n_topics + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    for i in range(n_topics):
        top_words = get_top_words(lda_model, vectorizer, i, n_top_words)
        word_freq = {word: weight for word, weight in top_words}
        wc = WordCloud(width=400, height=300, background_color='white').generate_from_frequencies(word_freq)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(f"Topic {i}")
        axes[i].axis("off")

    for j in range(n_topics, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# LDA training & evaluation
# ---------------------------------------------------------------------------

def compute_coherence(lda_model, vectorizer, texts, n_top_words=10):
    '''Compute c_v coherence score using gensim.'''
    feature_names = vectorizer.get_feature_names_out()
    topics_words = []
    for topic in lda_model.components_:
        top_indices = topic.argsort()[:-n_top_words - 1:-1]
        topics_words.append([feature_names[i] for i in top_indices])

    tokenised = [text.split() for text in texts]
    dictionary = Dictionary(tokenised)
    coherence_model = CoherenceModel(
        topics=topics_words, texts=tokenised, dictionary=dictionary, coherence='c_v'
    )
    return coherence_model.get_coherence()


def run_lda(matrix, vectorizer, n_topics, representation_name, texts=None):
    '''Train LDA and return the model + document-topic distribution.'''
    print(f"\n{'='*60}")
    print(f"LDA with {n_topics} topics ({representation_name})")
    print(f"{'='*60}")

    lda_model = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method='online',
        random_state=SEED,
        max_iter=10
    )
    doc_topic_dist = lda_model.fit_transform(matrix)

    display_topics(lda_model, vectorizer)

    perplexity = lda_model.perplexity(matrix)
    log_likelihood = lda_model.score(matrix)
    print(f"Log-likelihood: {log_likelihood:.2f}")
    print(f"Perplexity: {perplexity:.2f}")

    coherence = None
    if texts is not None:
        coherence = compute_coherence(lda_model, vectorizer, texts)
        print(f"Coherence (c_v): {coherence:.4f}")

    return lda_model, doc_topic_dist, {
        'representation': representation_name,
        'n_topics': n_topics,
        'perplexity': perplexity,
        'log_likelihood': log_likelihood,
        'coherence': coherence,
    }


# ---------------------------------------------------------------------------
# Embedding-based topic discovery (KMeans clustering)
# ---------------------------------------------------------------------------

def run_embedding_topic_discovery(embeddings, combined_texts, n_topics):
    '''Cluster embeddings with KMeans, then find top words per cluster.'''
    print(f"\n{'='*60}")
    print(f"Embedding KMeans with {n_topics} clusters")
    print(f"{'='*60}")

    kmeans = KMeans(n_clusters=n_topics, random_state=SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    tfidf_vec = TfidfVectorizer(max_features=20000)
    tfidf_matrix = tfidf_vec.fit_transform(combined_texts)
    feature_names = tfidf_vec.get_feature_names_out()

    print("Top words per cluster:")
    for cluster_id in range(n_topics):
        mask = cluster_labels == cluster_id
        cluster_tfidf = tfidf_matrix[mask].mean(axis=0).A1
        top_indices = cluster_tfidf.argsort()[:-11:-1]
        top_words = [feature_names[i] for i in top_indices]
        print(f"  Cluster {cluster_id} ({mask.sum()} docs): {', '.join(top_words)}")

    return kmeans, cluster_labels, tfidf_vec


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def analyse_topics_by_label(doc_topic_dist, labels, n_topics):
    '''Show mean topic distribution per class label.'''
    df = pd.DataFrame(doc_topic_dist, columns=[f"Topic {i}" for i in range(n_topics)])
    df["class_label"] = labels

    mean_by_label = df.groupby("class_label").mean()
    print("\nMean topic distribution per class label:")
    print(mean_by_label.to_string())
    return mean_by_label


def analyse_dominant_topics(doc_topic_dist, labels, n_topics):
    '''For each document, find the dominant topic. Show how topics split across labels.'''
    dominant = np.argmax(doc_topic_dist, axis=1)
    df = pd.DataFrame({'dominant_topic': dominant, 'class_label': labels})

    cross = pd.crosstab(df['dominant_topic'], df['class_label'], margins=True)
    print("\nDominant topic counts by class label:")
    print(cross.to_string())

    cross_pct = pd.crosstab(df['dominant_topic'], df['class_label'], normalize='index') * 100
    print("\nDominant topic % by class label:")
    print(cross_pct.round(1).to_string())
    return cross, cross_pct


def plot_topic_distribution(mean_by_label, n_topics, representation_name):
    '''Bar chart of mean topic weights per class label.'''
    mean_by_label.plot(kind='bar', figsize=(10, 5))
    plt.title(f"Topic Distribution by Class Label ({representation_name}, {n_topics} topics)")
    plt.ylabel("Mean Topic Weight")
    plt.xlabel("Class Label")
    plt.legend(title="Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


def plot_coherence_comparison(results):
    '''Plot coherence and perplexity across topic counts for each representation.'''
    df = pd.DataFrame(results)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for rep_name, group in df.groupby('representation'):
        group = group.sort_values('n_topics')
        if group['coherence'].notna().all():
            axes[0].plot(group['n_topics'], group['coherence'], marker='o', label=rep_name)
        axes[1].plot(group['n_topics'], group['perplexity'], marker='o', label=rep_name)

    axes[0].set_title("Topic Coherence (c_v) — higher is better")
    axes[0].set_xlabel("Number of Topics")
    axes[0].set_ylabel("Coherence")
    axes[0].legend()

    axes[1].set_title("Perplexity — lower is better")
    axes[1].set_xlabel("Number of Topics")
    axes[1].set_ylabel("Perplexity")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def save_model(lda_model, vectorizer, n_topics, representation_name):
    '''Save LDA model and vectorizer for later use.'''
    prefix = f"models/{representation_name}_{n_topics}t"
    joblib.dump(lda_model, f"{prefix}_lda.pkl")
    joblib.dump(vectorizer, f"{prefix}_vectorizer.pkl")
    print(f"Saved: {prefix}_lda.pkl, {prefix}_vectorizer.pkl")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    os.makedirs("models", exist_ok=True)

    combined = get_combined_texts()
    _, labels, _ = get_dataset()
    topic_counts = [5, 10]
    all_results = []

    # --- BoW + LDA ---
    bow_matrix, bow_vectorizer = bow_feature_extraction(combined)
    for n_topics in topic_counts:
        lda_model, doc_topic_dist, metrics = run_lda(bow_matrix, bow_vectorizer, n_topics, "BoW", texts=combined)
        all_results.append(metrics)
        mean_by_label = analyse_topics_by_label(doc_topic_dist, labels, n_topics)
        analyse_dominant_topics(doc_topic_dist, labels, n_topics)
        # plot_topic_distribution(mean_by_label, n_topics, "BoW")
        draw_all_word_clouds(lda_model, bow_vectorizer)
        # save_model(lda_model, bow_vectorizer, n_topics, "bow")

    # --- TF-IDF + LDA ---
    tfidf_matrix, tfidf_vectorizer = tfidf_feature_extraction(combined)
    for n_topics in topic_counts:
        lda_model, doc_topic_dist, metrics = run_lda(tfidf_matrix, tfidf_vectorizer, n_topics, "TF-IDF", texts=combined)
        all_results.append(metrics)
        mean_by_label = analyse_topics_by_label(doc_topic_dist, labels, n_topics)
        analyse_dominant_topics(doc_topic_dist, labels, n_topics)
        # plot_topic_distribution(mean_by_label, n_topics, "TF-IDF")
        draw_all_word_clouds(lda_model, tfidf_vectorizer)
        # save_model(lda_model, tfidf_vectorizer, n_topics, "tfidf")

    # --- Embeddings + KMeans ---
    embeddings = embedding_feature_extraction()
    for n_topics in topic_counts:
        kmeans, cluster_labels, cluster_tfidf_vec = run_embedding_topic_discovery(embeddings, combined, n_topics)
        cluster_dist = np.zeros((len(cluster_labels), n_topics))
        cluster_dist[np.arange(len(cluster_labels)), cluster_labels] = 1
        analyse_dominant_topics(cluster_dist, labels, n_topics)
        joblib.dump(kmeans, f"models/embedding_kmeans_{n_topics}t.pkl")

    # --- Comparison ---
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    summary_df = pd.DataFrame(all_results)
    print(summary_df.to_string(index=False))

    plot_coherence_comparison(all_results)

    best = summary_df.loc[summary_df['coherence'].idxmax()]
    print(f"\nBest model by coherence: {best['representation']} with {int(best['n_topics'])} topics (c_v = {best['coherence']:.4f})")

    print("\nDone. All models saved to models/ directory.")
