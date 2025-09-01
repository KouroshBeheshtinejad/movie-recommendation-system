from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def build_content_model(movies_df, model_path="models/content_model.pkl"):
    movies_df['genres'] = movies_df['genres'].fillna('')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies_df['genres'])
    cos_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    with open(model_path, 'wb') as f:
        pickle.dump(cos_sim, f)
    return cos_sim