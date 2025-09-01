import pickle
import pandas as pd
from recommender import recommend_collaborative, recommend_content

class HybridRecommender:
    def __init__(self, als_model, cos_sim, movies_df, ratings_df, alpha=0.7):
        self.als_model = als_model
        self.cos_sim = cos_sim
        self.movies_df = movies_df
        self.ratings_df = ratings_df
        self.alpha = alpha

    def recommend(self, user_id=None, favorite_movie=None, n=10):
        try:
            if user_id and favorite_movie:
                collab = recommend_collaborative(user_id, self.ratings_df, self.movies_df, self.als_model, n*2)
                content = recommend_content(favorite_movie, self.movies_df, self.cos_sim, n*2)

                merged = pd.merge(collab, content, on='movieId', how='outer', suffixes=('_collab', '_content'))
                merged['score_collab'] = merged['score_collab'].fillna(0)
                merged['score_content'] = merged['score_content'].fillna(0)
                merged['score'] = self.alpha * merged['score_collab'] + (1 - self.alpha) * merged['score_content']
                merged = merged.sort_values('score', ascending=False).head(n)
                merged['title'] = merged['title_collab'].combine_first(merged['title_content'])
                return merged[['movieId', 'title', 'score']]

            elif user_id:
                return recommend_collaborative(user_id, self.ratings_df, self.movies_df, self.als_model, n)
            elif favorite_movie:
                return recommend_content(favorite_movie, self.movies_df, self.cos_sim, n)
            else:
                print("Provide either user_id or favorite_movie")
                return pd.DataFrame(columns=['movieId', 'title', 'score'])
        except Exception as e:
            print("Error in hybrid recommendation:", e)
            return pd.DataFrame(columns=['movieId', 'title', 'score'])


if __name__ == "__main__":
    # Load existing models
    with open("models/implicit_als_model.pkl", "rb") as f:
        als_model = pickle.load(f)

    with open("models/content_model.pkl", "rb") as f:
        cos_sim = pickle.load(f)

    # Load data
    movies_df = pd.read_csv("data/movies.csv")
    ratings_df = pd.read_csv("data/ratings.csv")

    # Create hybrid model
    hybrid_model = HybridRecommender(als_model, cos_sim, movies_df, ratings_df, alpha=0.7)

    # Save hybrid model as pickle
    with open("models/hybrid_model.pkl", "wb") as f:
        pickle.dump(hybrid_model, f)

    print("Hybrid model saved to 'models/hybrid_model.pkl'")