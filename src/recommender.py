import pickle
import pandas as pd
import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy.sparse import coo_matrix




def load_models():
    with open(r"models/implicit_als_model.pkl", "rb") as f:
        collaborative_model = pickle.load(f)

    with open(r"models/content_model.pkl", "rb") as f:
        content_sim = pickle.load(f)

    return collaborative_model, content_sim




def recommend_collaborative(user_id, ratings_df, movies_df, model, n=5):
    """
    Recommend movies for a given user using collaborative filtering (ALS)
    """
    train_users = ratings_df['userId'].unique()
    train_movies = ratings_df['movieId'].unique()

    if user_id not in train_users:
        print(f"User {user_id} not in training set!")
        return pd.DataFrame(columns=['movieId', 'title', 'score_collab'])

    user_map = {uid: i for i, uid in enumerate(train_users)}
    movie_map = {mid: i for i, mid in enumerate(train_movies)}  
    index_to_movieId = {i: mid for mid, i in movie_map.items()}

    ratings_df = ratings_df[
        ratings_df['userId'].isin(train_users) & 
        ratings_df['movieId'].isin(train_movies)
    ].copy()
    ratings_df['user_index'] = ratings_df['userId'].map(user_map)
    ratings_df['item_index'] = ratings_df['movieId'].map(movie_map)

    from scipy.sparse import coo_matrix
    sparse_user_item = coo_matrix(
        (ratings_df['rating'].astype(float),
         (ratings_df['user_index'], ratings_df['item_index'])),
        shape=(len(train_users), len(train_movies))
    ).tocsr()

    user_idx = user_map[user_id]
    recs = model.recommend(
        userid=user_idx,
        user_items=sparse_user_item[user_idx],
        N=n,
        filter_already_liked_items=False
    )

    movie_ids = [index_to_movieId[int(i[0])] for i in recs]
    scores = [i[1] for i in recs]

    titles = movies_df.loc[movies_df['movieId'].isin(movie_ids), 'title'].values

    return pd.DataFrame({
        'movieId': movie_ids,
        'title': titles,
        'score_collab': scores
    })




def recommend_content(movie_title, movies_df, cos_sim, n=5):
    """
    Recommend movies similar to a given movie using content-based filtering
    with similarity percentage.
    """
    movies_df = movies_df.reset_index(drop=True)

    if movie_title not in movies_df['title'].values:
        print(f"Movie '{movie_title}' not found in dataset!")
        return pd.DataFrame(columns=['movieId', 'title', 'score_content'])

    idx = movies_df[movies_df['title'] == movie_title].index[0]

    sim_scores = list(enumerate(cos_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    top_n = sim_scores[1:n+1] 
    sim_indices = [i[0] for i in top_n]
    sim_values = [round(i[1]*100, 2) for i in top_n]  

    recommended = movies_df.iloc[sim_indices][['movieId', 'title']].copy()
    recommended['score_content'] = sim_values

    return recommended




if __name__ == "__main__":
    movies_df = pd.read_csv("data/movies.csv")
    ratings_df = pd.read_csv("data/ratings.csv")

    collab_model, cos_sim = load_models()

    print("\n=== Collaborative Filtering Example ===")
    print(recommend_collaborative(200, ratings_df, movies_df, collab_model, n=10))

    print("\n=== Content-Based Filtering Example ===")
    print(recommend_content("Toy Story (1995)", movies_df, cos_sim, n=10))