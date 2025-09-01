from fastapi import FastAPI
import pandas as pd
import pickle
from recommender import recommend_content, recommend_collaborative
from hybrid import HybridRecommender
import uvicorn


app = FastAPI(title="Movie Recommendation API")

# Load datasets once at startup
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# Load models once at startup
with open("models/content_model.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

with open("models/implicit_als_model.pkl", "rb") as f:
    als_model = pickle.load(f)


@app.get("/")
def root():
    return {"message": "Welcome to Movie Recommendation API 🚀"}


@app.get("/recommend/content/{title}")
def recommend_content(title: str, n: int = 5):
    """Content-based recommendation"""
    try:
        recs = recommend_content(title, movies, tfidf_matrix, n)
        return recs.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}


@app.get("/recommend/collaborative/{user_id}")
def recommend_collaborative_api(user_id: int, n: int = 5):
    """Collaborative recommendation"""
    try:
        recs = recommend_collaborative(user_id, ratings, movies, als_model, n)
        return recs.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}


@app.get("/recommend/hybrid/{user_id}")
def recommend_hybrid_api(user_id: int, title: str, n: int = 5):
    """Hybrid recommendation (content + collaborative)"""
    try:
        recs = HybridRecommender(user_id, title, ratings, movies, als_model, tfidf_matrix, n)
        return recs.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}



if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)