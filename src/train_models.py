import os
from data_processing import load_data
from collabrative import train_implicit_als
from content_based import build_content_model

def main():
    os.makedirs("models", exist_ok=True)
    
    movies, ratings = load_data()
    
    print("Training collaborative filtering model...")
    train_implicit_als(ratings, model_path="models/implicit_als_model.pkl")
    
    print("Training content-based model...")
    build_content_model(movies, model_path="models/content_model.pkl")
    
    print("All models trained and saved!")

if __name__ == "__main__":
    main()