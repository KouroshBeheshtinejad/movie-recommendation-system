# Movie Recommendation System 🎬

A **Hybrid Movie Recommendation System** that combines **Collaborative Filtering (ALS)** and **Content-Based Filtering (TF-IDF + Cosine Similarity)**. Built using Python and FastAPI for serving recommendations via API.

---


## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
  - [Collaborative Recommendations](#collaborative-recommendations)
  - [Content-Based Recommendations](#content-based-recommendations)
  - [Hybrid Recommendations](#hybrid-recommendations)
- [API Endpoints](#api-endpoints)
- [Models](#models)
- [License](#license)
- [Contact](#contact)

---


## Overview
This project implements a movie recommendation system using a hybrid approach:
- **Collaborative Filtering**: Uses user-item interactions and ALS (Alternating Least Squares) to recommend movies.
- **Content-Based Filtering**: Uses TF-IDF vectors on movie genres and cosine similarity to find similar movies.
- **Hybrid Approach**: Combines both methods for better accuracy and coverage.

The system is packaged with a **FastAPI API** for serving recommendations and can be easily deployed.

---


## Features
- Train and save collaborative filtering ALS model.
- Train and save content-based TF-IDF model.
- Hybrid recommendation combining both methods.
- REST API endpoints for content, collaborative, and hybrid recommendations.
- Easy to extend with new datasets or models.

---


## Dataset
- **Movies**: `movies.csv` with columns `movieId`, `title`, `genres`.
- **Ratings**: `ratings.csv` with columns `userId`, `movieId`, `rating`, `timestamp`.
- Place datasets in the `/data` folder.

---


## Installation
1. Clone the repository:
```bash
git clone https://github.com/KouroshBeheshtinejad/movie-recommendation-system.git
cd movie-recommendation-system
```
2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
```
3. Install requirements:
```bash
pip install -r requirements.txt
```
4. Train the models (optional if pre-trained models exist):
```bash
python src/train_model.py
```

---



## Usage
### Collaborative Recommendations
Get top-N recommendations for a specific user based on ALS collaborative filtering:
```python
from recommender import recommend_collaborative
recs = recommend_collaborative(user_id=107, ratings_df=ratings, movies_df=movies, model=als_model, n=5)
print(recs)
```
### Content-Based Recommendations
Get top-N similar movies based on genres
```python
from recommender import recommend_content
recs = recommend_content(movie_title="Toy Story (1995)", movies_df=movies, cos_sim=cos_sim, n=5)
print(recs)
```
### Hybrid Recommendations
Combine both methods for enhanced recommendations
```python
from hybrid import HybridRecommender
hybrid_model = HybridRecommender(als_model, cos_sim, movies, ratings, alpha=0.7)
recs = hybrid_model.recommend(user_id=107, favorite_movie="Toy Story (1995)", n=10)
print(recs)
```

---


## API Endpoints
Run the FastAPI server:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Endpoints:
- `GET /` → Welcome message
- `GET /recommend/content/{title}?n=5` → Content-based recommendations
- `GET /recommend/collaborative/{user_id}?n=5` → Collaborative recommendation
- `GET /recommend/hybrid/{user_id}?title=Movie+Title&n=5` → Hybrid recommendations

---


## Models

All models are saved in the `/models` folder
- `implicit_als_model.pkl` → ALS collaborative model
- `content_model.pkl` → TF-IDF content model
- `hybrid_model.pkl` → Hybrid recommendation wrapper

---


## License
This project is licensed under **MIT License**. See the `LICENSE` file for details

---


## Contact
- Author: Kourosh Beheshtinejad
- Email: [kouroshbnj@gmail.com](mailto:kouroshbnj@gmail.com)
- Github: https://github.com/KouroshBeheshtinejad
