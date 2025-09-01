import pandas as pd
from scipy.sparse import coo_matrix
import implicit
import pickle

def train_implicit_als(ratings_df, model_path="models/implicit_als_model.pkl"):
    """
    Train an implicit ALS model using the 'implicit' library
    ratings_df should have columns: userId, movieId, rating
    """
    sparse_user_item = coo_matrix(
        (ratings_df['rating'].astype(float), 
         (ratings_df['userId'], ratings_df['movieId']))
    )
    
    sparse_item_user = sparse_user_item.T  

    model = implicit.als.AlternatingLeastSquares(
        factors=50,            
        regularization=0.1,    
        iterations=20
    )

    model.fit(sparse_item_user)

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    return model