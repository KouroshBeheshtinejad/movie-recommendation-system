import pandas as pd


def get_movie_index(movies, title):
    """Return index of a movie by title"""
    try:
        return movies[movies['title'].str.lower() == title.lower()].index[0]
    except IndexError:
        raise ValueError(f"Movie '{title}' not found in dataset")


def get_movie_id(movies, title):
    """Return movieId of a movie by title"""
    try:
        return movies[movies['title'].str.lower() == title.lower()]['movieId'].values[0]
    except IndexError:
        raise ValueError(f"Movie '{title}' not found in dataset")


def safe_merge(df1, df2, on, how="inner"):
    """Safely merge two DataFrames"""
    if on not in df1.columns or on not in df2.columns:
        raise KeyError(f"Merge key '{on}' not found in both DataFrames")
    return pd.merge(df1, df2, on=on, how=how)


def validate_user(ratings, user_id):
    """Check if user exists in ratings dataset"""
    if user_id not in ratings['userId'].values:
        raise ValueError(f"User ID {user_id} not found in ratings dataset")
    return True


def validate_movie(movies, title):
    """Check if movie exists in movies dataset"""
    if title.lower() not in movies['title'].str.lower().values:
        raise ValueError(f"Movie '{title}' not found in movies dataset")
    return True