import pandas as pd
import numpy as np
import os
from scipy.sparse import csr_matrix
import joblib
import implicit
from .utils import get_project_root, setup_logging

logger = setup_logging()

def load_raw_data(data_path=None):
    """
    Loads raw ratings and movies data.
    """
    if data_path is None:
        data_path = os.path.join(get_project_root(), 'data', 'raw')
    
    ratings_path = os.path.join(data_path, 'ratings.csv')
    movies_path = os.path.join(data_path, 'movies.csv')
    
    if not os.path.exists(ratings_path) or not os.path.exists(movies_path):
        raise FileNotFoundError(f"Data files not found in {data_path}. Please download MovieLens 25M.")
        
    logger.info("Loading raw data...")
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    return ratings, movies

def filter_data(ratings, min_user_ratings=20, min_movie_ratings=50):
    """
    Filters users and movies with insufficient activity.
    """
    logger.info(f"Filtering data: min_user_ratings={min_user_ratings}, min_movie_ratings={min_movie_ratings}")
    
    # Filter movies
    movie_counts = ratings['movieId'].value_counts()
    valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
    ratings = ratings[ratings['movieId'].isin(valid_movies)]
    
    # Filter users
    user_counts = ratings['userId'].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    ratings = ratings[ratings['userId'].isin(valid_users)]
    
    logger.info(f"Filtered data shape: {ratings.shape}")
    return ratings

def create_mappings(ratings):
    """
    Creates mappings from original IDs to internal indices.
    """
    user_ids = ratings['userId'].unique()
    movie_ids = ratings['movieId'].unique()
    
    user_to_idx = {user: idx for idx, user in enumerate(user_ids)}
    movie_to_idx = {movie: idx for idx, movie in enumerate(movie_ids)}
    
    idx_to_user = {idx: user for user, idx in user_to_idx.items()}
    idx_to_movie = {idx: movie for movie, idx in movie_to_idx.items()}
    
    return user_to_idx, movie_to_idx, idx_to_user, idx_to_movie

def save_processed_data(ratings, user_to_idx, movie_to_idx, idx_to_user, idx_to_movie, output_dir=None):
    """
    Saves processed data and mappings.
    """
    if output_dir is None:
        output_dir = os.path.join(get_project_root(), 'data', 'processed')
        
    logger.info(f"Saving processed data to {output_dir}")
    
    # Map IDs to indices
    ratings['user_idx'] = ratings['userId'].map(user_to_idx)
    ratings['movie_idx'] = ratings['movieId'].map(movie_to_idx)
    
    # Create sparse matrix
    n_users = len(user_to_idx)
    n_movies = len(movie_to_idx)
    
    # Create CSR matrix (users x movies)
    interaction_matrix = csr_matrix(
        (ratings['rating'], (ratings['user_idx'], ratings['movie_idx'])),
        shape=(n_users, n_movies)
    )
    
    # Save artifacts
    joblib.dump(interaction_matrix, os.path.join(output_dir, 'interaction_matrix.pkl'))
    joblib.dump(user_to_idx, os.path.join(output_dir, 'user_to_idx.pkl'))
    joblib.dump(movie_to_idx, os.path.join(output_dir, 'movie_to_idx.pkl'))
    joblib.dump(idx_to_user, os.path.join(output_dir, 'idx_to_user.pkl'))
    joblib.dump(idx_to_movie, os.path.join(output_dir, 'idx_to_movie.pkl'))
    
    ratings.to_csv(os.path.join(output_dir, 'ratings_processed.csv'), index=False)
    logger.info("Data processing complete.")

def make_train_test_split(interaction_matrix, train_percentage=0.8):
    """
    Splits the interaction matrix into train and test sets.
    For each user, randomly selects train_percentage of their interactions for training,
    and the rest for testing.
    """
    from scipy.sparse import lil_matrix
    
    train = lil_matrix(interaction_matrix.shape)
    test = lil_matrix(interaction_matrix.shape)
    
    # Convert to lil for efficient row operations
    interaction_lil = interaction_matrix.tolil()
    
    for user_idx in range(interaction_matrix.shape[0]):
        # Get user's interactions
        row = interaction_lil.rows[user_idx]
        data = interaction_lil.data[user_idx]
        
        if len(row) == 0:
            continue
        
        # Randomly split
        n_items = len(row)
        n_train = max(1, int(n_items * train_percentage))
        
        indices = np.random.permutation(n_items)
        train_indices = indices[:n_train]
        test_indices = indices[n_train:]
        
        # Assign to train
        for idx in train_indices:
            train[user_idx, row[idx]] = data[idx]
        
        # Assign to test
        for idx in test_indices:
            test[user_idx, row[idx]] = data[idx]
    
    # Convert back to csr for efficiency
    return train.tocsr(), test.tocsr()

def process_pipeline():
    """
    Runs the full data processing pipeline.
    """
    try:
        ratings, movies = load_raw_data()
        ratings = filter_data(ratings)
        user_to_idx, movie_to_idx, idx_to_user, idx_to_movie = create_mappings(ratings)
        save_processed_data(ratings, user_to_idx, movie_to_idx, idx_to_user, idx_to_movie)
        return True
    except FileNotFoundError as e:
        logger.error(str(e))
        return False
