import joblib
import os
import pandas as pd
import numpy as np
from .utils import get_project_root, setup_logging

logger = setup_logging()

class Recommender:
    def __init__(self):
        self.model = None
        self.user_to_idx = None
        self.movie_to_idx = None
        self.idx_to_movie = None
        self.movies_df = None
        self.interaction_matrix = None
        self._load_artifacts()

    def _load_artifacts(self):
        root = get_project_root()
        processed_dir = os.path.join(root, 'data', 'processed')
        models_dir = os.path.join(root, 'models')
        
        try:
            self.model = joblib.load(os.path.join(models_dir, 'mf_model.pkl'))
            self.user_to_idx = joblib.load(os.path.join(processed_dir, 'user_to_idx.pkl'))
            self.movie_to_idx = joblib.load(os.path.join(processed_dir, 'movie_to_idx.pkl'))
            self.idx_to_movie = joblib.load(os.path.join(processed_dir, 'idx_to_movie.pkl'))
            self.interaction_matrix = joblib.load(os.path.join(processed_dir, 'interaction_matrix.pkl'))
            
            # Load movies metadata for titles
            movies_path = os.path.join(root, 'data', 'raw', 'movies.csv')
            if os.path.exists(movies_path):
                self.movies_df = pd.read_csv(movies_path).set_index('movieId')
            
            logger.info("Artifacts loaded successfully.")
        except FileNotFoundError as e:
            logger.error(f"Error loading artifacts: {e}")

    def recommend_for_user(self, user_id: int, k: int = 10):
        """
        Returns list of recommended movies for a user.
        """
        if self.model is None:
            return []
            
        if user_id not in self.user_to_idx:
            logger.warning(f"User {user_id} not found in training data.")
            return [] # Cold start strategy could be added here (e.g. popular items)
            
        user_idx = self.user_to_idx[user_id]
        
        # Get recommendations
        # recommend method takes user_items matrix to filter already liked items
        ids, scores = self.model.recommend(
            user_idx, 
            self.interaction_matrix[user_idx], 
            N=k,
            filter_already_liked_items=True
        )
        
        recommendations = []
        for idx, score in zip(ids, scores):
            movie_id = self.idx_to_movie[idx]
            title = "Unknown"
            if self.movies_df is not None and movie_id in self.movies_df.index:
                title = self.movies_df.loc[movie_id, 'title']
                
            recommendations.append({
                "movieId": int(movie_id),
                "title": title,
                "score": float(score)
            })
            
        return recommendations

# Singleton instance
recommender = Recommender()

def get_recommendations(user_id: int, k: int = 10):
    return recommender.recommend_for_user(user_id, k)
