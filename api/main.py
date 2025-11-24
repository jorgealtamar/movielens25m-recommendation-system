from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os
# Configure OpenBLAS
os.environ['OPENBLAS_NUM_THREADS'] = '1'

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recommend import get_recommendations

app = FastAPI(
    title="MovieLens Recommender API",
    description="API for movie recommendations using Matrix Factorization",
    version="1.0.0"
)

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: list

@app.get("/")
def root():
    return {
        "message": "MovieLens Recommender API",
        "endpoints": {
            "recommendations": "/recommend/{user_id}"
        }
    }

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend(user_id: int, k: int = 10):
    """
    Get movie recommendations for a specific user.
    
    Args:
        user_id: The user ID to get recommendations for
        k: Number of recommendations to return (default: 10)
    
    Returns:
        JSON with user_id and list of recommended movies
    """
    try:
        recommendations = get_recommendations(user_id, k)
        
        if not recommendations:
            raise HTTPException(
                status_code=404, 
                detail=f"User {user_id} not found or no recommendations available"
            )
        
        return {
            "user_id": user_id,
            "recommendations": recommendations
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}
