import os
# Configure OpenBLAS before importing implicit
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import implicit
import joblib
import os
import numpy as np
from scipy.sparse import csr_matrix
from .utils import get_project_root, setup_logging

logger = setup_logging()

def train_model(factors=50, regularization=0.01, iterations=15):
    """
    Trains the ALS model using implicit library.
    """
    processed_dir = os.path.join(get_project_root(), 'data', 'processed')
    matrix_path = os.path.join(processed_dir, 'interaction_matrix.pkl')
    
    if not os.path.exists(matrix_path):
        logger.error("Processed data not found. Run preprocessing first.")
        return None
    
    logger.info("Loading interaction matrix...")
    interaction_matrix = joblib.load(matrix_path)
    
    # Implicit expects (items x users) for training usually, but let's check documentation.
    # AlternatingLeastSquares expects (items x users) if using the fit method on the item_user matrix?
    # Actually, in newer versions of implicit, fit takes (user_items) sparse matrix.
    # Let's assume implicit >= 0.6.0
    
    logger.info(f"Training ALS model with factors={factors}, regularization={regularization}, iterations={iterations}...")
    model = implicit.als.AlternatingLeastSquares(
        factors=factors, 
        regularization=regularization, 
        iterations=iterations,
        use_gpu=False # Set to True if GPU is available and configured
    )
    
    # Train
    model.fit(interaction_matrix)
    
    # Save model
    models_dir = os.path.join(get_project_root(), 'models')
    model_path = os.path.join(models_dir, 'mf_model.pkl')
    
    # Saving the model object directly might be tricky with pickle across versions, 
    # but implicit has save/load methods. However, joblib is robust.
    # Let's use joblib for consistency.
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")
    
    return model

if __name__ == "__main__":
    train_model()
